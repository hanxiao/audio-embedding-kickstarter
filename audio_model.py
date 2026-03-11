from functools import partial
from typing import Any, Dict, List, Literal, Optional, Union

import torch
from mteb.encoder_interface import PromptType
from torch.utils.data import DataLoader
from transformers import AutoConfig
from transformers.tokenization_utils import BatchEncoding

from large_scale_training.models.abstract_model import (
    AbstractModel,
    MinimalModelMeta,
    ModelCacheError,
)
from large_scale_training.models.dummy_model import (
    DUMMY_MODEL_CONFIGS,
    get_multimodal_model_config,
)
from large_scale_training.models.output_schema import HybridModelOutput, ModelOutputType
from large_scale_training.processing import TextAudioProcessor
from large_scale_training.utils import log_on_rank
from large_scale_training.models.audio_omni import AudioOmniThinker, AudioOmniThinker25
from large_scale_training.models.audio_omni import Qwen3OmniMoeThinkerCausalLMOutputWithPast

class AudioModel(AbstractModel):
    def __init__(
        self,
        name: str,
        processor: TextAudioProcessor,
        revision: Optional[str] = None,
        code_revision: Optional[str] = None,
        pooler: Literal['mean', 'weighted-mean', 'freq-weights', 'last-token'] = 'mean',
        device: torch.device = 'cpu',
        text_processor_options: Optional[Dict[str, Any]] = None,
        audio_processor_options: Optional[Dict[str, Any]] = None,
        model_args: Optional[Dict[str, Any]] = None,
        force_download: bool = False,
        peft_kwargs: Optional[Dict[str, Any]] = None,
        activation_checkpointing: bool = False,
        multi_vector_projector_dim: Optional[int] = None,
        output_type: Optional[Union[ModelOutputType, str]] = None,
        eval_mode: bool = False,
        quantization: Optional[str] = None,
        quantization_options: Optional[Dict[str, Any]] = None,
        full_cache: bool = False,
        is_teacher: bool = False,
        *args,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.redis_name = name
        self._processor = processor
        self._pooler = pooler
        self._text_processor_options = text_processor_options or {}
        self._audio_processor_options = audio_processor_options or {}
        self._last_batch_inputs = None
        # Extract layer_prune_num, freeze_audio_encoder, and freeze_text_embeddings from model_args if provided
        self._layer_prune_num = model_args.pop('layer_prune_num', None) if model_args else None
        self._freeze_audio_encoder = model_args.pop('freeze_audio_encoder', False) if model_args else False
        self._freeze_text_embeddings = model_args.pop('freeze_text_embeddings', False) if model_args else False

        if not output_type:
            log_on_rank('output type is None, setting to single-vector')
            self._output_type = ModelOutputType.SINGLE_VECTOR
        else:
            self._output_type = ModelOutputType(output_type)

        # Load config and determine hidden size
        config = (
            get_multimodal_model_config(name)
            if name in DUMMY_MODEL_CONFIGS
            else AutoConfig.from_pretrained(name, trust_remote_code=True)
        )
        
        # Handle different config structures for hidden_size
        if hasattr(config, 'hidden_size'):
            self.hidden_size = config.hidden_size
        elif hasattr(config, 'thinker_config') and hasattr(config.thinker_config, 'text_config'):
            # Qwen2.5-Omni structure
            self.hidden_size = config.thinker_config.text_config.hidden_size
        elif hasattr(config, 'd_model'):
            # Some models use d_model instead
            self.hidden_size = config.d_model
        else:
            # Fallback - try to find any config with hidden_size
            log_on_rank(f"Warning: Could not find hidden_size in config for {name}")
            self.hidden_size = 768  # Default fallback

        if is_teacher and full_cache:
            log_on_rank(f"Using full cache for teacher model {name}")
            self._model = None
        else:
            self._model = self._initialize_model(
                name=name,
                config=config,
                model_args=model_args or {},
                revision=revision,
                code_revision=code_revision,
                force_download=force_download,
                device=device,
                activation_checkpointing=activation_checkpointing,
                peft_kwargs=peft_kwargs,
                quantization=quantization,
                quantization_options=quantization_options,
                eval_mode=eval_mode,
                layer_prune_num=self._layer_prune_num,
                freeze_audio_encoder=self._freeze_audio_encoder,
                freeze_text_embeddings=self._freeze_text_embeddings,
            )

        # model meta is needed to override modalities for MTEB evaluation
        # Note: MTEB framework only supports 'text' and 'image' modalities currently
        self.mteb_model_meta = MinimalModelMeta(name=name, modalities=['text', 'audio'])
        if self.returns_multi_vector:
            self._setup_multi_vector_projection(
                self.hidden_size, multi_vector_projector_dim
            )

        if self.use_distillation:
            self._init_distillation_projection()

    def forward(
        self,
        embeddings: List[BatchEncoding],
        quantize: Optional[bool] = None,
    ) -> List[HybridModelOutput]:
        """
        Forward pass for Audio model using Thinker encoder.

        :param embeddings: List of batch encodings from processor
        :param quantize: Whether to apply quantization to embeddings
        :return: List of hybrid model outputs with embeddings
        """
        # Store batch inputs for token counting in wandb logger
        self._last_batch_inputs = embeddings
        
        result = []
        for embedding_batch in embeddings:
            attention_mask = embedding_batch['attention_mask']
            input_ids = embedding_batch['input_ids']
            
            # Forward through the model (thinker encoder)
            model_output = self._model(**embedding_batch, output_hidden_states=True)
            
            # Extract hidden states from Qwen2.5-Omni Thinker output
            if isinstance(model_output, Qwen3OmniMoeThinkerCausalLMOutputWithPast):
                hidden_states = model_output.hidden_states
            else:
                # Qwen2_5OmniThinkerCausalLMOutputWithPast has hidden_states (tuple), not last_hidden_state
                if hasattr(model_output, 'hidden_states') and model_output.hidden_states:
                    # hidden_states is a tuple of all layer outputs, take the last one
                    hidden_states = model_output.hidden_states[-1]
                elif hasattr(model_output, 'last_hidden_state'):
                    # Fallback for standard transformers
                    hidden_states = model_output.last_hidden_state
                elif isinstance(model_output, tuple) and len(model_output) > 0:
                    # For tuple outputs
                    hidden_states = model_output[0]
                else:
                    raise ValueError(
                        f"Cannot extract hidden states from model output of type {type(model_output)}. "
                        f"Available attributes: {dir(model_output)}"
                    )
            
            # Verify it's a tensor
            if not isinstance(hidden_states, torch.Tensor):
                raise TypeError(f"Expected hidden_states to be a Tensor, got {type(hidden_states)}")
            
            output = HybridModelOutput()
            
            if self.returns_single_vector:
                output.single_vec_emb = self._get_single_vector_embeddings(
                    (hidden_states,),  # Wrap to match expected format
                    attention_mask,
                    input_ids,
                    quantize=quantize,
                    normalize=self.normalize_embeddings,
                )
            
            if self.returns_multi_vector:
                output.multi_vec_emb = self._get_multi_vector_embeddings(
                    hidden_states,
                    attention_mask,
                    quantize=quantize,
                    normalize=self.normalize_embeddings,
                )
            
            if self.returns_last_hidden_states:
                output.last_hidden_states = hidden_states

            result.append(output)
        return result

    @torch.no_grad()
    def encode(
        self,
        sentences: List[str],
        text_batch_size: int = 32,
        return_numpy: bool = True,
        **kwargs,
    ):
        """
        Encode text inputs for MTEB evaluation.

        :param sentences: List of strings to encode
        :param text_batch_size: Batch size for processing
        :param return_numpy: Whether to return a tensor or a numpy array
        :param kwargs: Additional arguments

        :return: Encoded embeddings as a numpy.ndarray or tensor
        """
        _sentences = [self._construct_document(sentence) for sentence in sentences]
        embeddings = self.get_text_embeddings(
            texts=_sentences,
            text_batch_size=text_batch_size,
            return_numpy=return_numpy,
            **kwargs,
        )

        return embeddings

    def get_text_embeddings(
        self,
        texts: List[str],
        text_batch_size: int = 32,
        return_numpy: bool = False,
        return_multi_vector: bool = False,
        verbose: bool = True,
        quantize: Optional[bool] = None,
        **kwargs,
    ):
        """
        Encode text inputs.

        :param texts: List of strings to encode
        :param text_batch_size: Batch size for processing
        :param return_numpy: Whether to return a tensor or a numpy array
        :param return_multi_vector: Whether to return multi-vector embeddings
        :param verbose: Whether to print progress
        :param quantize: Whether to apply quantization
        :param kwargs: Additional arguments
        """
        if self._model is None:  # model is None only if full_cache is True
            raise ModelCacheError(
                f"{self.redis_name} model in full cache mode cannot encode"
            )

        prompt_type: PromptType = kwargs.pop('prompt_type', None)
        max_length = kwargs.pop('max_length', None)
        instructions = kwargs.pop('instructions', None)
        active_instructions = (
            instructions if instructions is not None else self._instructions
        )
        if active_instructions and prompt_type:
            if isinstance(active_instructions, str):
                instruction = active_instructions
            elif prompt_type.value in active_instructions:
                instruction = active_instructions[prompt_type.value]
            else:
                raise ValueError('Instruction is malformed')
        else:
            instruction = None

        text_processor_options = self._text_processor_options.copy()
        if max_length:
            text_processor_options['max_length'] = max_length
        if instruction:
            text_processor_options['prefix'] = instruction

        collate_fn = partial(self._processor.process_texts, **text_processor_options)
        dataloader = DataLoader(
            texts, batch_size=text_batch_size, shuffle=False, collate_fn=collate_fn
        )

        return self._process_eval_batches(
            dataloader=dataloader,
            quantize=quantize,
            return_numpy=return_numpy,
            return_multi_vector=return_multi_vector,
            verbose=verbose,
            desc="Encoding texts",
        )

    def get_audio_embeddings(
        self,
        audios: Union[DataLoader, List[Any]] = None,
        audio_batch_size: int = 32,
        return_numpy: bool = False,
        return_multi_vector: bool = False,
        verbose: bool = True,
        quantize: Optional[bool] = None,
        **kwargs,
    ):
        """
        Encode audio inputs.

        :param audios: List of audio data to encode 
        :param audio_batch_size: Batch size for processing
        :param return_numpy: Whether to return a tensor or a numpy array
        :param return_multi_vector: Whether to return multi-vector embeddings
        :param verbose: Whether to print progress
        :param quantize: Whether to apply quantization
        :param kwargs: Additional arguments
        """
        if self._model is None:  # model is None only if full_cache is True
            raise ModelCacheError(
                f"{self.redis_name} model in full cache mode cannot encode"
            )
        
        if audios is None:
            audios = kwargs.get("audio", None)
            if audios is None:  
                raise NotImplementedError 
        
        # Log audio shape information for numpy array inputs
        # Handle DataLoader, list, and MTEB AudioDataset inputs
        if isinstance(audios, DataLoader):
            audio_dataset = audios.dataset
        else:
            audio_dataset = audios
        
        # Try to inspect the first audio sample
        # Works for list, MTEB AudioDataset, or any indexable object
        try:
            if hasattr(audio_dataset, '__len__') and len(audio_dataset) > 0:
                import numpy as np
                total_audios = len(audio_dataset)
                first_audio = audio_dataset[0]
                
                if isinstance(first_audio, dict) and 'array' in first_audio and 'sampling_rate' in first_audio:
                    waveform = first_audio['array']
                    if isinstance(waveform, list):
                        waveform = np.array(waveform)
                    sampling_rate = first_audio['sampling_rate']
                    duration = len(waveform) / sampling_rate if sampling_rate > 0 else 0
                    
                    log_on_rank(
                        f"Audio embeddings input - total audios: {total_audios}, "
                        f"sample shape: {waveform.shape}, "
                        f"samples: {len(waveform):,}, "
                        f"sampling_rate: {sampling_rate}Hz, "
                        f"duration: {duration:.2f}s"
                    )
                    
                    # Warn for long audio that will generate many tokens
                    if duration > 30:
                        estimated_tokens = int(duration * 150)  # ~150 tokens/second
                        log_on_rank(
                            f"Warning: Long audio detected ({duration:.1f}s). "
                            f"This will generate ~{estimated_tokens:,} tokens per audio, "
                            f"which may slow down evaluation significantly."
                        )
        except Exception as e:
            # Silently skip if we can't inspect the audio data
            log_on_rank(f"Could not inspect audio data: {e}")

        dataloader = DataLoader(
            dataset=audios if isinstance(audios, list) else audios.dataset,
            batch_size=audio_batch_size,
            shuffle=False,
            collate_fn=self._processor.process_audios,
        )

        result = self._process_eval_batches(
            dataloader=dataloader,
            quantize=quantize,
            return_numpy=return_numpy,
            return_multi_vector=return_multi_vector,
            verbose=verbose,
            desc="Encoding audios",
        )

        return result

    def get_encode_functions(self):
        """Return encode functions for text and audio inputs."""
        encode_methods = ['get_audio_embeddings', 'get_text_embeddings', 'encode']
        total_methods = super().get_encode_functions() + encode_methods

        return list(set(total_methods))

    def _load_audio_omni_hybrid(
        self,
        name: str,
        qwen_model_args: Dict[str, Any],
        hub_args: Dict[str, Any],
    ):
        """
        Load AudioOmniThinker or AudioOmniThinker25 hybrid model.

        :param name: Model name
        :param qwen_model_args: Model arguments
        :param hub_args: HuggingFace hub arguments
        :return: Loaded model
        """
        # Detect if this is Qwen 2.5 model (check name or use flag)
        use_qwen25 = bool(qwen_model_args.pop('use_qwen25', False))
        if not use_qwen25:
            # Check model name for Qwen 2.5 patterns
            use_qwen25 = 'qwen2.5' in name.lower() or 'qwen2_5' in name.lower()
        
        if use_qwen25:
            audio_path = qwen_model_args.pop('audio_model_path', 'Qwen/Qwen2.5-Omni-3B')
            text_path = qwen_model_args.pop('text_model_path', 'Qwen/Qwen2.5-3B-Instruct')
            ref_cfg = qwen_model_args.pop('ref_config', 'Qwen/Qwen2.5-Omni-3B')

            log_on_rank(
                f"Loading AudioOmniThinker25 hybrid (audio='{audio_path}', text='{text_path}', ref='{ref_cfg}')"
            )
            model = AudioOmniThinker25.from_pretrained_hybrid(
                audio_model_path=audio_path,
                text_model_path=text_path,
                ref_config=ref_cfg,
                **hub_args,
                **qwen_model_args,
            )
        else:
            # Qwen 3 models
            audio_path = qwen_model_args.pop('audio_model_path', 'Atotti/Qwen3-Omni-AudioTransformer')
            text_path = qwen_model_args.pop('text_model_path', 'Qwen/Qwen3-0.6B')
            ref_cfg = qwen_model_args.pop('ref_config', 'Qwen/Qwen3-Omni-30B-A3B-Instruct')

            log_on_rank(
                f"Loading AudioOmniThinker hybrid (audio='{audio_path}', text='{text_path}', ref='{ref_cfg}')"
            )
            model = AudioOmniThinker.from_pretrained_hybrid(
                audio_model_path=audio_path,
                text_model_path=text_path,
                ref_config=ref_cfg,
                **hub_args,
                **qwen_model_args,
            )
        
        return model

    def _load_full_qwen_omni_model(
        self,
        name: str,
        qwen_model_args: Dict[str, Any],
        hub_args: Dict[str, Any],
    ):
        """
        Load full Qwen2.5-Omni model with FlashAttention error handling.

        :param name: Model name
        :param qwen_model_args: Model arguments
        :param hub_args: HuggingFace hub arguments
        :return: Loaded model
        """
        from transformers import Qwen2_5OmniForConditionalGeneration
        
        # Handle FlashAttention gracefully without importing directly
        if qwen_model_args.get('attn_implementation') == 'flash_attention_2':
            import importlib.util
            if importlib.util.find_spec('flash_attn') is not None:
                log_on_rank("FlashAttention2 is available")
            else:
                raise ImportError("FlashAttention2 is not available")

        log_on_rank(f"Loading Qwen2.5-Omni model: {name}")
        try:
            full_model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
                name, 
                **qwen_model_args, 
                **hub_args
            )
        except ImportError as e:
            if "flash_attn" in str(e):
                log_on_rank("FlashAttention2 error, retrying with eager attention")
                qwen_model_args['attn_implementation'] = 'eager'
                full_model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
                    name, 
                    **qwen_model_args, 
                    **hub_args
                )
            else:
                raise e
        
        return full_model

    def _extract_thinker_encoder(self, full_model):
        """
        Extract Thinker encoder from full Qwen2.5-Omni model and remove unused components.

        :param full_model: Full Qwen2.5-Omni model
        :return: Extracted thinker model
        """
        if hasattr(full_model, 'thinker'):
            log_on_rank("Extracting Thinker (encoder) from Qwen2.5-Omni for embedding training")
            if hasattr(full_model.thinker, 'visual'):
                del full_model.thinker.visual
                log_on_rank("Removed Vision Encoder to save GPU memory")
            
            if hasattr(full_model.thinker, 'lm_head'):
                import torch.nn as nn
                # Get dimensions before replacing
                if hasattr(full_model.thinker.lm_head, 'in_features'):
                    in_features = full_model.thinker.lm_head.in_features
                    out_features = full_model.thinker.lm_head.out_features
                    log_on_rank(f"Replacing LM Head ({in_features} -> {out_features}) with Identity to save GPU memory")
                else:
                    log_on_rank("Replacing LM Head with Identity to save GPU memory")
                # Replace with Identity - saves memory and computation
                full_model.thinker.lm_head = nn.Identity()

            model = full_model.thinker
            
            if hasattr(full_model, 'talker'):
                del full_model.talker
                log_on_rank("Removed Talker to save GPU memory")
            
            # Delete token2wav if exists
            if hasattr(full_model, 'token2wav'):
                del full_model.token2wav
                log_on_rank("Removed Token2Wav to save GPU memory")
            
            # Clean up
            del full_model
            import gc
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            model = full_model
            log_on_rank("Warning: Could not find thinker in model, using full model")
        
        return model

    def _apply_layer_pruning(
        self, model: torch.nn.Module, layer_prune_num: Optional[int]
    ) -> None:
        """
        Prune model layers if specified.

        :param model: Model to prune
        :param layer_prune_num: Number of layers to keep (None = no pruning)
        """
        if layer_prune_num is None:
            return
        
        if hasattr(model, 'model') and hasattr(model.model, 'layers'):
            original_num_layers = len(model.model.layers)
            num_keep = min(layer_prune_num, original_num_layers)
            
            if num_keep < original_num_layers:
                log_on_rank(f"Pruning layers: keeping {num_keep}/{original_num_layers} layers")
                
                # Replace layers with pruned version
                model.model.layers = model.model.layers[:num_keep]
                
                # Update config to reflect new layer count
                if hasattr(model.config, 'num_hidden_layers'):
                    model.config.num_hidden_layers = num_keep
                elif hasattr(model.config, 'n_layer'):
                    model.config.n_layer = num_keep
                
                log_on_rank(f"Layer pruning completed. Model now has {num_keep} layers.")
            else:
                log_on_rank(f"Layer pruning number {layer_prune_num} >= {original_num_layers}, keeping all layers")
        else:
            log_on_rank("Warning: Could not find model.layers to prune")

    def _freeze_audio_components(
        self,
        model: torch.nn.Module,
        is_audio_omni: bool,
        freeze_audio_encoder: bool,
        freeze_text_embeddings: bool,
    ) -> None:
        """
        Freeze audio encoder and/or text embeddings if specified.

        :param model: Model to freeze components in
        :param is_audio_omni: Whether using AudioOmniThinker (skip freezing for this path)
        :param freeze_audio_encoder: Whether to freeze audio encoder
        :param freeze_text_embeddings: Whether to freeze text embeddings
        """
        # Handle audio encoder freezing (skip when using AudioOmniThinker path)
        if (not is_audio_omni) and freeze_audio_encoder:
            if hasattr(model, 'audio_tower'):
                frozen_tensors = 0
                frozen_scalars = 0
                for param in model.audio_tower.parameters():
                    param.requires_grad = False
                    frozen_tensors += 1
                    frozen_scalars += param.numel()
                log_on_rank(f"Frozen {frozen_tensors} parameter tensors ({frozen_scalars:,} scalar parameters) in audio_tower (Qwen2_5OmniAudioEncoder)")
            else:
                log_on_rank("Warning: Could not find audio_tower in model, cannot freeze audio encoder")

        # Handle text embeddings freezing (skip when using AudioOmniThinker path)
        if (not is_audio_omni) and freeze_text_embeddings:
            if hasattr(model, 'model') and hasattr(model.model, 'embed_tokens'):
                frozen_tensors = 0
                frozen_scalars = 0
                for param in model.model.embed_tokens.parameters():
                    param.requires_grad = False
                    frozen_tensors += 1
                    frozen_scalars += param.numel()
                log_on_rank(f"Frozen {frozen_tensors} parameter tensors ({frozen_scalars:,} scalar parameters) in embed_tokens (text embeddings)")
            else:
                log_on_rank("Warning: Could not find model.model.embed_tokens in model, cannot freeze text embeddings")

    def _initialize_model(
        self,
        name: str,
        config: Any,
        model_args: Dict[str, Any],
        revision: Optional[str],
        code_revision: Optional[str],
        force_download: bool,
        device: torch.device,
        activation_checkpointing: bool,
        peft_kwargs: Optional[Dict[str, Any]],
        quantization: Optional[str],
        quantization_options: Optional[Dict[str, Any]],
        eval_mode: bool,
        layer_prune_num: Optional[int] = None,
        freeze_audio_encoder: bool = False,
        freeze_text_embeddings: bool = False,
    ):
        """
        Initialize Qwen2.5-Omni audio model (override AbstractModel._initialize_model).
        
        Based on the official usage from:
        https://huggingface.co/Qwen/Qwen2.5-Omni-3B#🤗--transformers-usage
        """
        # 1. Prepare arguments (reuse parent helper)
        hub_args = self._prepare_hub_args(revision, code_revision, force_download, True)
        
        # Set up model args for Qwen2.5-Omni
        qwen_model_args = model_args.copy()
        if 'torch_dtype' not in qwen_model_args:
            qwen_model_args['torch_dtype'] = 'auto'
        
        # 2. Load model (audio-specific logic)
        is_audio_omni = bool(qwen_model_args.pop('use_audio_omni', False))
        
        if is_audio_omni:
            model = self._load_audio_omni_hybrid(name, qwen_model_args, hub_args)
        else:
            full_model = self._load_full_qwen_omni_model(name, qwen_model_args, hub_args)
            model = self._extract_thinker_encoder(full_model)
        
        # 3. Apply audio-specific transformations
        self._apply_layer_pruning(model, layer_prune_num)
        
        # 4. Common setup (reuse parent helpers)
        self._setup_device_and_dtype(model, device, qwen_model_args, name)
        self._apply_activation_checkpointing(model, activation_checkpointing)
        model = self._apply_peft(model, peft_kwargs)
        
        # 5. Audio-specific freezing
        self._freeze_audio_components(
            model, is_audio_omni, freeze_audio_encoder, freeze_text_embeddings
        )
        
        # 6. Finalize (reuse parent helper)
        self._finalize_model_setup(model, quantization, quantization_options, eval_mode)
        
        return model

