import argparse

import mteb
import yaml

from large_scale_training.callbacks.evaluation_callback import (
    ThreadSafeModelWrapper,
    get_preferred_split,
    hide_attr,
)
from large_scale_training.models import MODEL_TYPE_REGISTRY
from large_scale_training.models.abstract_model import ModelOutputType
from large_scale_training.run import load_model_weights


def print_config(config):
    print("\n" + "=" * 60)
    print("🔧 CONFIGURATION")
    print("=" * 60)

    for section, section_config in config.items():
        print(f"\n[{section.upper()}]")
        if isinstance(section_config, dict):
            for key, value in section_config.items():
                if isinstance(value, dict):
                    print(f"  {key}:")
                    for sub_key, sub_value in value.items():
                        print(f"    {sub_key}: {sub_value}")
                else:
                    print(f"  {key}: {value}")
        else:
            print(f"  {section_config}")

    print("\n" + "=" * 60 + "\n")


def print_results(results):
    print("\n" + "=" * 60)
    print("📊 EVALUATION RESULTS")
    print("=" * 60)

    for task in results:
        if len(task.scores) != 1:
            raise ValueError(
                f"Expected only one split for task {task.task_name}, "
                f"but got {len(task.scores)} splits: {list(task.scores.keys())}"
            )
        score = next(iter(task.scores.values()))[0]['main_score']
        print(f"{task.task_name:<30} {score:>8.4f}")

    print("=" * 60 + "\n")


def load_config(config_path: str):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as file:
        config = yaml.safe_load(file)
    return config


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate MTEB model")
    parser.add_argument(
        "--config", type=str, required=True, help="Path to YAML configuration file"
    )
    return parser.parse_args()


def load_model(config):
    model_config = config.get('model', {})
    processing_config = config.get('processing', {})

    model_name = model_config.get('name')
    model_type = model_config.get('model_type')
    instructions = model_config.get('instructions', {})
    strict = model_config.get('strict', False)
    processor_cls, model_cls = MODEL_TYPE_REGISTRY.get(model_type, (None, None))
    if not processor_cls or not model_cls:
        raise ValueError(
            f"Unknown model type: {model_type}. "
            f"Available types: {MODEL_TYPE_REGISTRY.keys()}"
        )

    processor_kwargs = {}
    max_pixels = processing_config.get('vision', {}).get('max_pixels')
    if max_pixels:
        processor_kwargs["max_pixels"] = max_pixels
    processor = processor_cls(
        model_name,
        trust_remote_code=True,
        **processor_kwargs,
    )
    device = model_config.get('device')
    model = model_cls(
        name=model_name,
        pooler=model_config.get('pooler'),
        device=device,
        instructions=instructions,
        text_processor_options=processing_config.get('text', {}),
        model_args=model_config.get('model_args', {}),
        peft_kwargs=model_config.get('peft_config'),
        processor=processor,
        output_type=model_config.get('output_type'),
        multi_vector_projector_dim=model_config.get('multi_vector_projector_dim'),
    )
    if model_config.get('weights'):
        model = load_model_weights(model, model_config.get('weights'), device, strict)
    return model


def run_evaluation(config):
    """Run evaluation for a given model and configuration"""
    print_config(config)

    model = load_model(config)

    evaluation_config = config.get('evaluation', {})
    wrapped_model = ThreadSafeModelWrapper(model)

    # Get tasks and set preferred eval_splits
    config_tasks = evaluation_config.get('tasks')
    tasks = []
    for task_name in config_tasks:
        task = mteb.get_task(task_name)
        if hasattr(task, 'metadata') and hasattr(task.metadata, 'eval_splits'):
            preferred_split = get_preferred_split(task.metadata.eval_splits)
            task.metadata.eval_splits = preferred_split
        tasks.append(task)

    evaluation = mteb.MTEB(
        tasks=tasks,
        task_langs=evaluation_config.get('task_langs'),
    )
    output_folder = evaluation_config.get('output_folder')
    if not output_folder:
        model_name = config.get('model', {}).get('name')
        output_folder = f"results/{model_name.replace('/', '_')}"
    eval_args = {
        'output_folder': output_folder,
        'batch_size': evaluation_config.get('batch_size'),
        'overwrite_results': evaluation_config.get('overwrite_results'),
    }
    if model._output_type == ModelOutputType.SINGLE_VECTOR:
        with hide_attr(wrapped_model, 'similarity') as model_to_use:
            results = evaluation.run(
                model_to_use,
                **eval_args,
            )
    else:
        results = evaluation.run(
            wrapped_model,
            encode_kwargs={"return_multi_vector": True, **eval_args},
        )
    return results


if __name__ == "__main__":
    args = parse_args()
    config = load_config(args.config)
    results = run_evaluation(config)
    print_results(results)
