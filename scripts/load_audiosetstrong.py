#!/usr/bin/env python3
"""
Convert WavCaps AudioSet_SL dataset to Parquet format.
Audio is stored as numpy arrays with 16kHz sampling rate.
"""

import json
from pathlib import Path
from typing import Dict, Optional

import librosa
import numpy as np
import pandas as pd
from loguru import logger
from tqdm import tqdm


def load_audio_to_array(
    audio_path: str, target_sr: int = 16000
) -> Optional[Dict]:
    """
    Load audio file and convert to numpy array at target sampling rate.
    
    :param audio_path: Path to audio file
    :param target_sr: Target sampling rate (default 16000)
    :return: Dict with 'array' and 'sampling_rate' keys, or None if failed
    """
    try:
        # Load audio and resample to target sampling rate
        waveform, sr = librosa.load(audio_path, sr=target_sr, mono=True)
        
        # Convert to float32 for consistency
        waveform = waveform.astype(np.float32)
        
        return {
            'array': waveform,
            'sampling_rate': target_sr
        }
    except Exception as e:
        logger.error(f"Failed to load audio {audio_path}: {e}")
        return None


def load_metadata_json(json_path: str) -> Dict[str, str]:
    """
    Load WavCaps JSON metadata and create id -> caption mapping.
    
    :param json_path: Path to JSON file
    :return: Dictionary mapping audio ID to caption
    """
    logger.info(f"Loading metadata from: {json_path}")
    
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Build mapping from audio ID to caption
    # JSON has 'id' field like "YGGomuS9XTGo.wav", we need to handle both .wav and .flac
    id_to_caption = {}
    for item in data['data']:
        audio_id = item['id']
        caption = item['caption']
        
        # Store both with and without extension for flexibility
        base_id = audio_id.replace('.wav', '').replace('.flac', '')
        id_to_caption[base_id] = caption
        id_to_caption[audio_id] = caption
    
    logger.info(f"Loaded {len(id_to_caption) // 2} captions from metadata")
    return id_to_caption


def find_audio_files(base_dir: Path) -> list:
    """
    Recursively find all FLAC audio files.
    
    :param base_dir: Base directory to search
    :return: List of audio file paths
    """
    logger.info(f"Searching for FLAC files in: {base_dir}")
    
    audio_files = list(base_dir.rglob("*.flac"))
    
    logger.info(f"Found {len(audio_files)} FLAC files")
    return audio_files


def save_sharded_parquet(
    data_rows: list,
    output_path: Path,
    max_shard_size_gb: float = 1.0
):
    """
    Save data to parquet files, sharding if necessary.
    
    :param data_rows: List of data rows
    :param output_path: Output directory path
    :param max_shard_size_gb: Maximum size per shard in GB
    """
    if len(data_rows) == 0:
        logger.error("No data to save!")
        return
    
    # Estimate size per row (approximate)
    # Assuming average audio is ~10 seconds at 16kHz = 160k samples = 640KB
    avg_row_size_mb = 0.64  # MB per row
    max_rows_per_shard = int((max_shard_size_gb * 1024) / avg_row_size_mb)
    
    logger.info(f"Estimated rows per shard: ~{max_rows_per_shard}")
    
    # Calculate number of shards needed
    num_shards = (len(data_rows) + max_rows_per_shard - 1) // max_rows_per_shard
    
    if num_shards == 1:
        # Save as single file
        logger.info("Saving as single parquet file...")
        df = pd.DataFrame(data_rows)
        output_file = output_path / "train-00000.parquet"
        df.to_parquet(output_file, engine='pyarrow', compression='snappy', index=False)
        logger.info(f"✓ Saved: {output_file} ({len(data_rows)} rows)")
    else:
        # Save as multiple shards
        logger.info(f"Saving as {num_shards} parquet shards...")
        for shard_idx in range(num_shards):
            start_idx = shard_idx * max_rows_per_shard
            end_idx = min((shard_idx + 1) * max_rows_per_shard, len(data_rows))
            
            shard_data = data_rows[start_idx:end_idx]
            df_shard = pd.DataFrame(shard_data)
            
            output_file = output_path / f"train-{shard_idx:05d}.parquet"
            df_shard.to_parquet(output_file, engine='pyarrow', compression='snappy', index=False)
            logger.info(f"✓ Saved shard {shard_idx + 1}/{num_shards}: {output_file} ({len(shard_data)} rows)")


def convert_audioset_to_parquet(
    base_dir: str = "data/audiosetstrong/WavCaps_AudioSet_SL",
    output_dir: str = "data/audiosetstrong/development",
    target_sr: int = 16000,
):
    """
    Convert WavCaps AudioSet_SL dataset to Parquet format.
    
    :param base_dir: Directory containing WavCaps_AudioSet_SL data
    :param output_dir: Output directory for parquet files
    :param target_sr: Target sampling rate for audio
    """
    logger.info("=" * 70)
    logger.info("WavCaps AudioSet_SL to Parquet Conversion")
    logger.info("=" * 70)
    logger.info(f"Source directory: {base_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Target sampling rate: {target_sr} Hz")
    logger.info("=" * 70)
    
    # Setup paths
    base_path = Path(base_dir)
    json_path = base_path / "json_files" / "AudioSet_SL" / "as_final.json"
    audio_base = base_path / "Zip_files" / "AudioSet_SL"
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Load metadata
    id_to_caption = load_metadata_json(str(json_path))
    
    # Find all audio files
    audio_files = find_audio_files(audio_base)
    
    if len(audio_files) == 0:
        logger.error("No audio files found!")
        return
    
    # Process each audio file with progress bar
    data_rows = []
    skipped_no_caption = 0
    skipped_load_error = 0
    
    logger.info("\nProcessing audio files...")
    for audio_path in tqdm(audio_files, desc="Converting audio"):
        # Extract audio ID from filename
        audio_filename = audio_path.stem  # e.g., "YGGomuS9XTGo"
        
        # Look up caption
        caption = id_to_caption.get(audio_filename)
        if caption is None:
            # Try with .wav extension
            caption = id_to_caption.get(f"{audio_filename}.wav")
        
        if caption is None:
            skipped_no_caption += 1
            continue
        
        # Load audio as numpy array
        audio_data = load_audio_to_array(str(audio_path), target_sr=target_sr)
        if audio_data is None:
            skipped_load_error += 1
            continue
        
        # Add to dataset
        data_rows.append({
            'query': caption,
            'audio': audio_data
        })
    
    logger.info(f"\n✓ Successfully processed: {len(data_rows)} samples")
    logger.info(f"✗ Skipped (no caption): {skipped_no_caption} samples")
    logger.info(f"✗ Skipped (load error): {skipped_load_error} samples")
    
    if len(data_rows) == 0:
        logger.error("No data to save!")
        return
    
    # Save to parquet with sharding
    logger.info("\nSaving parquet files...")
    save_sharded_parquet(data_rows, output_path, max_shard_size_gb=1.0)
    
    logger.info("\n" + "=" * 70)
    logger.info("✓ Conversion completed successfully!")
    logger.info("=" * 70)
    logger.info(f"Output directory: {output_path}")
    logger.info(f"Total rows: {len(data_rows)}")
    logger.info("Columns: ['query', 'audio']")
    
    # Print sample data
    logger.info("\nSample data (first 3 rows):")
    for i in range(min(3, len(data_rows))):
        logger.info(f"\n  Row {i}:")
        logger.info(f"    Query: {data_rows[i]['query'][:80]}...")
        logger.info(f"    Audio array shape: {data_rows[i]['audio']['array'].shape}")
        logger.info(f"    Sampling rate: {data_rows[i]['audio']['sampling_rate']} Hz")
    
    logger.info("\n" + "=" * 70)


def main():
    """Main entry point."""
    try:
        convert_audioset_to_parquet(
            base_dir="data/audiosetstrong/WavCaps_AudioSet_SL",
            output_dir="data/audiosetstrong/development",
            target_sr=16000
        )
        logger.info("\n" + "=" * 70)
        logger.info("All done! Dataset is ready for training.")
        logger.info("=" * 70)
    except Exception as e:
        logger.error(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    exit(main())
