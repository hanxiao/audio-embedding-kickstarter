#!/usr/bin/env python3
"""
Convert UrbanSound8K dataset to Parquet format.
Audio is stored as numpy arrays with 16kHz sampling rate.
"""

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


def generate_query_from_class(class_name: str) -> str:
    """
    Generate text query from class name.
    
    :param class_name: Class name (e.g., "dog_bark", "air_conditioner")
    :return: Text query string
    """
    # Replace underscores with spaces
    query = class_name.replace('_', ' ')
    
    return query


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


def convert_urbansound8k_to_parquet(
    base_dir: str = "data/urbansound8k/UrbanSound8K",
    output_dir: str = "data/urbansound8k/development",
    target_sr: int = 16000,
):
    """
    Convert UrbanSound8K dataset to Parquet format.
    
    :param base_dir: Directory containing UrbanSound8K data
    :param output_dir: Output directory for parquet files
    :param target_sr: Target sampling rate for audio
    """
    logger.info("=" * 70)
    logger.info("UrbanSound8K to Parquet Conversion")
    logger.info("=" * 70)
    logger.info(f"Source directory: {base_dir}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Target sampling rate: {target_sr} Hz")
    logger.info("=" * 70)
    
    # Setup paths
    base_path = Path(base_dir)
    metadata_csv = base_path / "metadata" / "UrbanSound8K.csv"
    audio_base = base_path / "audio"
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Check if paths exist
    if not base_path.exists():
        logger.error(f"Base directory not found: {base_path}")
        logger.error("Please extract UrbanSound8K.tar.gz first!")
        return
    
    if not metadata_csv.exists():
        logger.error(f"Metadata CSV not found: {metadata_csv}")
        return
    
    # Load metadata CSV
    logger.info(f"\nLoading metadata from: {metadata_csv}")
    df_metadata = pd.read_csv(metadata_csv)
    logger.info(f"Total samples in metadata: {len(df_metadata)}")
    
    # Display class distribution
    logger.info("\nClass distribution:")
    class_counts = df_metadata['class'].value_counts()
    for class_name, count in class_counts.items():
        logger.info(f"  {class_name}: {count} samples")
    
    # Process each audio file with progress bar
    data_rows = []
    skipped = 0
    
    logger.info("\nProcessing audio files...")
    for idx, row in tqdm(df_metadata.iterrows(), total=len(df_metadata), desc="Converting audio"):
        filename = row['slice_file_name']
        fold = f"fold{row['fold']}"
        class_name = row['class']
        
        # Construct audio path
        audio_path = audio_base / fold / filename
        
        # Check if audio file exists
        if not audio_path.exists():
            logger.warning(f"Audio file not found: {audio_path}")
            skipped += 1
            continue
        
        # Load audio as numpy array
        audio_data = load_audio_to_array(str(audio_path), target_sr=target_sr)
        if audio_data is None:
            skipped += 1
            continue
        
        # Generate query text from class name
        query = generate_query_from_class(class_name)
        
        # Add to dataset
        data_rows.append({
            'query': query,
            'audio': audio_data
        })
    
    logger.info(f"\n✓ Successfully processed: {len(data_rows)} samples")
    logger.info(f"✗ Skipped: {skipped} samples")
    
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
    logger.info(f"Columns: ['query', 'audio']")
    
    # Print sample data
    logger.info("\nSample data (first 3 rows):")
    for i in range(min(3, len(data_rows))):
        logger.info(f"\n  Row {i}:")
        logger.info(f"    Query: {data_rows[i]['query']}")
        logger.info(f"    Audio array shape: {data_rows[i]['audio']['array'].shape}")
        logger.info(f"    Sampling rate: {data_rows[i]['audio']['sampling_rate']} Hz")
    
    logger.info("\n" + "=" * 70)


def main():
    """Main entry point."""
    try:
        convert_urbansound8k_to_parquet(
            base_dir="data/urbansound8k/UrbanSound8K",
            output_dir="data/urbansound8k/development",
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

