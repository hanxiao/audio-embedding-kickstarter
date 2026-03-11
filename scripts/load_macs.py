#!/usr/bin/env python3
"""
Convert MACS dataset to Parquet format.
Audio is stored as numpy arrays with 16kHz sampling rate.
Multiple captions per audio are expanded into separate rows.

Raw MACS data structure:
- Audio files: .wav or .flac files
- Metadata: CSV file with columns [audio_id, captions] or JSON with similar structure
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Union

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


def parse_multi_caption_query(query: str) -> List[str]:
    """
    Parse a multi-caption string into individual captions.
    
    The MACS dataset has mixed formats:
    1. "['caption1'\n 'caption2'\n 'caption3']" (with newlines)
    2. "['caption1'\n 'caption2' 'caption3']" (mix of newlines and ' ' separators)
    3. "caption1' 'caption2' 'caption3" (no brackets, just ' ' separators)
    4. Already a proper list
    
    :param query: String that may contain multiple captions, or a list
    :return: List of individual caption strings
    """
    # If it's already a list, just return it
    if isinstance(query, (list, tuple)):
        return [str(c).strip() for c in query if c and str(c).strip()]
    
    if not isinstance(query, str):
        return [str(query)]
    
    # Check if it looks like a list representation with brackets
    if (query.startswith("['") or query.startswith('["')) and query.endswith("']"):
        try:
            # Custom parser for bracket format
            # Remove the outer brackets and quotes
            inner = query[2:-2]  # Remove "['" and "']"
            
            # Split by newline first, then handle mixed separators
            captions = []
            for line in inner.split('\n'):
                line = line.strip()
                
                # Check if this line contains multiple captions separated by ' '
                if "' '" in line:
                    # Split by ' ' and process each part
                    for part in line.split("' '"):
                        part = part.strip()
                        if part.startswith("'") and part.endswith("'"):
                            caption = part[1:-1]
                        elif part.startswith("'") and not part.endswith("'"):
                            caption = part[1:]
                        elif not part.startswith("'") and part.endswith("'"):
                            caption = part[:-1]
                        else:
                            caption = part.strip("'\"")
                        
                        if caption.strip():
                            captions.append(caption.strip())
                else:
                    # Single caption on this line
                    if line.startswith("'") and line.endswith("'"):
                        caption = line[1:-1]
                    elif line.startswith("'") and not line.endswith("'"):
                        caption = line[1:]
                    elif not line.startswith("'") and line.endswith("'"):
                        caption = line[:-1]
                    else:
                        caption = line.strip("'\"")
                    
                    if caption.strip():
                        captions.append(caption.strip())
            
            if captions:
                return captions
            else:
                return [query.strip()]
                
        except Exception as e:
            logger.warning(f"Could not parse multi-caption string: {query[:100]}... Error: {e}")
            return [query.strip()]
    
    # Check if it contains multiple captions separated by ' ' (no brackets)
    elif "' '" in query:
        try:
            # Split by ' ' and clean up each caption
            captions = []
            for caption in query.split("' '"):
                caption = caption.strip().strip("'\"")
                if caption:
                    captions.append(caption)
            
            if len(captions) > 1:
                return captions
            else:
                return [query.strip()]
                
        except Exception as e:
            logger.warning(f"Could not parse multi-caption string: {query[:100]}... Error: {e}")
            return [query.strip()]
    else:
        # Already a single caption
        return [query.strip()]


def load_metadata(metadata_path: str) -> pd.DataFrame:
    """
    Load MACS metadata from CSV or JSON file.
    
    Expected formats:
    - CSV: columns [audio_id, captions] where captions can be string or list
    - JSON: list of {audio_id: str, captions: list/str}
    
    :param metadata_path: Path to metadata file (CSV or JSON)
    :return: DataFrame with 'audio_id' and 'captions' columns
    """
    path = Path(metadata_path)
    
    if path.suffix == '.csv':
        df = pd.read_csv(metadata_path)
    elif path.suffix == '.json':
        with open(metadata_path, 'r') as f:
            data = json.load(f)
        df = pd.DataFrame(data)
    else:
        raise ValueError(f"Unsupported metadata format: {path.suffix}. Use .csv or .json")
    
    # Ensure required columns exist
    if 'audio_id' not in df.columns:
        raise ValueError("Metadata must have 'audio_id' column")
    if 'captions' not in df.columns:
        raise ValueError("Metadata must have 'captions' column")
    
    return df


def save_sharded_parquet(
    data_rows: List[Dict],
    output_dir: Path,
    max_shard_size_gb: float = 1.0
):
    """
    Save data to parquet files, sharding if necessary.
    
    :param data_rows: List of data rows
    :param output_dir: Output directory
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
        output_file = output_dir / "train-00000.parquet"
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
            
            output_file = output_dir / f"train-{shard_idx:05d}.parquet"
            df_shard.to_parquet(output_file, engine='pyarrow', compression='snappy', index=False)
            logger.info(f"✓ Saved shard {shard_idx + 1}/{num_shards}: {output_file} ({len(shard_data)} rows)")


def convert_macs_to_parquet(
    audio_dir: str = "data/macs/audio",
    metadata_file: str = "data/macs/metadata.csv",
    output_dir: str = "data/macs/development",
    target_sr: int = 16000,
):
    """
    Convert MACS dataset to Parquet format.
    
    :param audio_dir: Directory containing audio files (.wav, .flac, etc.)
    :param metadata_file: Path to metadata file (CSV or JSON with audio_id and captions)
    :param output_dir: Output directory for parquet files
    :param target_sr: Target sampling rate for audio
    """
    logger.info("=" * 70)
    logger.info("MACS to Parquet Conversion")
    logger.info("=" * 70)
    logger.info(f"Audio directory: {audio_dir}")
    logger.info(f"Metadata file: {metadata_file}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Target sampling rate: {target_sr} Hz")
    logger.info("=" * 70)
    
    # Setup paths
    audio_path = Path(audio_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Check if audio directory exists
    if not audio_path.exists():
        logger.error(f"Audio directory not found: {audio_path}")
        logger.error("Please extract MACS audio files first!")
        return
    
    # Check if metadata file exists
    if not Path(metadata_file).exists():
        logger.error(f"Metadata file not found: {metadata_file}")
        return
    
    # Load metadata
    logger.info(f"\nLoading metadata from: {metadata_file}")
    df_metadata = load_metadata(metadata_file)
    logger.info(f"Total samples in metadata: {len(df_metadata)}")
    
    # Process each audio file with progress bar
    data_rows = []
    skipped_no_audio = 0
    skipped_load_error = 0
    
    logger.info("\nProcessing audio files...")
    for idx, row in tqdm(df_metadata.iterrows(), total=len(df_metadata), desc="Converting audio"):
        audio_id = row['audio_id']
        captions_raw = row['captions']
        
        # Find audio file (try common extensions)
        audio_file = None
        for ext in ['.wav', '.flac', '.mp3', '.ogg']:
            candidate = audio_path / f"{audio_id}{ext}"
            if candidate.exists():
                audio_file = candidate
                break
        
        if audio_file is None:
            logger.warning(f"Audio file not found for ID: {audio_id}")
            skipped_no_audio += 1
            continue
        
        # Load audio as numpy array
        audio_data = load_audio_to_array(str(audio_file), target_sr=target_sr)
        if audio_data is None:
            skipped_load_error += 1
            continue
        
        # Parse captions (handles malformed strings and lists)
        captions = parse_multi_caption_query(captions_raw)
        
        # Create one row per caption
        for caption in captions:
            if caption and caption.strip():
                data_rows.append({
                    'query': caption.strip(),
                    'audio': audio_data
                })
    
    logger.info(f"\n✓ Successfully processed: {len(data_rows)} samples")
    logger.info(f"✗ Skipped (no audio file): {skipped_no_audio} samples")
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
    logger.info(f"Columns: ['query', 'audio']")
    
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
        convert_macs_to_parquet(
            audio_dir="data/macs/audio",
            metadata_file="data/macs/metadata.csv",
            output_dir="data/macs/development",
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

