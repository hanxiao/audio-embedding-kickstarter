#!/usr/bin/env python3
"""
Convert Clotho development CSV captions to Parquet format.

This script reads the Clotho captions CSV file and creates Parquet files
with text-audio pairs suitable for training audio embedding models.
Audio is stored as numpy arrays at 16kHz with automatic sharding.

Before using it, download the raw Clotho dataset to data/clotho/ from Zenodo.

Usage (from project root):
    python scripts/audio_conversion/load_clotho.py
"""

import os
from typing import Dict, Optional

import librosa
import numpy as np
import pandas as pd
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
        print(f"Failed to load audio {audio_path}: {e}")
        return None


def save_sharded_parquet(
    data_rows: list,
    output_dir: str,
    max_shard_size_gb: float = 1.0
):
    """
    Save data to parquet files, sharding if necessary.
    
    :param data_rows: List of data rows
    :param output_dir: Output directory path
    :param max_shard_size_gb: Maximum size per shard in GB
    """
    from pathlib import Path
    
    if len(data_rows) == 0:
        print("No data to save!")
        return
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Estimate size per row (approximate)
    # Assuming average audio is ~10 seconds at 16kHz = 160k samples = 640KB
    avg_row_size_mb = 0.64  # MB per row
    max_rows_per_shard = int((max_shard_size_gb * 1024) / avg_row_size_mb)
    
    print(f"Estimated rows per shard: ~{max_rows_per_shard}")
    
    # Calculate number of shards needed
    num_shards = (len(data_rows) + max_rows_per_shard - 1) // max_rows_per_shard
    
    if num_shards == 1:
        # Save as single file
        print("Saving as single parquet file...")
        df = pd.DataFrame(data_rows)
        output_file = output_path / "train-00000.parquet"
        df.to_parquet(output_file, engine='pyarrow', compression='snappy', index=False)
        print(f"✓ Saved: {output_file} ({len(data_rows)} rows)")
    else:
        # Save as multiple shards
        print(f"Saving as {num_shards} parquet shards...")
        for shard_idx in range(num_shards):
            start_idx = shard_idx * max_rows_per_shard
            end_idx = min((shard_idx + 1) * max_rows_per_shard, len(data_rows))
            
            shard_data = data_rows[start_idx:end_idx]
            df_shard = pd.DataFrame(shard_data)
            
            output_file = output_path / f"train-{shard_idx:05d}.parquet"
            df_shard.to_parquet(output_file, engine='pyarrow', compression='snappy', index=False)
            print(f"✓ Saved shard {shard_idx + 1}/{num_shards}: {output_file} ({len(shard_data)} rows)")


def convert_clotho_to_parquet(
    audio_dir: str = "data/clotho/development",
    captions_csv: str = "data/clotho/clotho_captions_development.csv",
    output_dir: str = "data/clotho/development",
    target_sr: int = 16000,
): 
    """
    Convert Clotho CSV format to Parquet format.

    :param audio_dir: Directory containing WAV audio files
    :param captions_csv: Path to clotho_captions_development.csv
    :param output_dir: Output directory for parquet files
    :param target_sr: Target sampling rate (default 16000)
    """
    print("=" * 70)
    print("Clotho to Parquet Conversion")
    print("=" * 70)
    print(f"Source directory: {audio_dir}")
    print(f"Output directory: {output_dir}")
    print(f"Target sampling rate: {target_sr} Hz")
    print("=" * 70)

    # Check if captions CSV exists
    if not os.path.exists(captions_csv):
        raise FileNotFoundError(
            f"Captions CSV not found: {captions_csv}\n"
            f"Please download it using: bash data/download_clotho.sh"
        )

    # Check if the first audio file in the CSV is present in audio_dir, not just the directory
    first_audio_extracted = False
    try:
        # Read captions CSV to get a sample filename
        df_tmp = pd.read_csv(captions_csv, nrows=1)
        sample_filename = df_tmp.iloc[0]['file_name'] if not df_tmp.empty else None
        sample_audio_path = os.path.join(audio_dir, sample_filename) if sample_filename else None
        if sample_audio_path and os.path.exists(sample_audio_path):
            first_audio_extracted = True
    except Exception:
        pass

    if not first_audio_extracted:
        audio_7z = "data/clotho/clotho_audio_development.7z"
        if os.path.exists(audio_7z):
            print(
                f"Audio files not found in: {audio_dir}\n"
                f"Found archive: {audio_7z}\n"
                "Attempting to extract with py7zr..."
            )
            import py7zr

            try:
                # Extract to data/clotho/ - the archive creates development/ subdirectory automatically
                with py7zr.SevenZipFile(audio_7z, mode='r') as archive:
                    archive.extractall(path="data/clotho")
                print("✓ Extraction successful!")
            except ImportError:
                raise RuntimeError(
                    "py7zr package is not installed.\n"
                    "Please install it using: pip install py7zr"
                )
            except Exception as e:
                raise RuntimeError(
                    f"Failed to extract {audio_7z} with py7zr.\n"
                    f"Error: {e}"
                )
        else:
            raise FileNotFoundError(
                f"Archive not found: {audio_7z}\n"
                f"Audio files not found in: {audio_dir}\n"
                "Please download the dataset first"
            )

    # Read captions CSV
    print(f"\nReading captions from: {captions_csv}")
    captions_df = pd.read_csv(captions_csv)

    print(f"Found {len(captions_df)} audio files in CSV")

    # Prepare data for parquet
    data_rows = []
    files_found = 0
    files_missing = 0
    caption_columns = ['caption_1', 'caption_2', 'caption_3', 'caption_4', 'caption_5']

    print("\nProcessing audio files...")
    for idx, row in tqdm(captions_df.iterrows(), total=len(captions_df), desc="Converting audio"):
        audio_filename = row['file_name']

        # Check if audio file exists
        audio_path = os.path.join(audio_dir, audio_filename)
        if not os.path.exists(audio_path):
            print(f"Warning: Audio file not found: {audio_path}")
            files_missing += 1
            continue

        files_found += 1
        
        # Load audio as numpy array
        audio_data = load_audio_to_array(audio_path, target_sr=target_sr)
        if audio_data is None:
            files_missing += 1
            continue

        # Process all 5 captions
        for caption_col in caption_columns:
            caption = row[caption_col]

            # Skip NaN or empty captions
            if pd.isna(caption) or not caption.strip():
                continue

            # Create training pair
            data_rows.append({
                'query': caption.strip(),
                'audio': audio_data
            })

    print("\nProcessing summary:")
    print(f"  Audio files found: {files_found}")
    print(f"  Audio files missing: {files_missing}")
    print(f"  Training pairs created: {len(data_rows)}")

    if len(data_rows) == 0:
        raise ValueError(
            "No training pairs created! "
            "Make sure audio files are in data/clotho/development/"
        )

    # Save as parquet with sharding
    print("\nSaving parquet files...")
    save_sharded_parquet(data_rows, output_dir, max_shard_size_gb=1.0)
    
    print("\n" + "=" * 70)
    print("✓ Conversion completed successfully!")
    print("=" * 70)
    print(f"Output directory: {output_dir}")
    print(f"Total rows: {len(data_rows)}")
    print("Columns: ['query', 'audio']")
    
    # Print sample data
    if len(data_rows) > 0:
        print("\nSample data (first 3 rows):")
        for i in range(min(3, len(data_rows))):
            print(f"\n  Row {i}:")
            print(f"    Query: {data_rows[i]['query'][:80]}...")
            print(f"    Audio array shape: {data_rows[i]['audio']['array'].shape}")
            print(f"    Sampling rate: {data_rows[i]['audio']['sampling_rate']} Hz")
    
    print("\n" + "=" * 70)

    return data_rows


def main():
    """Main entry point."""
    try:
        convert_clotho_to_parquet()
        print("\nAll done! Dataset is ready for training.")
        print("\nUse in your training config with:")
        print("  text_audio_datasets:")
        print("    data_dir: data/clotho")
        print("    datasets:")
        print("      - name: development")
        print("        weight: 1.0")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    exit(main())

