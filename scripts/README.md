# Audio Dataset Conversion Scripts

This directory contains scripts to convert raw audio datasets into Parquet format for training.

## Overview

All scripts convert raw audio datasets into a standardized Parquet format with:
- **Audio data**: Stored as numpy arrays at 16kHz sampling rate
- **Text queries**: Captions or labels associated with each audio
- **Automatic sharding**: Large datasets are split into ~1GB parquet files

## Directory Structure

The scripts expect the following directory structure (run from project root):

```
multimodal-large-scale-training/
├── scripts/
│   └── audio_conversion/
│       ├── README.md                  # This file
│       ├── load_clotho.py             # Convert Clotho dataset
│       ├── load_audiosetstrong.py     # Convert AudioSet Strong (WavCaps)
│       ├── load_usd8k.py              # Convert UrbanSound8K
│       ├── load_fsd50k.py             # Convert FSD50K
│       └── load_macs.py               # Convert MACS dataset
└── data/
    ├── clotho/                        # Clotho dataset
    │   ├── clotho_captions_development.csv
    │   └── development/
    │       └── *.wav
    ├── audiosetstrong/                # AudioSet Strong dataset
    │   └── WavCaps_AudioSet_SL/
    │       ├── json_files/
    │       │   └── AudioSet_SL/
    │       │       └── as_final.json
    │       └── Zip_files/
    │           └── AudioSet_SL/
    │               └── *.flac
    ├── urbansound8k/                  # UrbanSound8K dataset
    │   └── UrbanSound8K/
    │       ├── metadata/
    │       │   └── UrbanSound8K.csv
    │       └── audio/
    │           ├── fold1/
    │           ├── fold2/
    │           └── ...
    ├── fsd50k/                        # FSD50K dataset
    │   └── FSD50K/
    │       ├── labels/
    │       │   └── dev.csv
    │       └── clips/
    │           └── dev/
    │               └── *.wav
    └── macs/                          # MACS dataset
        ├── audio/
        │   └── *.wav or *.flac            # Raw audio files
        └── metadata.csv                   # Metadata (audio_id, captions)
```

## Output Format

Each script creates parquet files in the corresponding `data/{dataset}/development/` directory:

```
data/{dataset}/development/
├── train-00000.parquet
├── train-00001.parquet  # If dataset is large (>1GB)
└── ...
```

### Parquet Schema

**All datasets** (stores numpy arrays):
```python
{
    'query': str,           # Caption or label text
    'audio': {
        'array': np.ndarray,      # Audio waveform (float32)
        'sampling_rate': int      # Always 16000
    }
}
```

## Usage

Run all scripts from the **main project directory** (not from scripts/audio_conversion/):

### 1. Clotho Dataset

```bash
python scripts/audio_conversion/load_clotho.py
```

**Expected input**: 
- `data/clotho/clotho_captions_development.csv`
- `data/clotho/development/*.wav` (or `data/clotho/clotho_audio_development.7z`)

**Output**: `data/clotho/development/train-*.parquet` (~19K rows, ~12GB, auto-sharded)

### 2. AudioSet Strong (WavCaps)

```bash
python scripts/audio_conversion/load_audiosetstrong.py
```

**Expected input**:
- `data/audiosetstrong/WavCaps_AudioSet_SL/json_files/AudioSet_SL/as_final.json`
- `data/audiosetstrong/WavCaps_AudioSet_SL/Zip_files/AudioSet_SL/**/*.flac`

**Output**: `data/audiosetstrong/development/train-*.parquet` (sharded if >1GB)

### 3. UrbanSound8K

```bash
python scripts/audio_conversion/load_usd8k.py
```

**Expected input**:
- `data/urbansound8k/UrbanSound8K/metadata/UrbanSound8K.csv`
- `data/urbansound8k/UrbanSound8K/audio/fold*/*.wav`

**Output**: `data/urbansound8k/development/train-*.parquet` (~8.7K rows)

### 4. FSD50K

```bash
python scripts/audio_conversion/load_fsd50k.py
```

**Expected input**:
- `data/fsd50k/FSD50K/labels/dev.csv`
- `data/fsd50k/FSD50K/clips/dev/*.wav`

**Output**: `data/fsd50k/development/train-*.parquet` (sharded if >1GB)

### 5. MACS Dataset

```bash
python scripts/audio_conversion/load_macs.py
```

**Expected input**:
- `data/macs/audio/*.wav` or `*.flac` (raw audio files)
- `data/macs/metadata.csv` or `metadata.json` (with columns: audio_id, captions)

**Metadata format** (CSV):
```csv
audio_id,captions
audio_001,"['People talking in background', 'Urban street sounds']"
audio_002,"Traffic noise with car horns"
```

**Metadata format** (JSON):
```json
[
  {"audio_id": "audio_001", "captions": ["People talking", "Urban sounds"]},
  {"audio_id": "audio_002", "captions": "Traffic noise"}
]
```

**Output**: `data/macs/development/train-*.parquet` (sharded if >1GB)

**Special handling**: 
- Multiple captions per audio are expanded into separate rows
- Captions can be malformed strings like `"['caption1'\n 'caption2']"` - automatically parsed
- Supports multiple audio formats (.wav, .flac, .mp3, .ogg)

## Features
### Error Handling
- Skips missing audio files with warnings
- Logs failed audio conversions
- Shows processing statistics at the end

### Audio Processing
- All audio resampled to 16kHz mono with librosa
- Converted to float32 numpy arrays
- Stored directly in parquet


