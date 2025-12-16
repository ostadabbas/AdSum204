# Feature Extraction Scripts

This folder contains scripts used for feature extraction.

## Scripts

### `extract_googlenet_features.py`
- **Purpose**: Extract GoogleNet features for **ALL frames** (not sampled)
- **Output**: `CSTA/data/adsum_googlenet_all.h5` (288M - all frames)
- **Usage**: 
  ```bash
  python scripts/extract_googlenet_features.py
  ```
- **Key features**:
  - Processes every frame individually
  - Creates ground truth scores from shot mappings
  - Outputs features for full video length (not sampled)

### `extract_swin3d_features.py`
- **Purpose**: Extract Swin3D features with shot-aware processing
- **Key features**:
  - Processes shots separately (uses `shotsplit` parameter)
  - Has windowing logic for 3D CNN features
  - Shot-based frame selection
- **Note**: This may have been an earlier version. The notebook `4_extract_visual_features.ipynb` has similar Swin3D code inline.

## Relationship to Notebooks

The main feature extraction workflow is in:
- **`notebooks/4_extract_visual_features.ipynb`**: Extracts sampled features with different window sizes
  - Uses CSTA's `video_helper` for GoogleNet (2D CNN)
  - Has inline Swin3D code for 3D CNN features
  - Creates: `adsum_googlenet_sr12_win*.h5`, `adsum_swin3d_sr12_win*.h5`

These scripts were used for:
- **`extract_googlenet_features.py`**: Creating the "all frames" version (`adsum_googlenet_all.h5`)
- **`extract_swin3d_features.py`**: Possibly an earlier version or alternative approach

## Configuration

Before running, update:
- Paths to CSTA folder (if needed)
- Dataset CSV file path
- Output H5 file path
- Device (cuda/cpu)
