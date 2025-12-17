# Feature Files

This folder contains pre-extracted features and dataset splits for the AdSum204 dataset.

## H5 Feature Files

The H5 files contain pre-extracted features for different models and configurations:

- **GoogleNet features**: `adsum_googlenet_*.h5`
  - `adsum_googlenet_all.h5`: All frames (288M)
  - `adsum_googlenet_sr12_win*.h5`: Sampled features with different window sizes

- **Swin3D features**: `adsum_swin3d_*.h5`
  - `adsum_swin3d_sr12_win*.h5`: 3D CNN features with different window sizes

- **Audio features**: `adsum_*_*.h5`
  - `adsum_bert_*.h5`: BERT audio features
  - `adsum_wav2vec_*.h5`: wav2vec audio features
  - `adsum_*_bert_*.h5`: Combined audio-visual features

## Dataset Splits

- **AdSum_splits.txt**: Train/validation/test splits for the AdSum204 dataset

## Usage

These files are used by the evaluation notebooks:
- `notebooks/6_evaluate_casum.ipynb`
- `notebooks/7_evaluate_csta.ipynb`

The features are loaded using `h5py`:
```python
import h5py

with h5py.File('data/features/adsum_googlenet_sr12_win0.h5', 'r') as hdf:
    features = hdf['video_1']['features'][()]
    gtscore = hdf['video_1']['gtscore'][()]
```

## Note

These are large files and may not be included in the repository due to size limits.
See `.gitignore` for exclusion rules. Users may need to extract features themselves using the notebooks.
