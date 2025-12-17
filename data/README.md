# AdSum204 Dataset

## Dataset Files

### Feature Files

**`features/`** - Pre-extracted features and dataset splits
- **H5 files**: Pre-extracted visual and audio features (GoogleNet, Swin3D, BERT, wav2vec)
- **AdSum_splits.txt**: Train/validation/test splits for the AdSum204 dataset
- See [features/README.md](features/README.md) for details

**Note**: H5 files are large and excluded from git. Users should extract features using the notebooks (`notebooks/4_extract_visual_features.ipynb`, `notebooks/5_extract_audio_features.ipynb`).

### Starting Point

**`youtube_ads.csv`** - Initial data collection
- Manually collected list of top fast food and beverage brands (see paper for selection criteria)
- Starting point for video collection pipeline
- Contains YouTube channel handles, video IDs, URLs, and metadata
- Used as input for `scripts/1_download_youtube_videos.py` to collect video pairs
- Columns: `handle`, `title`, `video_duration`, `id`, `url`, `source`, `pair_id`, `video_path`

### Final Dataset

**`AdSum204_dataset.csv`** - Final, production-ready dataset

This is the final version of the AdSum204 dataset after all processing steps:

1. **Initial Collection**: Start with `youtube_ads.csv` (manually collected brands)
2. **Video Download**: Use `scripts/1_download_youtube_videos.py` to collect video pairs
3. **Shot Matching**: Match shots between 15s and 30s video pairs
4. **FPS Unification**: Unify frame rates to 23.976024
5. **Shot Boundary Adjustments**: Adjust shot boundaries after FPS changes
6. **Data Cleaning**: Final cleaning and validation

## Dataset Structure

The dataset contains **102 video pairs** with the following columns:

- `pair_id`: Unique identifier for each video pair
- `creative_id_15`, `creative_id_30`: YouTube video IDs for 15s and 30s versions
- `framecount30`, `framecount15`: Total frame counts for each video
- `shotsplit30`, `shotsplit15`: Shot boundary frames (as Python lists, stored as strings)
- `shot_mapping`: Mapping from 15s shots to 30s shots (as Python dict, stored as string)
- `creative15_path`, `creative30_path`: Relative paths to video files
- `fps30_ori`, `fps15`: Original frame rates

## Usage

### Loading the Dataset

```python
import pandas as pd
import ast

# Load dataset
data = pd.read_csv('data/AdSum204_dataset.csv')

# Parse list/dict columns
data['shotsplit30'] = data['shotsplit30'].apply(ast.literal_eval)
data['shotsplit15'] = data['shotsplit15'].apply(ast.literal_eval)
data['shot_mapping'] = data['shot_mapping'].apply(ast.literal_eval)
data['framecount30'] = data['framecount30'].apply(ast.literal_eval)
data['framecount15'] = data['framecount15'].apply(ast.literal_eval)

# Create video identifier
data['video'] = 'video_' + data['pair_id'].astype(str)
```

### Creating Ground Truth Scores

```python
import numpy as np

def create_frame_indicators(shotsplit, shot_mapping):
    """Create binary frame indicators for selected shots."""
    selected_shots = set(shot_mapping.values())
    total_frames = shotsplit[-1]
    frame_indicators = np.zeros(total_frames, dtype=int)
    
    for i, end_frame in enumerate(shotsplit):
        shot_number = f'shot_{i + 1}'
        if shot_number in selected_shots:
            start_frame = 0 if i == 0 else shotsplit[i - 1] + 1
            frame_indicators[start_frame:end_frame + 1] = 1
    
    return frame_indicators

# Create ground truth scores
data['gtscore'] = data.apply(
    lambda row: create_frame_indicators(row['shotsplit30'], row['shot_mapping']),
    axis=1
)
```

## Dataset Statistics

- **Total pairs**: 102
- **Video duration**: 15s and 30s versions
- **FPS**: Unified to 23.976024 (original FPS preserved in `fps30_ori`, `fps15`)
- **Shot boundaries**: Detected using TransNetV2
- **Shot matching**: SIFT-based matching between video pairs

## Previous Versions

The following intermediate files were used during development but are not needed for public release:

- `AdSumDataset0809.csv` - After shot matching (before FPS unification)
- `AdSumDataset0813_fps24.csv` - After FPS unification (intermediate)
- `c_shot_match_0809_correct.json` - Raw shot matching results

The final dataset (`AdSum204_dataset.csv`) contains all necessary information in a clean format.

