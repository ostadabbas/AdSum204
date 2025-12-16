# Shot Matching Pipeline

This directory contains code for detecting and matching shots between 15-second and 30-second video pairs.

## Overview

The shot matching pipeline consists of:

1. **Shot Detection**: Uses TransNetV2 to detect shot boundaries in videos
2. **Key Frame Extraction**: Extracts first, middle, and last frames from each shot
3. **Feature Matching**: Uses SIFT features to compute similarity between shots
4. **Shot Mapping**: Matches shots from 15s videos to corresponding shots in 30s videos

## Files

### Core Scripts

- **`scripts/2_shot_matching.py`**: Main script for processing video pairs
- **`shotmatch.py`**: Core shot matching functions (shot detection, SIFT matching) - module
- **`shot_matching_utils.py`**: Utility functions for the pipeline - module

### Manual Review

- **`notebooks/2_shot_matching_review.ipynb`**: Jupyter notebook for manual review and correction of shot matching results

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download TransNetV2 Model

Download the TransNetV2 model weights and place them in the specified directory:

```bash
# Default location: ../../TransNetV2/inference/transnetv2-weights
# Or specify custom location with --transnet_model_dir
```

You can download TransNetV2 from: https://github.com/soCzech/TransNetV2

### 3. Prepare Video Files

Ensure your video files are organized as:
```
videomedia/
  {pair_id}_{duration}_{video_id}.mp4
```

For example: `0_15_MLAq-xVrdlg.mp4` and `0_30_Q0tuJ2xDsjs.mp4`

## Usage

### Basic Usage

```bash
python scripts/2_shot_matching.py \
    --pairs_csv data/youtube_ads.csv \
    --video_dir videomedia \
    --output_dir results \
    --transnet_model_dir path/to/transnetv2/weights
```

### Advanced Options

```bash
python scripts/2_shot_matching.py \
    --pairs_csv data/youtube_ads.csv \
    --video_dir videomedia \
    --output_dir results \
    --transnet_model_dir path/to/transnetv2/weights \
    --shot_split_threshold 0.3 \
    --crop_bottom \
    --no_save_shots
```

### Parameters

- `--pairs_csv`: Path to CSV file with video pairs (default: `adpairs_combined.csv`)
- `--video_dir`: Directory containing video files (default: `../videomedia`)
- `--output_dir`: Directory for output files (default: `results`)
- `--transnet_model_dir`: Directory containing TransNetV2 model weights
- `--shot_split_threshold`: Threshold for shot boundary detection (0.0-1.0, default: 0.3)
  - Lower values = more shot boundaries detected
  - Higher values = fewer shot boundaries detected
- `--crop_bottom`: Crop bottom portion of frames (useful for videos with news bars)
- `--no_save_shots`: Do not save individual shot videos (saves disk space)
- `--output_json`: Output JSON filename (default: `shot_match_results.json`)

## Output

The script generates several output files:

1. **`shot_match_results.json`**: Main results file with shot mappings and similarities
   - Each line is a JSON object for one video pair
   - Contains: `shot_mapping_average`, `shot_mapping_majority`, `shot_sift_similarity`, frame counts, etc.

2. **`shots/`**: Directory containing individual shot videos (if `--no_save_shots` not used)
   - Organized by pair_id: `shots/{pair_id}/15-{video_id}/` and `shots/{pair_id}/30-{video_id}/`

3. **`shotframe/`**: Directory containing visualization images of shot boundaries

4. **Error files**: 
   - `shot_match_no_shots_detected.json`: Pairs where no shots were detected
   - `shot_match_15s_has_more_shots.json`: Pairs where 15s video has more shots than 30s
   - `shot_match_shotprocess_error.json`: Pairs with processing errors
   - `shot_match_errors.json`: Other errors (missing videos, etc.)

## Manual Review

After running the shot matching pipeline, you may need to manually review and correct some results. Use the Jupyter notebook:

**`notebooks/2_shot_matching_review.ipynb`**

This notebook allows you to:
- Load shot matching results
- Compare average vs majority vote mappings
- Identify pairs that need manual correction
- Export corrected results

### Using the Review Notebook

1. Open the notebook in Jupyter:
   ```bash
   jupyter notebook notebooks/2_shot_matching_review.ipynb
   ```

2. Update the input file path to point to your results:
   ```python
   matchdata = pd.read_json('results/shot_match_results.json', lines=True)
   ```

3. Review pairs where `same_mapping == False` (average and majority mappings differ)

4. Manually correct mappings as needed

5. Export corrected results:
   ```python
   matchdata.to_csv('manual_review_corrected.csv', index=False)
   ```

## Shot Matching Algorithm

The shot matching uses a two-stage approach:

1. **Average Similarity**: For each 15s shot, finds the 30s shot with highest average SIFT similarity across first, middle, and last frames
2. **Majority Vote**: For each 15s shot, finds the 30s shot that is the best match in the majority of the three frame comparisons

The final mapping can use either method (typically `shot_mapping_average` is used, but `shot_mapping_majority` can be more robust in some cases).

## Troubleshooting

### No shots detected
- Try lowering `--shot_split_threshold` (e.g., 0.1 or 0.2)
- Check if videos are valid and can be read

### Too many shots detected
- Try raising `--shot_split_threshold` (e.g., 0.5 or 0.6)

### Memory issues
- Use `--no_save_shots` to avoid saving individual shot videos
- Process pairs in batches

### Model not found
- Ensure TransNetV2 model weights are downloaded
- Check the path specified in `--transnet_model_dir`

## Citation

If you use this code, please cite the original paper and TransNetV2:

- TransNetV2: https://github.com/soCzech/TransNetV2

