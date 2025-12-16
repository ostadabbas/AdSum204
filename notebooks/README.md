# Notebooks

This folder contains Jupyter notebooks for the AdSum204 video summarization pipeline, ordered by workflow.

## Workflow Order

### 1. Video Download
- **`scripts/1_download_youtube_videos.py`**: Download videos from YouTube using the YouTube Data API

### 2. Shot Matching Review
- **`2_shot_matching_review.ipynb`**: Interactive notebook for manually reviewing and correcting shot matching results

### 3. Data Preparation
- **`3_unify_fps.ipynb`**: Unify video frame rates to target FPS (23.976024) and adjust shot boundaries
- **`4_extract_visual_features.ipynb`**: Extract visual features (GoogleNet, Swin3D) and save to H5 format
- **`5_extract_audio_features.ipynb`**: Extract audio features (BERT, wav2vec) and save to H5 format

### 4. Model Evaluation
- **`6_evaluate_casum.ipynb`**: Evaluate CA-SUM (unsupervised) pretrained models
- **`7_evaluate_csta.ipynb`**: Evaluate CSTA models (pretrained + fine-tuned on AdSum)

### 5. Analysis
- **`8_performance_comparison.ipynb`**: Compare performance across models and configurations
- **`9_generate_plots.ipynb`**: Create visualizations of results

## Usage

1. **Set up environment**: Install dependencies from `../requirements.txt`
2. **Configure paths**: Update paths in notebooks to point to your data directories
3. **Set API keys**: Replace `YOUR_API_KEY_HERE` with your actual API keys (if needed)
4. **Run notebooks**: Execute cells in order, following the workflow sequence above

## Path Configuration

Notebooks assume the following structure:
```
adsum204/
├── notebooks/          # This folder
├── CSTA/              # CSTA codebase (../CSTA from notebooks)
├── videomedia/        # Video files
└── results/           # Output directory
```

Update paths in notebooks if your structure differs.

## Note on API Keys

All API keys have been removed from these notebooks. You'll need to:
- Set `YOUTUBE_API_KEY` environment variable for video download
- Set `OPENAI_API_KEY` in notebooks if using OpenAI features (if applicable)

## Dependencies

See `../requirements.txt` for full list. Key dependencies:
- PyTorch
- torchvision
- h5py
- opencv-python
- moviepy
- pandas
- numpy
