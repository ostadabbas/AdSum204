# Video Summarization Evaluation Pipeline

This directory contains code for evaluating video summarization models on the AdSum204 dataset. After shot matching, we use the matched shots as ground truth to evaluate how well different models can predict frame importance scores.

## Overview

The pipeline evaluates two types of models:
1. **CA-SUM** (unsupervised): Pretrained on SumMe/TVSum datasets
2. **CSTA** (supervised): Pretrained on SumMe/TVSum, and fine-tuned on AdSum204

## Workflow

```
1. Data Preparation
   ├── Unify video FPS (3_unify_fps.ipynb)
   ├── Extract visual features → H5 (4_extract_visual_features.ipynb)
   └── Extract audio features → H5 (5_extract_audio_features.ipynb)

2. Model Evaluation
   ├── CA-SUM evaluation (6_evaluate_casum.ipynb)
   └── CSTA evaluation (7_evaluate_csta.ipynb)

3. Performance Analysis
   ├── Compare models (8_performance_comparison.ipynb)
   └── Visualize results (9_generate_plots.ipynb)
```

## Notebooks

### Data Preparation

- **`3_unify_fps.ipynb`**: Unifies video frame rates to 23.976024 FPS and adjusts shot boundaries
- **`4_extract_visual_features.ipynb`**: Extracts visual features (GoogleNet, Swin3D) and saves to H5 format
- **`5_extract_audio_features.ipynb`**: Extracts audio features (BERT, wav2vec) and saves to H5 format

### Model Evaluation

- **`6_evaluate_casum.ipynb`**: Evaluates CA-SUM (unsupervised) pretrained models
- **`7_evaluate_csta.ipynb`**: Evaluates CSTA models (pretrained + fine-tuned on AdSum)

### Analysis

- **`8_performance_comparison.ipynb`**: Compares performance across models and configurations
- **`9_generate_plots.ipynb`**: Creates visualizations of results

## Ground Truth Creation

Ground truth frame importance scores are created from shot matching results:

```python
def create_frame_indicators(shotsplit, shot_mapping):
    """
    Create binary frame indicators (1 = selected shot, 0 = not selected)
    based on shot matching results.
    """
    selected_shots = set(shot_mapping.values())
    total_frames = shotsplit[-1]
    frame_indicators = np.zeros(total_frames, dtype=int)
    
    for i, end_frame in enumerate(shotsplit):
        shot_number = f'shot_{i + 1}'
        if shot_number in selected_shots:
            start_frame = 0 if i == 0 else shotsplit[i - 1] + 1
            frame_indicators[start_frame:end_frame + 1] = 1
    
    return frame_indicators
```

## Evaluation Metrics

- **Average Precision (AP)**: Precision-recall area under curve
- **AUC-ROC**: Area under ROC curve
- **Spearman Correlation**: Rank correlation between predicted and ground truth
- **Kendall Correlation**: Another rank correlation measure

## CSTA Code Acknowledgment

The CSTA implementation is located in `CSTA/` and is based on:

**CSTA: CNN-based Spatiotemporal Attention for Video Summarization** (CVPR 2024)
- Authors: Jaewon Son, Jaehun Park, Kwangsu Kim
- Repository: https://github.com/thswodnjs3/CSTA
- Paper: https://openaccess.thecvf.com/content/CVPR2024/papers/Son_CSTA_CNN-based_Spatiotemporal_Attention_for_Video_Summarization_CVPR_2024_paper.pdf

### Citation

If you use CSTA in your work, please cite:

```bibtex
@inproceedings{son2024csta,
  title={CSTA: CNN-based Spatiotemporal Attention for Video Summarization},
  author={Son, Jaewon and Park, Jaehun and Kim, Kwangsu},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={18847--18856},
  year={2024}
}
```

### Modifications

We adapted the CSTA code for:
- AdSum204 dataset structure
- Multiple feature types (GoogleNet, Swin3D, audio features)
- Custom evaluation metrics
- Different model configurations (BCE/MSE loss, various window sizes)

The CSTA code and README are located in `CSTA/`.

## CA-SUM Acknowledgment

CA-SUM (Concentrated Attention for Video Summarization) is an unsupervised method:
- Repository: https://github.com/e-apostolidis/CA-SUM
- Paper: "Summarizing Videos Using Concentrated Attention and Considering the Uniqueness and Diversity of the Video Frames" (ICMR 2022)

## File Structure

```
notebooks/
├── 2_shot_matching_review.ipynb      # Shot matching review
├── 3_unify_fps.ipynb                 # FPS unification
├── 4_extract_visual_features.ipynb   # Visual feature extraction
├── 5_extract_audio_features.ipynb    # Audio feature extraction
├── 6_evaluate_casum.ipynb            # CA-SUM evaluation
├── 7_evaluate_csta.ipynb            # CSTA evaluation
├── 8_performance_comparison.ipynb    # Performance comparison
└── 9_generate_plots.ipynb            # Visualization

CSTA/                                 # CSTA code (third-party)
├── README.md                         # Original CSTA README
├── train.py                          # Training script
├── inference.py                      # Inference script
├── model.py                          # Model definition
├── config.py                         # Configuration
├── weights/                          # Model weights
│   ├── SumMe/                        # Pretrained on SumMe
│   ├── TVSum/                        # Pretrained on TVSum
│   └── AdSum/                        # Fine-tuned on AdSum
└── data/                             # Feature H5 files
```

## Usage Notes

1. **Feature Extraction**: Run feature extraction notebooks first to create H5 files
2. **Model Evaluation**: Use evaluation notebooks with appropriate model weights
3. **Analysis**: Use comparison and plotting notebooks for results analysis

## Dependencies

See `requirements.txt` for full list. Key dependencies:
- PyTorch
- torchvision
- timm (for ViT models)
- transformers (for BERT)
- librosa (for audio)
- h5py
- opencv-python
- moviepy

## Notes

- The notebooks contain the complete workflow and are kept for reproducibility
- Some notebooks may contain API keys or paths that need to be updated
- CSTA code is third-party and should be used according to its license
- Model weights are not included in the repository (too large)

