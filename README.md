# AdSum: Two-stream Audio-visual Summarization for Automated Video Advertisement Clipping

[![arXiv](https://img.shields.io/badge/arXiv-2510.26569-b31b1b.svg)](https://arxiv.org/abs/2510.26569)

**Paper**: [arXiv:2510.26569](https://arxiv.org/abs/2510.26569) | [PDF](https://arxiv.org/pdf/2510.26569.pdf)  
**Accepted at**: 32nd International Conference on MultiMedia Modeling (MMM) 2026

This repository contains the code and dataset for **AdSum**, a two-stream audio-visual approach for automated video advertisement summarization. The project addresses the challenge of automatically creating shorter versions (15 seconds) of longer advertisement videos (30 seconds) by leveraging both visual and audio information.

![Pipeline](figures/pipeline.png)

## Overview

Advertisement videos often exist in multiple durations for different platforms. Creating shorter versions manually is time-consuming and expensive. AdSum proposes an automated two-stream approach that:

1. **Matches shots** between 15s and 30s video pairs to establish ground truth
2. **Extracts multi-modal features** (visual: GoogleNet, Swin3D; audio: BERT, wav2vec)
3. **Evaluates summarization models** using both unsupervised (CA-SUM) and supervised (CSTA) methods
4. **Selects optimal shots** to create shorter versions while preserving key content

![YouTube Collection](figures/f1-youtube.png)

## Key Contributions

- **AdSum204 Dataset**: 102 pairs of 15s and 30s advertisement videos with shot-level annotations
- **Two-stream Architecture**: Leverages both visual and audio features for summarization
- **Shot Matching Pipeline**: Automated SIFT-based shot matching between video pairs
- **Comprehensive Evaluation**: Evaluation of multiple models and feature combinations

![Shot Matching](figures/shotmatch.png)

## Dataset

The AdSum204 dataset consists of:
- **102 video pairs** (15s and 30s versions)
- **Shot-level annotations** with matched shots between pairs
- **Frame-level importance scores** derived from shot matching
- Videos collected from top fast food and beverage brands on YouTube

See [data/README.md](data/README.md) for dataset structure and usage.

![Model Architecture](figures/model.png)

## Quick Start

### Installation

```bash
pip install -r requirements.txt
```

### Download Videos

Set your YouTube API key:
```bash
export YOUTUBE_API_KEY='your_api_key_here'
```

Download videos:
```bash
python scripts/1_download_youtube_videos.py \
    --pairs_csv data/youtube_ads.csv \
    --video_dir videomedia
```

### Shot Matching

```bash
python scripts/2_shot_matching.py \
    --pairs_csv data/youtube_ads.csv \
    --video_dir videomedia \
    --output_dir results \
    --transnet_model_dir path/to/transnetv2/weights
```

### Feature Extraction & Model Evaluation

Follow the notebooks in order (see [notebooks/README.md](notebooks/README.md) for details):
1. **Shot Matching Review** (`2_shot_matching_review.ipynb`)
2. **Data Preparation** (`3_unify_fps.ipynb`, `4_extract_visual_features.ipynb`, `5_extract_audio_features.ipynb`)
3. **Model Evaluation** (`6_evaluate_casum.ipynb`, `7_evaluate_csta.ipynb`)
4. **Analysis** (`8_performance_comparison.ipynb`, `9_generate_plots.ipynb`)

![Video vs Audio](figures/video-vs-audio.png)

## Project Structure

```
adsum204/
├── README.md                      # This file
├── shotmatch.py                   # Core shot matching functions (module)
├── shot_matching_utils.py         # Shot matching utilities (module)
├── requirements.txt               # Dependencies
├── data/                          # Dataset files
│   ├── youtube_ads.csv            # Initial brand collection
│   └── AdSum204_dataset.csv       # Final dataset (102 pairs)
├── notebooks/                     # Analysis notebooks (ordered by workflow)
│   ├── 2_shot_matching_review.ipynb      # Shot matching review
│   ├── 3_unify_fps.ipynb                # FPS unification
│   ├── 4_extract_visual_features.ipynb  # Visual features
│   ├── 5_extract_audio_features.ipynb   # Audio features
│   ├── 6_evaluate_casum.ipynb           # CA-SUM evaluation
│   ├── 7_evaluate_csta.ipynb            # CSTA evaluation
│   ├── 8_performance_comparison.ipynb   # Performance analysis
│   └── 9_generate_plots.ipynb           # Visualizations
├── scripts/                       # Main scripts (ordered by workflow)
│   ├── 1_download_youtube_videos.py  # Step 1: Download videos
│   ├── 2_shot_matching.py            # Step 2: Shot matching pipeline
│   ├── extract_googlenet_features.py # GoogleNet feature extraction
│   └── extract_swin3d_features.py     # Swin3D feature extraction
├── CSTA/                          # CSTA codebase (third-party)
└── docs/                          # Detailed documentation
```

## Documentation

- **[Dataset Guide](data/README.md)**: Dataset structure and usage
- **[Shot Matching Guide](docs/SHOT_MATCHING_README.md)**: Shot matching pipeline
- **[Video Summarization Guide](docs/VIDEO_SUMMARIZATION_README.md)**: Model evaluation
- **[Notebooks Guide](notebooks/README.md)**: Notebook usage

## Citation

If you use this dataset or code, please cite:

```bibtex
@article{xie2025adsum,
  title={AdSum: Two-stream Audio-visual Summarization for Automated Video Advertisement Clipping},
  author={Xie, Wen and Zhu, Yanjun and Overgoor, Gijs and Bart, Yakov and Garcia, Agata Lapedriza and Ostadabbas, Sarah},
  journal={arXiv preprint arXiv:2510.26569},
  year={2025}
}
```

**Paper**: [arXiv:2510.26569](https://arxiv.org/abs/2510.26569) | [PDF](https://arxiv.org/pdf/2510.26569.pdf)

## Acknowledgments

### CSTA

This project uses the **CSTA** codebase:
- Paper: "CSTA: CNN-based Spatiotemporal Attention for Video Summarization" (CVPR 2024)
- Repository: https://github.com/thswodnjs3/CSTA
- Citation:
```bibtex
@inproceedings{son2024csta,
  title={CSTA: CNN-based Spatiotemporal Attention for Video Summarization},
  author={Son, Jaewon and Park, Jaehun and Kim, Kwangsu},
  booktitle={CVPR},
  year={2024}
}
```

### CA-SUM

We also evaluate **CA-SUM** (unsupervised method):
- Repository: https://github.com/e-apostolidis/CA-SUM

## License

See LICENSE file for details.

## Contact

For questions or issues, please open an issue on GitHub.
