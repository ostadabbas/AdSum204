"""
Shot Matching Pipeline for Video Pairs

This script performs shot detection and matching between 15-second and 30-second 
video pairs using TransNetV2 for shot detection and SIFT features for matching.

The pipeline:
1. Detects shots in both 15s and 30s videos using TransNetV2
2. Extracts key frames (first, middle, last) from each shot
3. Computes SIFT features for matching
4. Matches shots between 15s and 30s videos using similarity scores
5. Outputs shot mappings and similarity scores to JSON files

Usage:
    python scripts/2_shot_matching.py --pairs_csv data/youtube_ads.csv --video_dir videomedia --output_dir results
"""

import os
import argparse
import pandas as pd
from tqdm import tqdm
from pathlib import Path

from transnetv2 import TransNetV2
import sys
from pathlib import Path

# Add parent directory to path to import modules
sys.path.insert(0, str(Path(__file__).parent.parent))

import shotmatch
import shot_matching_utils as utils


def process_video_pair(
    shot_model,
    pair_id,
    creative_id_15,
    creative_id_30,
    video_path_15s,
    video_path_30s,
    shots_15s_folder,
    shots_30s_folder,
    shot_split_threshold=0.3,
    crop_bottom=False,
    save_shots=True
):
    """
    Process a single video pair to detect and match shots.
    
    Args:
        shot_model: TransNetV2 model instance
        pair_id: Pair identifier
        creative_id_15: Video ID for 15s video
        creative_id_30: Video ID for 30s video
        video_path_15s: Path to 15s video file
        video_path_30s: Path to 30s video file
        shots_15s_folder: Output folder for 15s shots
        shots_30s_folder: Output folder for 30s shots
        shot_split_threshold: Threshold for shot boundary detection (default: 0.3)
        crop_bottom: Whether to crop bottom portion (for news bars)
        save_shots: Whether to save individual shot videos
        
    Returns:
        dict: Results dictionary with shot mappings and similarities
    """
    results = {
        'pair_id': str(pair_id),
        'creative_id_15': creative_id_15,
        'creative_id_30': creative_id_30
    }
    
    try:
        # Process 30s video
        shotframes30, shot_im30, framecount30, shotsplit30 = shotmatch.shot_process(
            shot_model, 
            video_path_30s, 
            shots_30s_folder, 
            shot_split_threshold=shot_split_threshold, 
            crop_bottom=crop_bottom,
            save_shot=save_shots
        )
        
        # Process 15s video
        shotframes15, shot_im15, framecount15, shotsplit15 = shotmatch.shot_process(
            shot_model, 
            video_path_15s, 
            shots_15s_folder, 
            shot_split_threshold=shot_split_threshold, 
            crop_bottom=crop_bottom,
            save_shot=save_shots
        )
        
        results.update({
            'framecount30': str(framecount30),
            'framecount15': str(framecount15),
            'shotsplit30': str(shotsplit30),
            'shotsplit15': str(shotsplit15)
        })
        
        # Check if shots were detected
        if not shotframes30 or not shotframes15:
            results['error'] = 'no_shots_detected'
            return results
        
        # Check if 15s video has more shots than 30s (shouldn't happen)
        if len(shotframes15) > len(shotframes30):
            results['error'] = '15s_has_more_shots'
            return results
        
        # Compute shot similarity and matching
        shot_mapping_majority, shot_mapping, shot_similarities = shotmatch.shot_similarity(
            shotframes30, 
            shotframes15
        )
        
        results.update({
            'shot_mapping_average': shot_mapping,
            'shot_mapping_majority': shot_mapping_majority,
            'shot_sift_similarity': shot_similarities
        })
        
        return results
        
    except Exception as e:
        results['error'] = f'shotprocess_error: {str(e)}'
        return results


def process_all_pairs(
    pairs_csv,
    video_dir,
    output_dir,
    transnet_model_dir,
    shot_split_threshold=0.3,
    crop_bottom=False,
    save_shots=True,
    output_json='shot_match_results.json'
):
    """
    Process all video pairs in the CSV file.
    
    Args:
        pairs_csv: Path to CSV file with video pairs
        video_dir: Directory containing video files
        output_dir: Directory for output files
        transnet_model_dir: Directory containing TransNetV2 model weights
        shot_split_threshold: Threshold for shot boundary detection
        crop_bottom: Whether to crop bottom portion
        save_shots: Whether to save individual shot videos
        output_json: Output JSON filename
    """
    # Load pairs
    pairs = pd.read_csv(pairs_csv)
    
    # Normalize durations (16->15, 31->30)
    pairs['video_duration'] = pairs['video_duration'].replace([16, 31], [15, 30])
    
    # Create video paths
    pairs['video_path'] = (
        str(video_dir) + '/' + 
        pairs['pair_id'].astype(str) + '_' + 
        pairs['video_duration'].astype(str) + '_' + 
        pairs['id'].astype(str) + '.mp4'
    )
    
    # Sort by pair_id and video_duration
    pairs = pairs.sort_values(by=['pair_id', 'video_duration'])
    
    # Initialize TransNetV2 model
    print(f"Loading TransNetV2 model from {transnet_model_dir}...")
    shot_model = TransNetV2(model_dir=transnet_model_dir)
    
    # Create output directories
    os.makedirs(output_dir, exist_ok=True)
    shots_base_dir = os.path.join(output_dir, 'shots')
    os.makedirs(shots_base_dir, exist_ok=True)
    
    if not os.path.exists('shotframe'):
        os.makedirs('shotframe')
    
    # Process each pair
    unique_pairs = pairs['pair_id'].unique()
    print(f"Processing {len(unique_pairs)} video pairs...")
    
    for pair_id in tqdm(unique_pairs, desc="Processing pairs"):
        pair_rows = pairs[pairs['pair_id'] == pair_id]
        
        if len(pair_rows) != 2:
            print(f"Warning: Pair {pair_id} does not have exactly 2 videos, skipping...")
            continue
        
        # Get video information
        row_15s = pair_rows[pair_rows['video_duration'] <= 18].iloc[0]
        row_30s = pair_rows[pair_rows['video_duration'] > 18].iloc[0]
        
        creative_id_15 = row_15s['id']
        creative_id_30 = row_30s['id']
        video_path_15s = row_15s['video_path']
        video_path_30s = row_30s['video_path']
        
        # Check if video files exist
        if not os.path.exists(video_path_15s):
            print(f"Warning: Video not found: {video_path_15s}")
            utils.write_json_row(
                os.path.join(output_dir, 'shot_match_errors.json'),
                {'pair_id': str(pair_id), 'error': 'video_15s_not_found', 'path': video_path_15s}
            )
            continue
            
        if not os.path.exists(video_path_30s):
            print(f"Warning: Video not found: {video_path_30s}")
            utils.write_json_row(
                os.path.join(output_dir, 'shot_match_errors.json'),
                {'pair_id': str(pair_id), 'error': 'video_30s_not_found', 'path': video_path_30s}
            )
            continue
        
        # Create shot folders
        shots_15s_folder = os.path.join(shots_base_dir, str(pair_id), f'15-{creative_id_15}')
        shots_30s_folder = os.path.join(shots_base_dir, str(pair_id), f'30-{creative_id_30}')
        os.makedirs(shots_15s_folder, exist_ok=True)
        os.makedirs(shots_30s_folder, exist_ok=True)
        
        # Process the pair
        results = process_video_pair(
            shot_model=shot_model,
            pair_id=pair_id,
            creative_id_15=creative_id_15,
            creative_id_30=creative_id_30,
            video_path_15s=video_path_15s,
            video_path_30s=video_path_30s,
            shots_15s_folder=shots_15s_folder,
            shots_30s_folder=shots_30s_folder,
            shot_split_threshold=shot_split_threshold,
            crop_bottom=crop_bottom,
            save_shots=save_shots
        )
        
        # Save results
        if 'error' in results:
            error_file = os.path.join(output_dir, f'shot_match_{results["error"]}.json')
            utils.write_json_row(error_file, results)
        else:
            output_file = os.path.join(output_dir, output_json)
            utils.write_json_row(output_file, results)
    
    print(f"\nProcessing complete! Results saved to {output_dir}/")


def main():
    parser = argparse.ArgumentParser(
        description='Shot matching pipeline for video pairs',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--pairs_csv',
        type=str,
        default='adpairs_combined.csv',
        help='Path to CSV file with video pairs'
    )
    
    parser.add_argument(
        '--video_dir',
        type=str,
        default='../videomedia',
        help='Directory containing video files'
    )
    
    parser.add_argument(
        '--output_dir',
        type=str,
        default='results',
        help='Directory for output files'
    )
    
    parser.add_argument(
        '--transnet_model_dir',
        type=str,
        default='../../TransNetV2/inference/transnetv2-weights',
        help='Directory containing TransNetV2 model weights'
    )
    
    parser.add_argument(
        '--shot_split_threshold',
        type=float,
        default=0.3,
        help='Threshold for shot boundary detection (0.0-1.0)'
    )
    
    parser.add_argument(
        '--crop_bottom',
        action='store_true',
        help='Crop bottom portion of frames (for news bars)'
    )
    
    parser.add_argument(
        '--no_save_shots',
        action='store_true',
        help='Do not save individual shot videos (saves disk space)'
    )
    
    parser.add_argument(
        '--output_json',
        type=str,
        default='shot_match_results.json',
        help='Output JSON filename'
    )
    
    args = parser.parse_args()
    
    process_all_pairs(
        pairs_csv=args.pairs_csv,
        video_dir=args.video_dir,
        output_dir=args.output_dir,
        transnet_model_dir=args.transnet_model_dir,
        shot_split_threshold=args.shot_split_threshold,
        crop_bottom=args.crop_bottom,
        save_shots=not args.no_save_shots,
        output_json=args.output_json
    )


if __name__ == "__main__":
    main()

