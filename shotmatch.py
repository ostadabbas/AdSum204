import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
import warnings
warnings.filterwarnings("ignore")
import cv2
import json
import tqdm
import subprocess
import time 
import io

from transnetv2 import TransNetV2
from scipy.signal import find_peaks
from scipy.ndimage import convolve1d
from moviepy.editor import VideoFileClip
from scenedetect.video_splitter import split_video_ffmpeg

import multiprocessing
import shot_matching_utils as utils
import re
import shutil
from skimage.metrics import structural_similarity as compute_ssim
from tqdm import tqdm

# FFMPEG configuration (optional - comment out if using system default)
# from moviepy.config import change_settings
# change_settings({"FFMPEG_BINARY": "/usr/local/bin/ffmpeg"})
#import easyocr
#import pytesseract
#from Levenshtein import distance as levenshtein_distance
from multiprocessing import Pool, cpu_count
import moviepy.editor as mp
#import pytesseract
#import easyocr
from paddleocr import PaddleOCR
from concurrent.futures import ThreadPoolExecutor

print('cpu count', cpu_count())

#model_dir = "../TransNetV2/inference/transnetv2-weights"
#shot_model = TransNetV2(model_dir=model_dir)

'''
def save_shots(video_path, shot_splits, video_name, output_dir):
    shot_list = []
    video = VideoFileClip(video_path)
    original_fps = video.fps
    for i, end_frame in enumerate(shot_splits):
        if i == 0:
            start_frame = 0
        else:
            start_frame = shot_splits[i-1]+1
        start_time = start_frame / original_fps
        end_time = end_frame / original_fps
        shot_video = video.subclip(start_time, end_time)
        shot_path = f"{os.path.join(output_dir, video_name)}_shot_{i+1}.mp4"
        shot_video.write_videofile(shot_path,fps=shot_video.fps,logger=None)
    video.close()
'''
def save_shot(video_path, start_frame, end_frame, original_fps, video_name, output_dir, shot_index):
    start_time = start_frame / original_fps
    end_time = end_frame / original_fps
    with VideoFileClip(video_path) as video:
        shot_video = video.subclip(start_time, end_time)
        shot_path = f"{os.path.join(output_dir, video_name)}_shot_{shot_index}.mp4"
        shot_video.write_videofile(shot_path, fps=shot_video.fps, logger=None)

def save_shots(video_path, shot_splits, video_name, output_dir):
    with VideoFileClip(video_path) as video:
        original_fps = video.fps
        shot_args = []
        
        for i, end_frame in enumerate(shot_splits):
            start_frame = 0 if i == 0 else shot_splits[i-1] + 1
            shot_args.append((video_path, start_frame, end_frame, original_fps, video_name, output_dir, i+1))
        
    with ThreadPoolExecutor() as executor:
        executor.map(lambda p: save_shot(*p), shot_args)
        
        
def detect_news_bar(frame, text_threshold=0.05, resize_factor=0.5):
    # Crop the bottom part of the frame (e.g., the bottom 10%)
    height, width, _ = frame.shape
    bottom_section = frame[int(height * 0.9):, :]

    #initiate paddleOCR
    ocr = PaddleOCR(use_angle_cls=True, lang='en', show_log=False)
    result = ocr.ocr(bottom_section, cls=True)[0]
    text_density = 0
    
    if result:
        text_area = sum((bbox[2][0] - bbox[0][0]) * (bbox[2][1] - bbox[0][1]) for bbox, (_, confidence) in result)
        frame_area = bottom_section.shape[0] * bottom_section.shape[1]
        text_density = text_area / frame_area    
        
    #print('Text density in bottom section:', text_density)
    
    # Check if text density exceeds the threshold
    return text_density #> text_threshold

def process_frame(frame, crop_ratio=0.9):
    if detect_news_bar(frame):
        # Crop the news bar
        height, width, _ = frame.shape
        cropped_frame = frame[:int(height * crop_ratio), :]
        return cropped_frame
    return frame

def check_if_crop_needed(video_path, text_threshold=0.05):
    # Load the video file
    video = mp.VideoFileClip(video_path)
    fps = video.fps
    
    # Calculate the total number of frames
    total_frames = int(video.duration * fps)
    
    # Calculate frame indices
    first_frame_index = 0
    middle_frame_index = total_frames // 2
    last_frame_index = total_frames - 1
    
    # Extract frames using the frame indices converted to time
    first_frame = video.get_frame(first_frame_index / fps)
    middle_frame = video.get_frame(middle_frame_index / fps)
    last_frame = video.get_frame(last_frame_index / fps)
    
    # Close the video file
    video.close()
    
    # Detect news bar in each frame and calculate average text density
    densities = [
        detect_news_bar(first_frame, text_threshold),
        detect_news_bar(middle_frame, text_threshold),
        detect_news_bar(last_frame, text_threshold)
    ]
    
    # Compute the average text density
    average_text_density = np.mean(densities)
    #print(f'Average text density: {average_text_density}')

    # Check if the average text density exceeds the threshold
    return average_text_density > text_threshold

def crop_frame(frame, crop_ratio=0.1):
    """
    Crops a portion of the frame based on the specified crop ratio.
    some ads include news bar rolling in the bottom side
    """
    height, width, _ = frame.shape
    crop_height = int(height * crop_ratio)
    return frame[:height - crop_height, :, :]

def is_black_frame(frame, black_threshold=30, white_threshold=225):
    """
    Check if the frame is black or white (all pixels are close to black or white).

    Parameters:
    frame (numpy.ndarray): Input frame.
    black_threshold (int): Threshold for blackness.
    white_threshold (int): Threshold for whiteness.

    Returns:
    bool: True if the frame is black or white, False otherwise.
    """
    return np.all(frame < black_threshold) or np.all(frame > white_threshold)


def extract_key_frames(video_path, crop_bottom=False, crop_ratio=0.1):
    # Load the video file
    video = VideoFileClip(video_path)
    fps = video.fps
    
    # Calculate the total number of frames
    total_frames = int(video.duration * fps)
    
    # Calculate frame indices
    first_frame_index = 0
    middle_frame_index = total_frames // 2
    last_frame_index = total_frames - 1
    
    # Extract frames using the frame indices converted to time
    first_frame = video.get_frame(first_frame_index / fps)
    middle_frame = video.get_frame(middle_frame_index / fps)
    last_frame = video.get_frame(last_frame_index / fps)

    quarter1_frame_index = total_frames // 4
    quarter3_frame_index = 3*total_frames // 4
    
    quarter1_frame = video.get_frame(quarter1_frame_index / fps)
    quarter3_frame = video.get_frame(quarter3_frame_index / fps)
    
    # Close the video file
    video.close()

    # crop
    if crop_bottom:
        # Crop the frames
        first_frame = crop_frame(np.array(first_frame), crop_ratio)
        middle_frame = crop_frame(np.array(middle_frame), crop_ratio)
        last_frame = crop_frame(np.array(last_frame), crop_ratio)
        
    return first_frame, middle_frame, last_frame

def select_frames_in_shots(video_path_list, crop_bottom=False, allframes=False):
    frames_in_shots = {}
    for video_path in video_path_list:
        pattern = r"shot_\d+"
        shot = re.search(pattern, video_path).group()
        if allframes:
            frames = extract_all_frames(video_path, crop_bottom)
        else:
            frames = extract_key_frames(video_path, crop_bottom)
        frames_in_shots[shot] = frames
    return frames_in_shots

def shot_frames_count(video_path_list):
    framescount = {}
    for video_path in video_path_list:
        pattern = r"shot_\d+"
        shot = re.search(pattern, video_path).group()
        video = VideoFileClip(video_path)
        fps = video.fps
        total_frames = int(video.duration * fps)
        framescount[shot] = str(total_frames)
        video.close()
    return framescount

def get_shot_index(file_path):
    file_name = os.path.basename(file_path)
    # Extract the shot_index from the filename format
    # Assuming the format is "output_dir/video_name_shot_shot_index.mp4"
    shot_index_str = file_name.split('_shot_')[-1].split('.')[0]
    return int(shot_index_str)

import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import resize

def plot_video_frames(video_frames, shot_splits=[], frames_per_row=40, downsample_size=(32, 32), single_frame_predictions=[], view=False, save_path=None):
    num_frames, original_height, original_width, _ = video_frames.shape
    num_rows = (num_frames + frames_per_row - 1) // frames_per_row
    
    # Downsample the frames
    downsampled_frames = np.array([resize(frame, downsample_size, anti_aliasing=True) for frame in video_frames])
    #downsampled_frames = video_frames
    
    #set the height of each frame image
    frame_width = 1
    frame_height = 1
    
    # Calculate final figure size and dimensions per frame
    fig_width = frames_per_row * frame_width
    fig_height = num_rows * frame_height
    fig, ax = plt.subplots(num_rows, frames_per_row, figsize=(fig_width, fig_height))
    ax = ax.ravel()  # Flatten the axis array for easy iteration

    for i in range(num_frames):
        frame = downsampled_frames[i]
        ax[i].imshow(frame)
        ax[i].axis('off')

        # Visualize probabilities as vertical bars
        if i < len(single_frame_predictions) and single_frame_predictions[i] > 0:
            prob = single_frame_predictions[i]
            bar_height = prob * frame_height
            bar_width = 0.3 * frame_width
            #print(prob, bar_height, bar_width)
            
            # Add the bar
            # ax[i].add_patch(plt.Rectangle(
            #     (1 - bar_width - 0.02, 0),  # Position of the white box (with some padding)
            #     bar_width + 0.02,  frame_height,  color='white', transform=ax[i].transAxes, clip_on=False))
            
            ax[i].add_patch(plt.Rectangle((0, 0),  # Position of the bar (near the left edge)
                bar_width, bar_height, color='#F5A300', transform=ax[i].transAxes, clip_on=False ))
        

    for idx, shot_split in enumerate(shot_splits):
        if shot_split < num_frames:
            ax[shot_split+1].annotate(str(idx + 1), (0.0, 0.5), color='black',
                fontsize=40, ha='center', va='center', xycoords='axes fraction',
                bbox=dict(facecolor='white', edgecolor='none', boxstyle='round, pad=0.2') )
    
    # Remove empty subplots
    for j in range(num_frames, len(ax)):
        ax[j].axis('off')
    plt.subplots_adjust(wspace=0, hspace=0)
    
    # Save the figure
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0)
    
    # Optionally show the plot
    if view:
        plt.show()
    else:
        plt.close()
        
def shot_process(model, video_path, shots_folder, shot_split_threshold=0.5, min_frames_in_shot=5, save_shot=True, crop_bottom=False):
    video_name = os.path.basename(video_path).split('.mp4')[0]
    video_frames, single_frame_predictions, all_frame_predictions = model.predict_video(video_path)
    shot_im = model.visualize_predictions(video_frames, predictions=(single_frame_predictions, all_frame_predictions))
 
    single_frame_predictions_filter = np.where(single_frame_predictions<shot_split_threshold, 0, single_frame_predictions).round(3)
    shot_splits = [i[0] for i in utils.find_max_in_sequences(single_frame_predictions_filter, min_gap=5) if i[0]!=0]
        
    shotframes, shot_im = None, None
    #print(shot_splits)
    if len(shot_splits)!=0:
        #add last shot
        if shot_splits[-1]!=video_frames.shape[0]:
            shot_splits.append(video_frames.shape[0])
        # filter out dark frames in the beginning or end
        shot_splits = filter_short_shots(shot_splits, min_frames_in_shot)

        if save_shot:
            if not os.path.exists('shotframe'):
                os.makedirs('shotframe')
            shot_save_path = os.path.join('shotframe', video_name+'.png')
            #shot_im.save(shot_save_path)
            plot_video_frames(video_frames, shot_splits=shot_splits, single_frame_predictions=single_frame_predictions, save_path=shot_save_path)
            
        #save shot into videos
        save_shots(video_path, shot_splits, video_name, shots_folder)
        video_path_list = [os.path.join(shots_folder, i) for i in os.listdir(shots_folder)]
        # sort the paths of shot videos by shot order, 1,2,3... time order is important in matching
        video_path_list.sort(key=get_shot_index)
        
        shotframes = select_frames_in_shots(video_path_list, crop_bottom)

        framescount = shot_frames_count(video_path_list)
        ########################
        #print(shot_splits)
        
        #remove all videos in the folder
        #shutil.rmtree(shots_folder)
    return shotframes, shot_im, framescount, shot_splits


def shot_process_revise(model, video_path, shots_folder, shot_splits=None, shot_split_threshold=0.5, min_frames_in_shot=5, save_shot=True, crop_bottom=False):
    video_name = os.path.basename(video_path).split('.mp4')[0]

    if not shot_splits:
        video_frames, single_frame_predictions, all_frame_predictions = model.predict_video(video_path)
        shot_im = model.visualize_predictions(video_frames, predictions=(single_frame_predictions, all_frame_predictions))
     
        single_frame_predictions_filter = np.where(single_frame_predictions<shot_split_threshold, 0, single_frame_predictions).round(3)
        shot_splits = [i[0] for i in utils.find_max_in_sequences(single_frame_predictions_filter, min_gap=5) if i[0]!=0]
            
        shotframes, shot_im = None, None
        #print(shot_splits)
        if len(shot_splits)!=0:
            #add last shot
            if shot_splits[-1]!=video_frames.shape[0]:
                shot_splits.append(video_frames.shape[0])
            # filter out dark frames in the beginning or end
            shot_splits = filter_short_shots(shot_splits, min_frames_in_shot)
    
            if save_shot:
                if not os.path.exists('shotframe'):
                    os.makedirs('shotframe')
                shot_save_path = os.path.join('shotframe', video_name+'.png')
                #shot_im.save(shot_save_path)
                plot_video_frames(video_frames, shot_splits=shot_splits, single_frame_predictions=single_frame_predictions, save_path=shot_save_path)
                
            #save shot into videos
            save_shots(video_path, shot_splits, video_name, shots_folder)
            video_path_list = [os.path.join(shots_folder, i) for i in os.listdir(shots_folder)]
            # sort the paths of shot videos by shot order, 1,2,3... time order is important in matching
            video_path_list.sort(key=get_shot_index)
            
            shotframes = select_frames_in_shots(video_path_list, crop_bottom)
    
            framescount = shot_frames_count(video_path_list)
            ########################
            #print(shot_splits)
            
            #remove all videos in the folder
            #shutil.rmtree(shots_folder)
    else:
        #save shot into videos
        video_frames, single_frame_predictions, all_frame_predictions = model.predict_video(video_path)
        if shot_splits[-1]!=video_frames.shape[0]:
            shot_splits.append(video_frames.shape[0])

        if save_shot:
            if not os.path.exists('shotframe'):
                os.makedirs('shotframe')
            shot_save_path = os.path.join('shotframe', video_name+'_revise.png')
            #shot_im.save(shot_save_path)
            plot_video_frames(video_frames, shot_splits=shot_splits, single_frame_predictions=single_frame_predictions, save_path=shot_save_path)
        
        save_shots(video_path, shot_splits, video_name, shots_folder)
        video_path_list = [os.path.join(shots_folder, i) for i in os.listdir(shots_folder)]
        # sort the paths of shot videos by shot order, 1,2,3... time order is important in matching
        video_path_list.sort(key=get_shot_index)
        
        shotframes = select_frames_in_shots(video_path_list, crop_bottom)

        framescount = shot_frames_count(video_path_list)
    
        shot_im = None
        
    return shotframes, shot_im, framescount, shot_splits

# def shot_process_count(model, video_path, shots_folder, shot_split_threshold=0.5, min_frames_in_shot=5, save_shot=False, crop_bottom=False):
#     video_name = os.path.basename(video_path).split('.mp4')[0]
#     video_frames, single_frame_predictions, all_frame_predictions = model.predict_video(video_path)
#     shot_im = model.visualize_predictions(video_frames, predictions=(single_frame_predictions, all_frame_predictions))
#     # if save_shot:
#     #     shot_save_path = os.path.join('shotframe', video_name+'.png')
#     #     shot_im.save(shot_save_path)
 
#     single_frame_predictions = np.where(single_frame_predictions<shot_split_threshold, 0, single_frame_predictions).round(3)
#     shot_splits = [i[0] for i in utils.find_max_in_sequences(single_frame_predictions) if i[0]!=0]

#     framescount, shot_im = None, None
#     #print(shot_splits)
#     if len(shot_splits)!=0:
#         #add last shot
#         if shot_splits[-1]!=video_frames.shape[0]:
#             shot_splits.append(video_frames.shape[0])
#         # filter out dark frames in the beginning or end
#         shot_splits = filter_short_shots(shot_splits, min_frames_in_shot)
        
#         #save shot into videos
#         save_shots(video_path, shot_splits, video_name, shots_folder)
#         video_path_list = [os.path.join(shots_folder, i) for i in os.listdir(shots_folder)]
#         # sort the paths of shot videos by shot order, 1,2,3... time order is important in matching
#         video_path_list.sort(key=get_shot_index)
        
#         framescount = shot_frames_count(video_path_list)

#     return framescount

def filter_short_shots(shot_boundaries, min_length=5):
    """
    Filters out shot boundaries that result in shots shorter than a specified minimum length.
    """
    if not shot_boundaries:
        return []

    # Ensure the shot_boundaries list is sorted
    shot_boundaries = sorted(shot_boundaries)
    
    # Initialize the filtered list with beginning frame
    filtered_boundaries = [0]
    
    # Iterate over the boundaries and filter out short shots
    for i in range(0, len(shot_boundaries)):
        if (shot_boundaries[i] - filtered_boundaries[-1]) >= min_length:
            filtered_boundaries.append(shot_boundaries[i])
    # remove the first element 0,
    return filtered_boundaries[1:]


def compute_sift_features(frame):
    """
    Compute SIFT features for a given frame.

    Parameters:
    frame (numpy.ndarray): Input image/frame.

    Returns:
    keypoints (list): Detected keypoints.
    descriptors (numpy.ndarray): SIFT descriptors.
    """
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    sift = cv2.SIFT_create()
    keypoints, descriptors = sift.detectAndCompute(gray_frame, None)
    return keypoints, descriptors
'''
def compute_similarity(descriptors1, descriptors2, ratio=0.75):
    """
    Compute similarity between two sets of SIFT descriptors.

    Parameters:
    descriptors1 (numpy.ndarray): SIFT descriptors of the first frame.
    descriptors2 (numpy.ndarray): SIFT descriptors of the second frame.
    ratio (float): Ratio for filtering good matches (default is 0.75).

    Returns:
    similarity_score (int): Number of good matches indicating similarity.
    """
    if descriptors1 is None or descriptors2 is None:
        return 0  # Handle case where descriptors are None or empty
    
    bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)
    try:
        matches = bf.match(descriptors1, descriptors2)
    except cv2.error as e:
        print(f"Error in matching descriptors: {e}")
        return 0
    
    matches = sorted(matches, key=lambda x: x.distance)
    if not matches:
        return 0
    
    good_matches = [m for m in matches if m.distance < ratio * matches[-1].distance]
    return len(good_matches)
    
def compute_similarity(descriptors1, descriptors2, ratio=0.75):
    """
    Compute similarity between two sets of SIFT descriptors.

    Parameters:
    descriptors1 (numpy.ndarray): SIFT descriptors of the first frame.
    descriptors2 (numpy.ndarray): SIFT descriptors of the second frame.
    ratio (float): Ratio for filtering good matches (default is 0.75).

    Returns:
    similarity_score (int): Number of good matches indicating similarity.
    """
    if descriptors1 is None or descriptors2 is None:
        return 0
    
    bf = cv2.BFMatcher(cv2.NORM_L2)
    try:
        matches = bf.knnMatch(descriptors1, descriptors2, k=2)
    except cv2.error as e:
        print(f"Error in matching descriptors: {e}")
        return 0
    
    good_matches = []
    
    for m, n in matches:
        if m.distance < ratio * n.distance:
            good_matches.append(m)
            
    return len(good_matches)
'''

def compute_similarity(descriptors1, descriptors2, ratio=0.75):
    """
    Compute similarity between two sets of SIFT descriptors.

    Parameters:
    descriptors1 (numpy.ndarray): SIFT descriptors of the first frame.
    descriptors2 (numpy.ndarray): SIFT descriptors of the second frame.
    ratio (float): Ratio for filtering good matches (default is 0.75).

    Returns:
    similarity_score (int): Number of good matches indicating similarity.
    """

    if descriptors1 is None or descriptors2 is None:
        return 0

    # Check for the case where only one frame has a single descriptor
    if (len(descriptors1) == 1) ^ (len(descriptors2) == 1):
        return 0  # Consider them a non-match

    # Check for the case where both frames have only one descriptor
    if len(descriptors1) == 1 and len(descriptors2) == 1:
        # Compute the Euclidean distance between the two single descriptors
        distance = np.linalg.norm(descriptors1/255 - descriptors2/255)
        # Here we assume that the descriptors are normalized such that black and white frames are significantly different
        if distance > 0.5:  # Threshold can be adjusted
            return 0  # Consider them a non-match
        else:
            return 1  # Consider them a match

    
    bf = cv2.BFMatcher(cv2.NORM_L2)
    try:
        matches = bf.knnMatch(descriptors1, descriptors2, k=2)
    except cv2.error as e:
        print(f"Error in matching descriptors: {e}")
        return 0
    
    good_matches = []
    for m, n in matches:
        if m.distance < ratio * n.distance:
            good_matches.append(m)

    return len(good_matches)

def compute_shot_similarity(args):
    shot15, frames15, shot30, frames30 = args
    
    # Extract ORB features for first, middle, and last frames
    _, descriptors_first15 = compute_sift_features(frames15[0])
    _, descriptors_middle15 = compute_sift_features(frames15[1])
    _, descriptors_last15 = compute_sift_features(frames15[2])
    
    _, descriptors_first30 = compute_sift_features(frames30[0])
    _, descriptors_middle30 = compute_sift_features(frames30[1])
    _, descriptors_last30 = compute_sift_features(frames30[2])
    
    # Compute ORB similarities
    
    sim_first = compute_similarity(descriptors_first15, descriptors_first30, ratio=0.75)
    sim_middle = compute_similarity(descriptors_middle15, descriptors_middle30, ratio=0.75)
    sim_last = compute_similarity(descriptors_last15, descriptors_last30, ratio=0.75)

    '''
    sim_first = compute_similarity(descriptors_first30, descriptors_first15, ratio=0.75)
    sim_middle = compute_similarity(descriptors_middle30, descriptors_middle15, ratio=0.75)
    sim_last = compute_similarity(descriptors_last30, descriptors_last15, ratio=0.75)
    '''
    return (shot15, shot30, (sim_first, sim_middle, sim_last))

def find_last_shot_id(shot_similarities):
    # Find the largest shot ID for 15s ads
    all_shot_ids = [int(shot_id.split('_')[1]) for shot_id in shot_similarities.keys()]
    last_shot_id = f'shot_{max(all_shot_ids)}'
    return last_shot_id
    
def majority_vote(sims, matched_shots):
    best_match_count = {shot30: 0 for shot30 in sims.keys() if shot30 not in matched_shots}
    
    # For each similarity dimension (first, middle, last), find the best match
    for i in range(3):
        best_shot = max((shot for shot in sims.keys() if shot not in matched_shots), key=lambda shot: sims[shot][i])
        best_match_count[best_shot] += 1
    
    # Determine the best match shot(s) based on the highest count of best matches
    max_votes = max(best_match_count.values())
    candidates = [shot for shot, count in best_match_count.items() if count == max_votes]
    #print('candidates', candidates)
    if len(candidates) == 1:
        # If there is a clear best match, use it
        best_match = candidates[0]
    else:
        # If there is a tie, use the average similarity as a tiebreaker
        # if tie, return all
        best_match = candidates #max(candidates, key=lambda shot: np.mean(sims[shot]))
    
    return str(best_match)

def average_similarity(sims, matched_shots):
    # Compute average similarity across all dimensions for each shot30
    avg_similarities = {shot30: np.mean(sims[shot30]) for shot30 in sims if shot30 not in matched_shots}
    
    # Determine the best match based on the highest average similarity
    best_match = max(avg_similarities, key=avg_similarities.get)
    
    return best_match

def shot_similarity(shotframes30, shotframes15, num_processes=cpu_count()):
    shot_similarities = {shot15: {} for shot15 in shotframes15.keys()}
    
    # Prepare the arguments for parallel processing
    args_list = [(shot15, frames15, shot30, frames30) for shot15, frames15 in shotframes15.items() for shot30, frames30 in shotframes30.items()]
    
    # Parallel processing of feature extraction and similarity computation
    with Pool(num_processes) as pool:
        results = list(pool.imap(compute_shot_similarity, args_list))

    # Collect the results
    for shot15, shot30, similarities in results:
        shot_similarities[shot15][shot30] = similarities
    
    # Determine the best match for each shot in 15s ads
    shot_mapping_majority_vote = {}
    shot_mapping_average_similarity = {}
    matched_shots_majority = set()
    matched_shots_average = set()
    
    for shot15, sims in shot_similarities.items():
        best_match_majority = majority_vote(sims, matched_shots_majority)
        best_match_average = average_similarity(sims,  matched_shots_average)
        
        shot_mapping_majority_vote[shot15] = best_match_majority
        shot_mapping_average_similarity[shot15] = best_match_average
        matched_shots_majority.add(best_match_majority)
        matched_shots_average.add(best_match_average)

    return shot_mapping_majority_vote, shot_mapping_average_similarity, shot_similarities

