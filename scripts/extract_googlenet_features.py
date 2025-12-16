# Import necessary libraries
import os
# os.environ['OPENAI_API_KEY'] = "YOUR_API_KEY_HERE"  # Set if needed

import sys
ca_sum_dir = "../CSTA"  # Path relative to scripts folder
sys.path.append(ca_sum_dir)
sys.path.append(os.path.join(ca_sum_dir, "model"))
sys.path.append(os.path.join(ca_sum_dir, "kts"))

import torch
from config import get_config
from model import set_model

import numpy as np
import cv2
import h5py
import json
import pandas as pd

from os import listdir
from os.path import isfile, join
from tqdm import tqdm
import subprocess

import moviepy.editor as mp
# import ffmpeg
import json
import ast 
import utils
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
import torch
import cv2
import numpy as np
import torch.nn as nn
from pathlib import Path
from torchvision.transforms.functional import resize, crop
from torchvision.models.video import swin3d_b, Swin3D_B_Weights
from torchvision.models import GoogLeNet_Weights
from torchvision import transforms
from torchvision.models.video import s3d, S3D_Weights

def create_frame_indicators(shotsplit, shot_mapping):
    #for groundtruth 
    # Determine which shots are selected
    selected_shots = set(shot_mapping.values())
    
    # Generate frame indicators, the total frame count is the end frame of the last shot
    total_frames = shotsplit[-1]
    frame_indicators = np.zeros(total_frames, dtype=int)
    
    # Create a mapping from shot numbers to their end frames
    shot_end_frame_mapping = {f'shot_{i + 1}': end_frame for i, end_frame in enumerate(shotsplit)}
    
    # Iterate over the shots to set indicators
    for i, end_frame in enumerate(shotsplit):
        shot_number = f'shot_{i + 1}'  # Create shot identifier like 'shot_1', 'shot_2', ...
        if shot_number in selected_shots:
            # Mark all frames in this shot as 1
            # Note: Shots end at `end_frame`, so mark frames from the start of this shot to `end_frame`
            if i == 0:
                start_frame = 0
            else:
                start_frame = shotsplit[i - 1] + 1  # Start frame of this shot
            
            # Set indicators to 1 for frames in the selected shot
            frame_indicators[start_frame:end_frame + 1] = 1
            
    return frame_indicators
    

class FeatureExtractor(object):
    def __init__(self, device, model_name):
        self.device = device
        self.transforms = GoogLeNet_Weights.IMAGENET1K_V1.transforms()
        weights = GoogLeNet_Weights.IMAGENET1K_V1
        self.model = models.googlenet(weights=weights)
        self.model = nn.Sequential(*list(self.model.children())[:-2])
        self.model.to(self.device)
        self.model.eval()

    def run(self, video_clip):
        batch = video_clip.unsqueeze(0).to(self.device)
        with torch.no_grad():
            feat = self.model(batch)
            feat = feat.squeeze()
            assert feat.shape == (1024,), f'Invalid feature shape {feat.shape}: expected 1024'
            feat = feat / (torch.norm(feat) + 1e-10)
        return feat


class VideoPreprocessor(object):
    def __init__(self, model_name, sample_rate: int, device: str, frames_before: int, frames_after: int):
        self.model = FeatureExtractor(device, model_name)
        self.clip_length = frames_before + 1 + frames_after  # +1 for the sampled frame
        self.sample_rate = sample_rate
        self.device = device
        self.frames_before = frames_before
        self.frames_after = frames_after
        #self.transforms =  S3D_Weights.KINETICS400_V1.transforms()
        self.model_name = model_name
        if self.model_name == 'googlenet':
            self.transforms = GoogLeNet_Weights.IMAGENET1K_V1.transforms()
    
    def get_features(self, video_path: Path):
        cap = cv2.VideoCapture(str(video_path))
        assert cap.isOpened(), f'Cannot open video: {video_path}'

        frames = []
        frame_count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_tensor = self.transforms(Image.fromarray(frame))
            #frame_tensor = self.preprocess(Image.fromarray(frame)) #transform image
            frames.append(frame_tensor) 
            frame_count += 1
        cap.release()

        features = []
        picks = []
        if self.model_name=='googlenet':
            for i in range(frame_count):
                feat = self.model.run(frames[i])
                features.append(feat)
                picks.append(i)
        features = torch.stack(features)
        return features, frame_count, picks

    def run(self, video_path: Path):
        features, _, picks = self.get_features(video_path)
        return features, np.array(picks)


def extract_feature_3d(video_path, model_name=None, sample_rate=12, device='cuda'):
    VP = VideoPreprocessor(model_name=model_name, sample_rate=sample_rate, device=device, frames_before=6, frames_after=6)
    sampled_features, picks = VP.run(video_path)
    # print('picks shape', picks.shape)
    # print('feature shape ', sampled_features.shape)
    if device=='cuda':
        sampled_features = sampled_features.cpu().numpy()
    else:
        sampled_features = sampled_features.numpy()
    assert sampled_features.shape[0]==len(picks)
    return sampled_features, picks


def test(sample_rate, device, model_name, video_path):
    print('process: ', model_name)
    features, picks = extract_feature_3d(video_path=video_path, model_name = model_name, sample_rate=sample_rate, device=device)
    print('feature shape ', features.shape)
    print('picks shape', picks.shape)

    mean_features = np.mean(features, axis=0)
    std_features = np.std(features, axis=0)

    print("Mean of features:", mean_features)
    print("Std deviation of features:", std_features)
    print('mean ', mean_features.min(), mean_features.max())
    print('std ', std_features.min(), std_features.max())

def main(data, sample_rate, device, model_name,h5_file_path):
    with h5py.File(h5_file_path, 'w') as hdf:
        # Iterate over rows in the DataFrame starting from the 26th index
        for idx, (_, row) in enumerate(tqdm(data[['video', 'creative30_path', 'gtscore']].iterrows(), total=len(data))):
            video = row['video']
            video_path = row['creative30_path']
            features, picks =  extract_feature_3d(video_path=video_path, model_name=model_name, 
                                                  sample_rate=sample_rate, device=device)
            count = len(row['gtscore'])
            if len(picks)>count:
                features = features[0:count,:]
            gtscore = row['gtscore']
            #print(features.shape,len(gtscore))
            assert len(gtscore)==features.shape[0]
                
            # Create a group for each video
            video_group = hdf.create_group(video)
            video_group.create_dataset('features', data=features)
            video_group.create_dataset('gtscore', data=gtscore)
    print('finished feature embedding....')

if __name__ == "__main__":
    data = pd.read_csv('../data/AdSum204_dataset.csv')  # Final dataset
    data['framecount30'] = data['framecount30'].apply(ast.literal_eval)
    data['framecount15'] = data['framecount15'].apply(ast.literal_eval)
    data['shotsplit15'] = data['shotsplit15'].apply(ast.literal_eval)
    data['shotsplit30'] = data['shotsplit30'].apply(ast.literal_eval)
    data['shot_mapping'] = data['shot_mapping'].apply(ast.literal_eval)
    data['video'] = 'video_'+data['pair_id']
    data['gtscore'] = data.apply(lambda row: create_frame_indicators(row['shotsplit30'], row['shot_mapping']),axis=1)

    sample_rate = 12 # sample every 12nd frame
    device = 'cuda'  # Use 'cuda' for GPU or 'cpu' if you don't have a GPU
    model_name =  'googlenet'#'googlenet'# #swin3d or s3d
    h5_file_path = '../CSTA/data/adsum_googlenet_all.h5'  # Updated path relative to scripts folder
    
    main(data=data, sample_rate=sample_rate, device=device, model_name=model_name, h5_file_path=h5_file_path)

    #video_path = '../videomedia/fps_2_30_r_mBdIayTFQ.mp4' # 72 frames, typical
    video_path = '../videomedia/fps_74_1_30_Cbm9Jsw_y18.mp4' #cause killed, memory overload?
    #video_path =  '../videomedia/fps_b2_30_Lysl59F2_Jo.mp4' #743 frames
    #video_path =  '../videomedia/fps_bb2_30_e_UHWkeyAyg.mp4' # 726

    #test(sample_rate=sample_rate, device=device, model_name='s3d', video_path=video_path)
    #test(sample_rate=sample_rate, device=device, model_name='googlenet', video_path=video_path)
    #test(sample_rate=sample_rate, device=device, model_name='swin3d', video_path=video_path)