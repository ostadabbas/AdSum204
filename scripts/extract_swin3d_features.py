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
    

leaky_relu = torch.nn.LeakyReLU(negative_slope=0.01)
elu = torch.nn.ELU()

class Swin3DFeatureExtractor(nn.Module):
    def __init__(self, model):
        super(Swin3DFeatureExtractor, self).__init__()
        self.patch_embed = model.patch_embed
        self.pos_drop = model.pos_drop
        self.features = model.features  # Extract features here
        self.norm = model.norm
        self.avgpool = model.avgpool

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x)  # B, _T, _H, _W, C
        x = self.pos_drop(x)
        x = self.features(x)  # B, _T, _H, _W, C
        #print('after features', x.shape)
        x = self.norm(x)
        #print('after norm', x.shape)
        x = x.permute(0, 4, 1, 2, 3)  # B, C, _T, _H, _W
        #print('after permute', x.shape)
        x = self.avgpool(x)
        #print('after pool', x.shape)
        return x  # Return the pooled features


class FeatureExtractor(object):
    def __init__(self, device, model_name):
        self.device = device
        self.model_name = model_name
        if self.model_name == 's3d':
            weights =  S3D_Weights.KINETICS400_V1
            self.transforms = weights.transforms 
            self.model = s3d(weights=weights)
            self.model = nn.Sequential(*list(self.model.children())[:-1])
            self.model.to(self.device)
            self.model.eval()
        elif self.model_name=='swin3d':
            weights = Swin3D_B_Weights.KINETICS400_IMAGENET22K_V1
            self.transforms = weights.transforms 
            self.model = Swin3DFeatureExtractor(swin3d_b(weights=weights))
            self.model.to(self.device)
            self.model.eval()
        elif self.model_name=='googlenet':
            self.transforms = GoogLeNet_Weights.IMAGENET1K_V1.transforms()
            weights = GoogLeNet_Weights.IMAGENET1K_V1
            self.model = models.googlenet(weights=weights)
            self.model = nn.Sequential(*list(self.model.children())[:-2])
            self.model.to(self.device)
            self.model.eval()

    def run(self, video_clip):
        batch = video_clip.unsqueeze(0).to(self.device)
        with torch.no_grad():
            if self.model_name == 's3d':
                feat = self.model(batch)
            elif self.model_name =='swin3d':
                feat = self.model(batch)
                feat = torch.relu(feat) #apply relu to align swin3d output to googlenet
                #feat = leaky_relu(feat)
                #feat = elu(feat)

            elif self.model_name == 'googlenet':
                feat = self.model(batch)

            feat = feat.squeeze()
            assert feat.shape == (1024,), f'Invalid feature shape {feat.shape}: expected 1024'
            feat = feat / (torch.norm(feat) + 1e-10)
        return feat


class VideoPreprocessor(object):
    def __init__(self, model_name, sample_rate: int, device: str, frames_before: int, frames_after: int, shotsplit, windown_size):
        self.model = FeatureExtractor(device, model_name)
        self.clip_length = frames_before + 1 + frames_after  # +1 for the sampled frame
        self.sample_rate = sample_rate
        self.device = device
        self.frames_before = frames_before
        self.frames_after = frames_after
        self.half_window = windown_size//2
        self.shotsplit = shotsplit
        self.valid_framecount = shotsplit[-1]
        #self.transforms =  S3D_Weights.KINETICS400_V1.transforms()
        self.model_name = model_name
        if self.model_name == 'googlenet':
            self.preprocess = GoogLeNet_Weights.IMAGENET1K_V1.transforms()
        elif self.model_name  == 's3d':
            self.preprocess = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.43216, 0.394666, 0.37645], std=[0.22803, 0.22145, 0.216989]),
                ])
        elif self.model_name =='swin3d':
            self.preprocess = transforms.Compose([
                transforms.Resize(256),
                transforms.CenterCrop(224),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])

    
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
            frame_tensor = self.preprocess(Image.fromarray(frame)) #transform image
            frames.append(frame_tensor) 
            frame_count += 1
            if frame_count==self.valid_framecount:
                break
        #print(len(frames))
        cap.release()

        features = []
        picks = []
        if self.model_name=='googlenet':
            shotcount = 0
            for i,j in zip(self.shotsplit[0:-1], self.shotsplit[1:]):
                num_frames = len(frames[i+1:j+1])

                for k in range(0, num_frames, self.sample_rate):
                    feat = self.model.run(frames[k])
                    features.append(feat)

                    picks.append(k+shotcount)
                    #print(i, j, k+shotcount, num_frames, self.sample_rate)
                shotcount+=num_frames
            
            
        elif self.model_name in ['s3d', 'swin3d']:
            shotcount = 0
            for i,j in zip(self.shotsplit[0:-1], self.shotsplit[1:]):
                num_frames = len(frames[i+1:j+1])

                for k in range(0, num_frames, self.sample_rate):
                    start = max(0, k - self.half_window)
                    end = min(num_frames, k + self.half_window + 1)

                    clip_frame = frames[start:end] 
                    clip = [tensor.numpy() for tensor in clip_frame]
                    clip = np.array(clip)
                    clip_tensor = torch.from_numpy(clip).float()  # T, C H, W
                    clip_tensor = clip_tensor.permute(1, 0, 2, 3)  # C, T, H, W, required input to 3dcnn
                    clip_features = self.model.run(clip_tensor)

                    features.append(clip_features)
                    picks.append(k+shotcount)
                    
                    #print(i, j, k+shotcount, num_frames, self.sample_rate, end-start)

                shotcount+=num_frames

        features = torch.stack(features)
        return features, frame_count, picks

    def run(self, video_path: Path):
        features, _, picks = self.get_features(video_path)
        return features, np.array(picks)


def extract_feature_3d(video_path, shotsplit, model_name=None, sample_rate=12, device='cuda', frames_before=6, 
                       frames_after=6, windown_size=6 ):
    VP = VideoPreprocessor(model_name=model_name, sample_rate=sample_rate, device=device, 
                           frames_before=frames_before, frames_after=frames_after, shotsplit=shotsplit, windown_size=windown_size)
    sampled_features, picks = VP.run(video_path)
    # print('picks shape', picks.shape)
    # print('feature shape ', sampled_features.shape)
    if device=='cuda':
        sampled_features = sampled_features.cpu().numpy()
    else:
        sampled_features = sampled_features.numpy()
    assert sampled_features.shape[0]==len(picks)
    return sampled_features, picks


def test(sample_rate, device, model_name, video_path, frames_before, frames_after, shotsplit):
    print('process: ', model_name)
    features, picks = extract_feature_3d(video_path=video_path, shotsplit=shotsplit, 
                                         model_name = model_name, sample_rate=sample_rate, 
                                         device=device, frames_before=frames_before, frames_after=frames_after)
    #print(picks)

    print('feature shape ', features.shape)
    print('picks shape', picks.shape)

    mean_features = np.mean(features, axis=0)
    std_features = np.std(features, axis=0)

    print("Mean of features:", mean_features)
    print("Std deviation of features:", std_features)
    print('min, max, mean, std: ', mean_features.min(), mean_features.max(), mean_features.mean(), mean_features.std())
    print('min, max, mean, std: ', std_features.min(), std_features.max(), std_features.mean(), std_features.std())

def main(data, sample_rate, device, model_name,h5_file_path, frames_before, frames_after, windown_size):
    with h5py.File(h5_file_path, 'w') as hdf:
        # Iterate over rows in the DataFrame starting from the 26th index
        for idx, (_, row) in enumerate(tqdm(data[['video', 'creative30_path', 'gtscore', 'shotsplit30']].iterrows(), total=len(data))):
            video = row['video']
            video_path = row['creative30_path']
            shotsplit = [-1] + row['shotsplit30']
            features, picks =  extract_feature_3d(video_path=video_path, shotsplit=shotsplit, 
                                                  model_name=model_name, sample_rate=sample_rate, device=device, 
                                                  frames_before=frames_before, frames_after=frames_after, windown_size=windown_size)
            gtscore = row['gtscore'][picks]
            assert len(gtscore) == features.shape[0]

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

    device = 'cuda'  # Use 'cuda' for GPU or 'cpu' if you don't have a GPU
    model_name =  'swin3d'

    frames_before = 0
    frames_after = 0
    windown_size = 6
    sample_rate = 12 # get all frame for google net, sample every ind frame
    h5_file_path = f'../CSTA/data/adsum_{model_name}_sr{sample_rate}_win{windown_size}.h5'  # Updated path relative to scripts folder
    
    main(data=data, sample_rate=sample_rate, device=device, model_name=model_name, h5_file_path=h5_file_path, 
         frames_before=frames_before, frames_after=frames_after, windown_size=windown_size)

    video_path = '../videomedia/fps_2_30_r_mBdIayTFQ.mp4' # 72 frames, typical
    #video_path = '../videomedia/fps_74_1_30_Cbm9Jsw_y18.mp4' #cause killed, memory overload?
    #video_path =  '../videomedia/fps_b2_30_Lysl59F2_Jo.mp4' #743 frames
    #video_path =  '../videomedia/fps_bb2_30_e_UHWkeyAyg.mp4' # 726
    
    # shotsplit = [-1] + data[data['video']=='video_2']['shotsplit30'].values[0]
    # test(sample_rate=sample_rate, device=device, model_name=model_name, video_path=video_path, 
    #      frames_before=frames_before, frames_after=frames_after, shotsplit=shotsplit)
