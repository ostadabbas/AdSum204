import cv2
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from torchvision.models.video import s3d, S3D_Weights
from torchvision.transforms.functional import resize, crop

class FeatureExtractor(object):
    def __init__(self, device):
        self.device = device
        weights = S3D_Weights.KINETICS400_V1
        self.transforms = weights.transforms()
        self.model = s3d(weights=weights)
        self.model = nn.Sequential(*list(self.model.children())[:-1])  # Remove the final fully connected layer
        self.model.to(self.device)
        self.model.eval()

    def run(self, video_clip: torch.Tensor):
        with torch.no_grad():
            feat = self.model(video_clip)
            feat = feat.squeeze()

        return feat

class VideoPreprocessor(object):
    def __init__(self, sample_rate: int, device: str):
        self.model = FeatureExtractor(device)
        self.clip_length = 15  # Updated to 15 frames
        self.sample_rate = sample_rate
        self.device = device
        self.transforms =  S3D_Weights.KINETICS400_V1.transforms()
        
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
            frames.append(frame)
            frame_count += 1

        cap.release()

        clips = []
        for i in range(6, len(frames) - 7, self.sample_rate):
            clip = frames[i-6:i+8]  # 15 frames centered around the sampled frame
            clips.append(clip)
            
        features = []
        for clip in clips:
            clip_tensor = torch.from_numpy(np.array(clip)).float().permute(0, 3, 1, 2)  # Shape: (T, C, H, W)
            #print(clip_tensor.shape)
            # Apply custom preprocessing steps
            clip_tensor = self.preprocess_clip(clip_tensor)
            
            #print(clip_tensor.shape)
            # Add batch dimension
            clip_tensor = clip_tensor.unsqueeze(0).to(self.device)
    
            # Extract features
            clip_features = self.model.run(clip_tensor)
            features.append(clip_features)

        # Stack all clip features
        features = torch.stack(features)
        # Normalize features
        features = (features - features.mean(dim=0)) / (features.std(dim=0) + 1e-8)

        return features, frame_count

    def run(self, video_path: Path):
        features, frame_count = self.get_features(video_path)
        picks = np.arange(6, frame_count - 7, self.sample_rate)
        return features, picks