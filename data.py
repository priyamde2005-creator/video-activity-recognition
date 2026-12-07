import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def read_frames(path, num_frames=16, size=224):
    """Uniformly sample num_frames from a video with OpenCV -> tensor (T,3,H,W)."""
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise ValueError(f"Cannot read video: {path}")
    idxs = np.linspace(0, max(total - 1, 0), num_frames).astype(int)
    frames, last = [], None
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            frame = last if last is not None else np.zeros((size, size, 3), np.uint8)
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (size, size))
        last = frame
        frames.append(frame)
    cap.release()
    arr = (np.stack(frames).astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(arr).permute(0, 3, 1, 2)


class VideoFolder(Dataset):
    """Expects root/<class_name>/<video>.avi|mp4 (UCF101 layout)."""

    def __init__(self, root, classes=None, num_frames=16, max_per_class=None):
        self.num_frames = num_frames
        self.classes = classes or sorted(
            d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
        self.samples = []
        for ci, c in enumerate(self.classes):
            files = sorted(f for f in os.listdir(os.path.join(root, c))
                           if f.lower().endswith((".avi", ".mp4", ".mov")))
            if max_per_class:
                files = files[:max_per_class]
            self.samples += [(os.path.join(root, c, f), ci) for f in files]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        return read_frames(path, self.num_frames), y
