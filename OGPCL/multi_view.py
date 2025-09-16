import torch
from torch.utils.data import Dataset
import numpy as np
from torchvision import transforms
import random

class RadHARDatasetMultiView(Dataset):
    def __init__(self, npz_path, label_map=None, transform=None, augment=False):
        data = np.load(npz_path, allow_pickle=True)
        self.features = data['arr_0']
        self.labels = data['arr_1']
        self.transform = transform
        self.augment = augment

        if label_map is None:
            unique_labels = sorted(set(self.labels))
            self.label_map = {label: i for i, label in enumerate(unique_labels)}
        else:
            self.label_map = label_map
        self.label_ids = np.array([self.label_map[label] for label in self.labels])

    def __getitem__(self, idx):
        x = self.features[idx].astype(np.float32)
        y = self.label_ids[idx]

        top_views, front_views, side_views = [], [], []
        for t in range(x.shape[0]):
            frame = x[t]
            top_views.append(frame.max(axis=0))
            front_views.append(frame.max(axis=1))
            side_views.append(frame.max(axis=2))

        top_views = torch.from_numpy(np.array(top_views, dtype=np.float32)).unsqueeze(1)
        front_views = torch.from_numpy(np.array(front_views, dtype=np.float32)).unsqueeze(1)
        side_views = torch.from_numpy(np.array(side_views, dtype=np.float32)).unsqueeze(1)

        if self.augment and random.random() < 0.5:
            noise_level = 0.01
            top_views += torch.randn_like(top_views) * noise_level
            front_views += torch.randn_like(front_views) * noise_level
            side_views += torch.randn_like(side_views) * noise_level

        return (top_views, front_views, side_views), torch.tensor(y).long()

    def __len__(self):
        return len(self.features)