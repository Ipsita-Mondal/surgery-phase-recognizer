import os

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from .data import tool_columns

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def make_transform(train, img_size=224):
    if train:
        return T.Compose([
            T.RandomResizedCrop(img_size, scale=(0.7, 1.0)), T.RandomHorizontalFlip(),
            T.ColorJitter(0.2, 0.2, 0.2), T.ToTensor(), T.Normalize(MEAN, STD)])
    return T.Compose([T.Resize((img_size, img_size)), T.ToTensor(), T.Normalize(MEAN, STD)])


class FrameDataset(Dataset):
    """Yields (image, tool_labels, phase). tool_labels has length 0 if the dataset has none."""

    def __init__(self, df, root, train=False, img_size=224):
        self.df, self.root = df.reset_index(drop=True), root
        self.tf = make_transform(train, img_size)
        self.tool_cols = tool_columns(self.df)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(os.path.join(self.root, r["path"])).convert("RGB")
        tools = torch.tensor(r[self.tool_cols].values.astype(np.float32)) if self.tool_cols \
            else torch.zeros(0)
        return self.tf(img), tools, int(r["phase"])
