from __future__ import annotations

import random
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader


class ArrayDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray):
        self.x = x
        self.y = y

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(prefer_gpu: bool = True) -> torch.device:
    if prefer_gpu and torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, num_workers: int) -> DataLoader:
    return DataLoader(ArrayDataset(x, y), batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=torch.cuda.is_available(), persistent_workers=num_workers > 0)


def train_one_epoch(model, loader, optimizer, loss_fn, device: torch.device) -> float:
    model.train()
    total_loss = 0.0
    count = 0
    for xb, yb in loader:
        xb = xb.to(device)
        yb = yb.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(xb)
        loss = loss_fn(logits, yb)
        loss.backward()
        optimizer.step()
        batch_n = xb.size(0)
        total_loss += float(loss.item()) * batch_n
        count += batch_n
    return total_loss / max(1, count)


@torch.no_grad()
def predict_proba(model, loader, device: torch.device) -> np.ndarray:
    model.eval()
    outputs = []
    for xb, _ in loader:
        xb = xb.to(device)
        logits = model(xb)
        outputs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(outputs, axis=0)
