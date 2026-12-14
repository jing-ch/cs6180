"""Pose classifier used to measure generated images (notebook 05) and for the downstream test (06).

ResNet-18 on one 8-bit channel, 4 classes (lying / sitting / standing / empty), one model per modality.
All inputs are canvas-encoded uint8 images (sdt.encode), i.e. exactly what the generator produces, so real,
synthetic and generated images go through the same preprocessing.
"""
from dataclasses import dataclass

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Dataset

from . import config as C
from . import encode, io

INPUT_SIZE = 256           # canvas downsampled 2x to keep training cheap


def device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _prep(img_u8):
    """uint8 canvas image (gray or RGB) -> float tensor (1, S, S) in [0, 1]."""
    code = encode.rgb_to_code(img_u8)
    code = cv2.resize(code, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(code / 255.0).float()[None]


def _augment(x):
    if torch.rand(1) < 0.5:
        x = x.flip(-1)
    dx, dy = np.random.randint(-12, 13, size=2)
    return torch.roll(x, shifts=(int(dy), int(dx)), dims=(-2, -1))


# ----------------------------------------------------------------------------- datasets

class SDTDataset(Dataset):
    """Raw SDT split -> canvas-encoded tensors."""

    def __init__(self, split, modality, indices=None, augment=False):
        self.split, self.modality, self.augment = split, modality, augment
        self.labels = io.load_labels(split)
        self.indices = np.arange(len(self.labels)) if indices is None else np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        n = int(self.indices[i])
        x = _prep(encode.physical_to_canvas(io.load_physical(self.split, self.modality, n), self.modality))
        return (_augment(x) if self.augment else x), int(self.labels.pose[n])


class ImageSetDataset(Dataset):
    """An sdt.export.ImageSet (reference or generated) -> (tensor, requested pose)."""

    def __init__(self, image_set, augment=False):
        self.set, self.augment = image_set, augment

    def __len__(self):
        return len(self.set)

    def __getitem__(self, i):
        x = _prep(self.set.image(i))
        return (_augment(x) if self.augment else x), int(self.set.records[i]["pose"])


# ----------------------------------------------------------------------------- model

def make_pose_classifier(n_classes=len(C.POSE_NAMES), pretrained=False):
    """ResNet-18 with a 1-channel stem. pretrained=True starts from ImageNet weights (summed over RGB)."""
    weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
    net = torchvision.models.resnet18(weights=weights)
    w = net.conv1.weight.data.sum(1, keepdim=True)
    net.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
    if pretrained:
        net.conv1.weight.data = w
    net.fc = nn.Linear(net.fc.in_features, n_classes)
    return net


@dataclass
class TrainResult:
    model: nn.Module
    history: list


def train_classifier(train_ds, val_ds=None, epochs=5, batch_size=64, lr=1e-3, num_workers=4, seed=C.SEED,
                     pretrained=False, dev=None):
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = dev or device()
    net = make_pose_classifier(pretrained=pretrained).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    loader = DataLoader(train_ds, batch_size, shuffle=True, num_workers=num_workers, drop_last=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * len(loader))
    history = []
    for ep in range(epochs):
        net.train()
        tot, n = 0.0, 0
        for x, y in loader:
            x, y = x.to(dev), y.to(dev)
            loss = F.cross_entropy(net(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            tot, n = tot + loss.item() * len(y), n + len(y)
        rec = {"epoch": ep, "train_loss": tot / n}
        if val_ds is not None:
            rec["val_acc"] = evaluate_classifier(net, val_ds, batch_size, num_workers, dev)["accuracy"]
        history.append(rec)
        print(rec)
    return TrainResult(net, history)


@torch.no_grad()
def predict_classifier(net, ds, batch_size=128, num_workers=4, dev=None, return_probs=False):
    """Returns (targets, predictions[, probabilities])."""
    dev = dev or next(net.parameters()).device
    net.eval()
    probs, targets = [], []
    for x, y in DataLoader(ds, batch_size, num_workers=num_workers):
        probs.append(F.softmax(net(x.to(dev)), 1).cpu())
        targets.append(torch.as_tensor(y))
    p = torch.cat(probs).numpy()
    y = torch.cat(targets).numpy()
    return (y, p.argmax(1), p) if return_probs else (y, p.argmax(1))


def evaluate_classifier(net, ds, batch_size=128, num_workers=4, dev=None):
    from .metrics import confusion, per_class_agreement
    y, p = predict_classifier(net, ds, batch_size, num_workers, dev)
    return {"accuracy": float((y == p).mean()), "per_class": per_class_agreement(y, p), "confusion": confusion(y, p)}


# ----------------------------------------------------------------------------- checkpoints

def save(net, path, **meta):
    torch.save({"state_dict": net.state_dict(), "meta": meta}, path)


def load_pose_classifier(path, dev=None):
    net = make_pose_classifier()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["state_dict"])
    return net.to(dev or device()).eval()
