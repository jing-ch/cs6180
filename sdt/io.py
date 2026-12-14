"""Reading the raw SDT files."""
from dataclasses import dataclass

import cv2
import numpy as np

from . import config as C


@dataclass
class Labels:
    split: str
    pose: np.ndarray          # (N,) int, see config.POSE_NAMES
    box: np.ndarray           # (N, 4) float xMin, yMin, xMax, yMax in 640x480 pixels; -1 for empty rooms

    def __len__(self):
        return len(self.pose)

    def indices(self, pose=None):
        return np.arange(len(self)) if pose is None else np.flatnonzero(self.pose == pose)


def load_labels(split):
    a = np.loadtxt(C.DATA_ROOT / split / "labels.txt", delimiter=",")
    return Labels(split, a[:, 0].astype(int), a[:, 1:])


def image_path(split, modality, n):
    return C.DATA_ROOT / split / f"image_{C.MODALITY_CODE[modality]}_{n}.png"


def load_raw(split, modality, n):
    """uint16 (480, 640): depth in mm (0 = invalid) or thermal in Kelvin*100."""
    img = cv2.imread(str(image_path(split, modality, n)), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(image_path(split, modality, n))
    return img


def kelvin100_to_celsius(t):
    return (t.astype(np.float32) - 27315) / 100


def celsius_to_kelvin100(c):
    return np.clip(np.round(c * 100 + 27315), 0, 65535).astype(np.uint16)


def load_physical(split, modality, n):
    """float32 frame in physical units: depth mm (0 = invalid) or thermal degC."""
    raw = load_raw(split, modality, n)
    return raw.astype(np.float32) if modality == "depth" else kelvin100_to_celsius(raw)


def stratified_indices(labels, per_class, seed=C.SEED, classes=None):
    """Random indices with `per_class` samples of every pose class (all of them if per_class is None)."""
    rng = np.random.default_rng(seed)
    classes = C.POSE_NAMES if classes is None else classes
    out = []
    for k in classes:
        idx = labels.indices(k)
        out.append(idx if per_class is None or per_class >= len(idx) else rng.choice(idx, per_class, replace=False))
    out = np.concatenate(out)
    rng.shuffle(out)
    return out
