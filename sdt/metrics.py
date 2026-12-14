"""Label-fidelity and realism metrics."""
import numpy as np

from . import config as C


def pose_agreement(requested, predicted):
    return float((np.asarray(requested) == np.asarray(predicted)).mean())


def confusion(requested, predicted, n_classes=len(C.POSE_NAMES)):
    cm = np.zeros((n_classes, n_classes), int)
    for r, p in zip(requested, predicted):
        cm[r, p] += 1
    return cm


def per_class_agreement(requested, predicted):
    requested, predicted = np.asarray(requested), np.asarray(predicted)
    return {C.POSE_NAMES[k]: float((predicted[requested == k] == k).mean())
            for k in C.POSE_NAMES if (requested == k).any()}


def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=0):
    """Percentile bootstrap confidence interval of the mean of a 0/1 or float array."""
    values = np.asarray(values, float)
    rng = np.random.default_rng(seed)
    means = rng.choice(values, (n_boot, len(values)), replace=True).mean(1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


# ----------------------------------------------------------------------------- realism (FID / KID)

def _to_uint8_rgb_batch(images, size=299):
    import cv2
    import torch
    batch = []
    for img in images:
        img = img if img.ndim == 3 else np.repeat(img[..., None], 3, axis=2)
        batch.append(cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA))
    return torch.from_numpy(np.stack(batch)).permute(0, 3, 1, 2).contiguous()


def fid_kid(real_images, fake_images, batch_size=64, kid_subset=500, device="cpu"):
    """FID and KID (mean, std) between two lists of uint8 images (gray or RGB), via torchmetrics
    (Inception-v3 features). Inception was trained on RGB photos: compare models under identical settings
    only, and don't read absolute values as quality."""
    from torchmetrics.image.fid import FrechetInceptionDistance
    from torchmetrics.image.kid import KernelInceptionDistance

    fid = FrechetInceptionDistance(feature=2048).to(device)
    kid = KernelInceptionDistance(subset_size=min(kid_subset, len(real_images), len(fake_images))).to(device)
    for imgs, real in ((real_images, True), (fake_images, False)):
        for i in range(0, len(imgs), batch_size):
            b = _to_uint8_rgb_batch(imgs[i:i + batch_size]).to(device)
            fid.update(b, real=real)
            kid.update(b, real=real)
    kid_mean, kid_std = kid.compute()
    return {"fid": float(fid.compute()), "kid_mean": float(kid_mean), "kid_std": float(kid_std)}
