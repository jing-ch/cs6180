"""Writing datasets.

1. LoRA training data (notebook 02 -> 04): sharded parquet files with an image and a caption column,
   loadable with `datasets.load_dataset(<folder>)` and therefore directly usable by the diffusers script
   (`--train_data_dir <folder> --image_column image --caption_column text`).

2. Image sets (reference frames, generated images): a folder of PNGs + `metadata.jsonl`, one JSON object per
   image. Notebooks 05-07 only read this format:
     {"file_name": "images/00012.png", "modality": "thermal", "pose": 1, "box": [x0, y0, x1, y1] | null,
      "text": "...", "source": "validation/123", "model": "...", "seed": 0}
   Images are canvas-encoded (512x512, fixed 8-bit encoding); boxes are in 640x480 SDT coordinates and only
   known for SDT frames (generated text-only images have no box).
"""
import json
from pathlib import Path

import cv2
import numpy as np
from tqdm.auto import tqdm

from . import captions, encode, io
from . import config as C


def png_bytes(img):
    ok, buf = cv2.imencode(".png", img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    assert ok
    return buf.tobytes()


# ----------------------------------------------------------------------------- 1. training data (parquet)

def export_training_set(split, indices, out_dir, modalities=C.MODALITIES, shard_size=2000):
    """Parquet shards with columns image (gray PNG on the canvas), text, modality, pose, source.
    Every frame gives one row per modality."""
    import datasets  # only needed here

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = io.load_labels(split)
    features = datasets.Features({
        "image": datasets.Image(), "text": datasets.Value("string"), "modality": datasets.Value("string"),
        "pose": datasets.Value("int32"), "source": datasets.Value("string"),
    })
    rows, shard = [], 0

    def flush():
        nonlocal rows, shard
        if rows:
            datasets.Dataset.from_list(rows, features=features).to_parquet(str(out_dir / f"train-{shard:05d}.parquet"))
            rows, shard = [], shard + 1

    for n in tqdm(indices, desc=f"export {split}"):
        n, pose = int(n), int(labels.pose[n])
        for m in modalities:
            img = encode.physical_to_canvas(io.load_physical(split, m, n), m)
            rows.append({"image": {"bytes": png_bytes(img), "path": None}, "text": captions.caption(m, pose),
                         "modality": m, "pose": pose, "source": f"{split}/{n}"})
        if len(rows) >= shard_size:
            flush()
    flush()
    info = {"split": split, "frames": len(indices), "rows": len(indices) * len(modalities),
            "modalities": list(modalities), "canvas": C.CANVAS,
            "depth_range_mm": C.DEPTH_RANGE_MM, "thermal_range_c": C.THERMAL_RANGE_C}
    (out_dir / "export_info.json").write_text(json.dumps(info, indent=1))
    return info


# ----------------------------------------------------------------------------- 2. image sets (png + jsonl)

class ImageSet:
    """A folder of images with metadata.jsonl (see module docstring)."""

    def __init__(self, folder):
        self.dir = Path(folder)
        meta = self.dir / "metadata.jsonl"
        self.records = [json.loads(line) for line in open(meta)] if meta.exists() else []

    def __len__(self):
        return len(self.records)

    def filter(self, **kw):
        out = ImageSet.__new__(ImageSet)
        out.dir = self.dir
        out.records = [r for r in self.records if all(r.get(k) == v for k, v in kw.items())]
        return out

    def image(self, i):
        img = cv2.imread(str(self.dir / self.records[i]["file_name"]), cv2.IMREAD_UNCHANGED)
        return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    def physical(self, i):
        """Image mapped back to a 640x480 frame in mm / degC."""
        return encode.canvas_to_physical(self.image(i), self.records[i]["modality"])


class ImageSetWriter:
    def __init__(self, folder):
        self.dir = Path(folder)
        (self.dir / "images").mkdir(parents=True, exist_ok=True)
        self.f = open(self.dir / "metadata.jsonl", "w")
        self.count = 0

    def add(self, image, **record):
        """image: uint8 gray or RGB canvas image. record: metadata fields."""
        rec = dict(record)
        rec["file_name"] = f"images/{self.count:05d}.png"
        cv2.imwrite(str(self.dir / rec["file_name"]),
                    image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
        if isinstance(rec.get("box"), np.ndarray):
            rec["box"] = [round(float(v), 2) for v in rec["box"]]
        self.f.write(json.dumps(rec) + "\n")
        self.count += 1

    def close(self):
        self.f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def export_reference_set(split, indices, out_dir, modalities=C.MODALITIES):
    """SDT frames as an ImageSet (canvas-encoded), one record per (frame, modality), with the caption the
    generator would get for that label. Used as (a) the prompt list for generation, so generated and real
    sets match one to one, and (b) the "SDT render" / "real" reference in notebooks 05-07."""
    labels = io.load_labels(split)
    with ImageSetWriter(out_dir) as w:
        for n in tqdm(indices, desc=f"reference set {split}"):
            n, pose = int(n), int(labels.pose[n])
            for m in modalities:
                w.add(encode.physical_to_canvas(io.load_physical(split, m, n), m),
                      modality=m, pose=pose, box=None if pose == C.EMPTY else labels.box[n],
                      text=captions.caption(m, pose), source=f"{split}/{n}", model=f"sdt-{split}", seed=None)
    return ImageSet(out_dir)
