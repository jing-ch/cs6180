"""Google Colab helpers.

Reading tens of thousands of small PNGs directly from Google Drive is very slow, so the SDT splits are kept
on Drive as one zip per split (train.zip, validation.zip, test.zip) and unpacked to the Colab machine's
local disk at the start of a session. Outputs (exports, LoRA weights, generated images) stay on Drive.

Create the zips on your own computer once (PNG is already compressed, so store without compression):
    cd <SDT folder> && zip -r -0 -q train.zip train && zip -r -0 -q validation.zip validation && zip -r -0 -q test.zip test
"""
import shutil
import subprocess
import time
from pathlib import Path

from . import config as C


def unpack_splits(drive_dir, splits=C.SPLITS, data_root=None):
    """Copy <drive_dir>/<split>.zip to local disk and unzip it so that <data_root>/<split>/labels.txt exists.
    Splits that are already unpacked are skipped, so the cell can be re-run."""
    drive_dir = Path(drive_dir)
    data_root = Path(data_root or C.DATA_ROOT)
    data_root.mkdir(parents=True, exist_ok=True)
    for split in splits:
        target = data_root / split
        if (target / "labels.txt").exists():
            print(f"{split}: already unpacked")
            continue
        src = drive_dir / f"{split}.zip"
        if not src.exists():
            raise FileNotFoundError(f"{src} not found - upload {split}.zip to {drive_dir}")
        t0 = time.time()
        local_zip = data_root / f"{split}.zip"
        shutil.copy(src, local_zip)                                    # one large sequential read from Drive
        tmp = data_root / f"_unpack_{split}"
        subprocess.run(["unzip", "-q", "-o", str(local_zip), "-d", str(tmp)], check=True)
        local_zip.unlink()
        labels = sorted(tmp.rglob("labels.txt"), key=lambda p: len(p.parts))
        if not labels:
            raise RuntimeError(f"no labels.txt inside {src}")
        shutil.move(str(labels[0].parent), str(target))
        shutil.rmtree(tmp, ignore_errors=True)
        n = sum(1 for _ in target.glob("image_*.png"))
        print(f"{split}: {n} images unpacked in {time.time() - t0:.0f} s")
