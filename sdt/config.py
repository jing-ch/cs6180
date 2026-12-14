"""Paths and constants shared by all notebooks.

Paths can be overridden with environment variables (the notebooks' setup cell does this on Colab):
    SDT_DATA   folder containing train/ validation/ test/   (default: the SDT project root)
    SDT_OUT    folder for exports, checkpoints and generated images (default: lora_prototype/outputs)
"""
import os
from pathlib import Path

PROTOTYPE_DIR = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("SDT_DATA", PROTOTYPE_DIR.parent))
OUT_ROOT = Path(os.environ.get("SDT_OUT", PROTOTYPE_DIR / "outputs"))

SPLITS = ("train", "validation", "test")          # train/validation = synthetic, test = real
MODALITIES = ("depth", "thermal")
MODALITY_CODE = {"depth": "d", "thermal": "t"}

POSE_NAMES = {0: "lying", 1: "sitting", 2: "standing", 3: "empty"}
EMPTY = 3

SDT_SIZE = (640, 480)                              # (w, h) of the raw SDT frames

# --- generator canvas ------------------------------------------------------------------------------
# The diffusers training script resizes + center-crops to a square. To keep the whole frame, SDT images
# are stretched 640x480 -> 512x512 for the generator and stretched back for evaluation.
CANVAS = 512

# --- fixed 16-bit -> 8-bit encoding (checked in notebook 01) -----------------------------------------
# Fixed ranges, not per-image stretching, so generated pixels can be mapped back to mm / degC.
# Depth value 0 means "no measurement" and keeps code 0; valid depths use codes 1..255.
DEPTH_RANGE_MM = (500.0, 8500.0)                   # synthetic max ~8.4 m, real max ~7.1 m
THERMAL_RANGE_C = (18.0, 40.0)                     # real 19.6-34.4 degC; synthetic background 22 degC

# --- dataset sizes ------------------------------------------------------------------------------------
EXPORT_PER_CLASS = 2500        # LoRA training frames per pose class (x2 modalities = 20k rows); None = all
EVAL_PER_CLASS = 250           # fidelity evaluation: prompts per class and modality (validation frames)
DOWNSTREAM_PER_CLASS = 1000    # downstream test: training images per class and modality, disjoint from eval
REAL_REF_PER_CLASS = 500       # real test frames per class exported as realism reference
SEED = 0

# --- generator ----------------------------------------------------------------------------------------
BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"


def out_dir(*parts):
    p = OUT_ROOT.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
