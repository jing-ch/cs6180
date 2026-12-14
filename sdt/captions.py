"""Captions for the generator. Kept short and fully determined by the labels, so text-only and
ControlNet generation get identical prompts."""
from . import config as C

MODALITY_TEXT = {"depth": "depth image", "thermal": "thermal image"}
POSE_TEXT = {0: "a person lying on the floor", 1: "a person sitting", 2: "a person standing", 3: "an empty room"}


def caption(modality, pose):
    where = "" if pose == C.EMPTY else " in a room"
    return f"{MODALITY_TEXT[modality]} of {POSE_TEXT[int(pose)]}{where}, ceiling camera view"
