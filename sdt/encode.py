"""Fixed, invertible-up-to-quantization mapping between physical SDT values and 8-bit images,
plus the geometric mapping between the 640x480 SDT frame and the square generator canvas."""
import cv2
import numpy as np

from . import config as C

# ----------------------------------------------------------------------------- value encoding


def depth_to_u8(depth_mm, rng=C.DEPTH_RANGE_MM):
    """mm -> uint8. 0 (invalid) stays 0; valid depths are mapped linearly to 1..255 (near = dark)."""
    lo, hi = rng
    valid = depth_mm > 0
    code = 1 + np.clip((depth_mm - lo) / (hi - lo), 0, 1) * 254
    return np.where(valid, np.round(code), 0).astype(np.uint8)


def u8_to_depth(code, rng=C.DEPTH_RANGE_MM, invalid_below=0.5):
    """uint8/float code -> mm. Codes below `invalid_below` (after decoding a generated image) are invalid."""
    lo, hi = rng
    code = code.astype(np.float32)
    depth = lo + (code - 1) / 254 * (hi - lo)
    return np.where(code < invalid_below, 0, np.maximum(depth, lo)).astype(np.float32)


def thermal_to_u8(celsius, rng=C.THERMAL_RANGE_C):
    lo, hi = rng
    return np.round(np.clip((celsius - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def u8_to_thermal(code, rng=C.THERMAL_RANGE_C):
    lo, hi = rng
    return (lo + code.astype(np.float32) / 255 * (hi - lo)).astype(np.float32)


def to_u8(physical, modality):
    return depth_to_u8(physical) if modality == "depth" else thermal_to_u8(physical)


def from_u8(code, modality):
    return u8_to_depth(code) if modality == "depth" else u8_to_thermal(code)


def rgb_to_code(img):
    """Generated RGB (H, W, 3) -> single-channel code (channel mean; the generator is trained on gray)."""
    img = np.asarray(img)
    return img.astype(np.float32).mean(axis=2) if img.ndim == 3 else img.astype(np.float32)


# ----------------------------------------------------------------------------- geometry


def resize_depth(depth, size, min_valid=0.5):
    """Mask-aware resize: invalid (0) pixels do not bleed into valid ones; a target pixel is valid
    if at least `min_valid` of its source area was valid."""
    valid = (depth > 0).astype(np.float32)
    interp = cv2.INTER_AREA if size[0] < depth.shape[1] else cv2.INTER_LINEAR
    num = cv2.resize(depth * valid, size, interpolation=interp)
    den = cv2.resize(valid, size, interpolation=interp)
    out = np.where(den >= min_valid, num / np.maximum(den, 1e-6), 0)
    return out.astype(np.float32)


def resize_image(img, size):
    interp = cv2.INTER_AREA if size[0] < img.shape[1] else cv2.INTER_LINEAR
    return cv2.resize(img, size, interpolation=interp)


def resize_mask(mask, size):
    return cv2.resize(mask.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)


def canvas_scale(src_size=C.SDT_SIZE, canvas=C.CANVAS):
    return canvas / src_size[0], canvas / src_size[1]


def box_to_canvas(box, src_size=C.SDT_SIZE, canvas=C.CANVAS):
    if box is None or box[0] < 0:
        return None
    sx, sy = canvas_scale(src_size, canvas)
    return np.array([box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy], np.float32)


def box_from_canvas(box, dst_size=C.SDT_SIZE, canvas=C.CANVAS):
    if box is None:
        return None
    sx, sy = canvas_scale(dst_size, canvas)
    return np.array([box[0] / sx, box[1] / sy, box[2] / sx, box[3] / sy], np.float32)


def physical_to_canvas(physical, modality, canvas=C.CANVAS):
    """Physical frame (480x640) -> uint8 canvas image (canvas x canvas)."""
    size = (canvas, canvas)
    if modality == "depth":
        return depth_to_u8(resize_depth(physical, size))
    return thermal_to_u8(resize_image(physical, size))


def canvas_to_physical(img, modality, size=C.SDT_SIZE):
    """Generated canvas image (RGB or gray, uint8) -> physical frame at SDT size."""
    code = rgb_to_code(img)
    if modality == "depth":
        # resize the code first (nearest keeps dropout holes crisp), then decode
        code = cv2.resize(code, size, interpolation=cv2.INTER_NEAREST)
    else:
        code = cv2.resize(code, size, interpolation=cv2.INTER_LINEAR)
    return from_u8(code, modality)
