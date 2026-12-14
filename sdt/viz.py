"""Display helpers (same adjustments as src/visualize_test_samples.ipynb)."""
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from . import config as C

BOX_COLORS = {0: "#ff3b30", 1: "#34c759", 2: "#0a84ff", 3: "white"}
DEPTH_CMAP = plt.get_cmap("gray").copy()
DEPTH_CMAP.set_bad("black")


def depth_display(depth_mm, lo_pct=1, hi_pct=99):
    """Per-image percentile stretch of valid pixels; invalid pixels masked (shown black)."""
    valid = depth_mm > 0
    if not valid.any():
        return np.ma.masked_all(depth_mm.shape)
    lo, hi = np.percentile(depth_mm[valid], [lo_pct, hi_pct])
    out = np.clip((depth_mm - lo) / max(hi - lo, 1), 0, 1)
    return np.ma.masked_array(out, mask=~valid)


def thermal_display_range(celsius, lo_pct=1, hi_pct=99.5, min_span=6.0):
    lo, hi = np.percentile(celsius, [lo_pct, hi_pct])
    return lo, max(hi, lo + min_span)


def show_physical(ax, img, modality, title=None, fixed=False):
    """img in mm / degC. fixed=True uses the fixed encoding ranges instead of a per-image stretch."""
    if modality == "depth":
        if fixed:
            ax.imshow(np.ma.masked_array(img, img <= 0), cmap=DEPTH_CMAP, vmin=C.DEPTH_RANGE_MM[0], vmax=C.DEPTH_RANGE_MM[1])
        else:
            ax.imshow(depth_display(img), cmap=DEPTH_CMAP, vmin=0, vmax=1)
    else:
        lo, hi = C.THERMAL_RANGE_C if fixed else thermal_display_range(img)
        ax.imshow(img, cmap="inferno", vmin=lo, vmax=hi)
    if title:
        ax.set_title(title, fontsize=9)
    ax.set_axis_off()


def draw_box(ax, box, pose, label=True, **kw):
    color = BOX_COLORS[int(pose)]
    if box is not None and box[0] >= 0:
        x0, y0, x1, y1 = box
        ax.add_patch(patches.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=kw.get("lw", 2),
                                       ec=kw.get("color", color), ls=kw.get("ls", "-")))
    if label:
        ax.text(4, 4, C.POSE_NAMES[int(pose)], va="top", ha="left", fontsize=8, color="black",
                bbox=dict(boxstyle="round,pad=0.2", fc=color, ec="none", alpha=0.9))


def draw_mask_outline(ax, mask, color="cyan", lw=1):
    if mask is not None and mask.any():
        ax.contour(mask.astype(float), levels=[0.5], colors=color, linewidths=lw)


def grid(n, cols=4, size=3.2, aspect=0.75):
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(size * cols, size * aspect * rows + 0.3 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.set_axis_off()
    return fig, axes
