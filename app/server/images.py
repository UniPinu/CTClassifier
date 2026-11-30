"""NumPy -> PNG with Pillow (no matplotlib: faster, no fonts). Lung window by default."""
import base64
import io

import numpy as np
from PIL import Image, ImageDraw

LUNG = (-1000, 400)
ORANGE = np.array([0xEB, 0x68, 0x34], dtype=np.float32)   # Grad-CAM: single-hue alpha ramp


def to_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def b64(png: bytes) -> str:
    return base64.b64encode(png).decode()


def gray(arr2d, window=LUNG) -> np.ndarray:
    lo, hi = window
    return (np.clip((np.asarray(arr2d, dtype=np.float32) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)


def take(cube, axis, index=None):
    index = cube.shape[axis] // 2 if index is None else int(index)
    return np.take(cube, min(max(index, 0), cube.shape[axis] - 1), axis=axis)


def _cross(img: Image.Image, colour=(230, 40, 40)):
    d = ImageDraw.Draw(img)
    w, h = img.size
    cx, cy, r = w / 2, h / 2, max(4, w // 16)
    d.line([(cx - r, cy), (cx + r, cy)], fill=colour, width=max(1, w // 120))
    d.line([(cx, cy - r), (cx, cy + r)], fill=colour, width=max(1, w // 120))
    return img


def slice_image(cube, axis=0, window=LUNG, cross=True, size=160, index=None) -> Image.Image:
    sl = take(cube, axis, index)
    if axis != 0:                       # coronal / sagittal: head up
        sl = sl[::-1]
    img = Image.fromarray(gray(sl, window)).convert("RGB").resize((size, size), Image.BILINEAR)
    return _cross(img) if cross else img


def slice_png(cube, axis=0, window=LUNG, cross=True, size=160, index=None) -> bytes:
    return to_png(slice_image(cube, axis, window, cross, size, index))


def overlay_png(slice2d_hu, heat, size=160, window=LUNG, cross=False) -> bytes:
    """Grey CT slice with heat (0..1) as an orange alpha ramp. Never a rainbow."""
    base = gray(slice2d_hu, window).astype(np.float32)[..., None].repeat(3, axis=2)
    h = np.clip(np.asarray(heat, dtype=np.float32), 0, 1)
    if h.shape != base.shape[:2]:
        h = np.asarray(Image.fromarray((h * 255).astype(np.uint8)).resize(base.shape[1::-1], Image.BILINEAR)) / 255
    alpha = (0.75 * h)[..., None]
    out = base * (1 - alpha) + ORANGE * alpha
    img = Image.fromarray(out.clip(0, 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
    return to_png(_cross(img) if cross else img)


def mask_png(mask2d, size=120) -> bytes:
    img = Image.fromarray((np.asarray(mask2d) > 0).astype(np.uint8) * 255).convert("RGB")
    return to_png(img.resize((size, size), Image.NEAREST))


def montage_png(tiles: list[Image.Image], cols: int, pad=2) -> bytes:
    if not tiles:
        return to_png(Image.new("RGB", (1, 1)))
    w, h = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    out = Image.new("RGB", (cols * (w + pad) - pad, rows * (h + pad) - pad), (24, 24, 24))
    for i, t in enumerate(tiles):
        out.paste(t, ((i % cols) * (w + pad), (i // cols) * (h + pad)))
    return to_png(out)


# heat strips: sequential single hue (embeddings, >= 0) and diverging blue-grey-orange (GRU, -1..1)
_SEQ_LO, _SEQ_HI = np.array([243, 242, 253.]), np.array([83, 74, 183.])          # purple ramp
_DIV_NEG, _DIV_MID, _DIV_POS = np.array([42, 120, 214.]), np.array([225, 225, 225.]), np.array([235, 104, 52.])


def strip_colours(vec, kind="sequential"):
    v = np.asarray(vec, dtype=np.float32)
    if kind == "sequential":
        t = np.clip(v / (v.max() + 1e-8), 0, 1)[:, None]
        return _SEQ_LO * (1 - t) + _SEQ_HI * t
    t = np.clip(v, -1, 1)[:, None]
    return np.where(t < 0, _DIV_MID * (1 + t) + _DIV_NEG * (-t), _DIV_MID * (1 - t) + _DIV_POS * t)


def strip_png(vec, kind="sequential", cell=4, height=14) -> bytes:
    c = strip_colours(vec, kind).astype(np.uint8)
    img = np.repeat(np.repeat(c[None], height, axis=0), cell, axis=1)
    return to_png(Image.fromarray(img))
