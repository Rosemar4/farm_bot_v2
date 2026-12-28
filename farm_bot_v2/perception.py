"""Pure NumPy perception functions; depth predictions remain relative."""
import math
import numpy as np


def model_size(height, width, edge=280, patch=14):
    """Preserve aspect ratio approximately and round to DINOv2 patch size."""
    if min(height, width, edge, patch) <= 0:
        raise ValueError('Invalid image or model size')
    scale = edge / max(height, width)
    return tuple(max(patch, round(n * scale / patch) * patch)
                 for n in (height, width))


def soil_mask(rgb):
    """Simple brown-soil cue for the existing synthetic farm world."""
    rgb = np.asarray(rgb, dtype=np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    peak = rgb.max(axis=-1)
    saturation = (peak - rgb.min(axis=-1)) / np.maximum(peak, 1)
    return ((r > 35) & (r > g * 1.08) & (g > b * 1.06) &
            (saturation > 0.09) & (saturation < 0.90))


def crop_bounds(shape):
    """Common crop for depth, RGB and debug images."""
    h, w = shape[:2]
    return int(h * 0.40), int(h * 0.90), [0, w // 3, 2 * w // 3, w]


def score_scene(rgb, inverse_depth, soil_weight=0.72, min_soil=0.20):
    """Return left/centre/right visual scores, soil fractions and depth map.

    The model produces relative inverse depth (larger values are nearer).
    Normalization is local to the frame. Scores have no metric units.
    A region with little visible soil is penalized even if it appears far away.
    """
    rgb = np.asarray(rgb)
    d = np.asarray(inverse_depth, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or d.shape != rgb.shape[:2]:
        raise ValueError('RGB and depth shapes do not agree')
    if min(d.shape) < 9 or not np.isfinite(d).all():
        raise ValueError('Missing or invalid depth')
    if not (0 <= soil_weight <= 1 and 0 <= min_soil <= 1):
        raise ValueError('Invalid perception weights')
    y0, y1, xs = crop_bounds(d.shape)
    roi = d[y0:y1, :]
    near, far = np.percentile(roi, [95, 5])
    contrast = near - far
    if not math.isfinite(contrast) or contrast <= max(abs(near), abs(far), 1.) * 1e-5:
        raise ValueError('Flat depth prediction; cannot rank corridors')
    normalized = np.clip((d - far) / contrast, 0, 1)
    mask = soil_mask(rgb)
    scores, fractions = [], []
    for x0, x1 in zip(xs[:-1], xs[1:]):
        soil = float(mask[y0:y1, x0:x1].mean())
        # A nearer object occupies a high inverse-depth percentile. Use the
        # 65th percentile to reduce the influence of individual noisy pixels.
        openness = 1.0 - float(np.percentile(normalized[y0:y1, x0:x1], 65))
        score = soil_weight * soil + (1.0 - soil_weight) * openness
        # Non-soil corridors may guide an in-place turn, but not translation.
        if soil < min_soil:
            score *= 0.3
        scores.append(score)
        fractions.append(soil)
    return tuple(scores), tuple(fractions), normalized
