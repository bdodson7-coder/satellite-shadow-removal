"""Per-pixel features. Computed on the 2-D image first (so neighborhoods work), then flattened.

color_features   -> 6 columns: R, G, B, V (brightness), S (saturation), blue ratio
context_features -> 6 more: local mean V (7x7), relative V, local std V (texture),
                    Sobel edge strength, Gaussian-blurred V at sigma 4 and 12
"""
import numpy as np
from scipy import ndimage

LOCAL_WINDOW = 7          # neighborhood size (pixels) for local mean and texture
BLUR_SIGMAS = (4, 12)     # Gaussian blur sizes for multi-scale brightness
V_COL = 3                 # column of brightness V in the feature matrix

COLOR_NAMES = ["R", "G", "B", "V", "S", "blue_ratio"]
CONTEXT_NAMES = ["local_mean_V", "relative_V", "local_std_V", "edge", "blur_V_4", "blur_V_12"]


def _color(img):
    """Color features as an HxWx6 array, plus brightness V (HSV value = max of R, G, B)."""
    rgb = img.astype(np.float32) / 255
    v = rgb.max(-1)
    s = np.where(v > 0, (v - rgb.min(-1)) / np.maximum(v, 1e-6), 0)
    br = rgb[..., 2] / np.maximum(rgb.sum(-1), 1e-6)
    return np.dstack([rgb, v, s, br]), v


def image_features(img, context=True):
    """img: HxWx3 uint8 -> (H*W, n_features) float32. Borders use reflect padding."""
    col, v = _color(img)
    feats = [col]
    if context:
        m = ndimage.uniform_filter(v, LOCAL_WINDOW, mode="reflect")
        sq = ndimage.uniform_filter(v * v, LOCAL_WINDOW, mode="reflect")
        std = np.sqrt(np.maximum(sq - m * m, 0))             # local standard deviation (texture)
        edge = np.hypot(ndimage.sobel(v, 0, mode="reflect"), ndimage.sobel(v, 1, mode="reflect"))
        feats.append(np.dstack([m, v / np.maximum(m, 1e-3), std, edge] +
                               [ndimage.gaussian_filter(v, s, mode="reflect") for s in BLUR_SIGMAS]))
    f = np.dstack(feats)
    return f.reshape(-1, f.shape[-1]).astype(np.float32)


def feature_names(context=True):
    """Column names matching image_features(img, context)."""
    return COLOR_NAMES + (CONTEXT_NAMES if context else [])
