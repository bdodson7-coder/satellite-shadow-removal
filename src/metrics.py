"""Pixel-level detection metrics computed from confusion counts.

Counts are always ordered [TP, FP, FN, TN]. Pooling counts over many images and then computing a
metric weights every pixel equally (large shadows count more than small ones).

Bootstrap intervals resample CLUSTERS of test images, separately within each city (stratified). Here a
cluster is one of ShadowTransfer's sampling sessions: the 5-10 test photos of a batch the dataset drew with one
random seed. Each photo is centred on a random point in the city (photos from the same source tile are >= 230 m
apart; Mittal et al. 21), so a session is not a group of neighbours.
Resampling whole sessions is a cautious choice; clusters=None resamples single photos and gives
nearly the same F1 intervals (bounds differ by <= 0.002; network F1 0.708-0.742 vs 0.710-0.743). The paired
difference tests mostly agree too, except logistic regression - K-means, which is significant only with sessions
(99.2% interval 0.003-0.049 with sessions vs -0.0005-0.050 with single photos).
"""
import numpy as np


def counts(pred, true):
    """Confusion counts [TP, FP, FN, TN] for two boolean arrays of the same shape."""
    pred, true = np.asarray(pred, bool), np.asarray(true, bool)
    return np.array([(pred & true).sum(), (pred & ~true).sum(),
                     (~pred & true).sum(), (~pred & ~true).sum()], dtype=np.int64)


def metrics(c):
    """Accuracy, precision, recall, F1 and IoU from counts [TP, FP, FN, TN]."""
    tp, fp, fn, tn = (int(x) for x in c)
    return {"accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
            "precision": tp / max(tp + fp, 1),
            "recall": tp / max(tp + fn, 1),
            "f1": 2 * tp / max(2 * tp + fp + fn, 1),
            "iou": tp / max(tp + fp + fn, 1)}


def f1(c):
    """F1 = 2TP / (2TP + FP + FN) from counts [TP, FP, FN, TN] (a single vector or an array of them)."""
    c = np.asarray(c)
    return 2 * c[..., 0] / np.maximum(2 * c[..., 0] + c[..., 1] + c[..., 2], 1)


def by_cluster(per_image, groups, clusters):
    """Sum per-image counts within each cluster. Returns (cluster counts, city of each cluster)."""
    if clusters is None:
        return np.asarray(per_image), np.asarray(groups)
    u, inv = np.unique(np.asarray(clusters), return_inverse=True)
    out = np.zeros((len(u), per_image.shape[1]), np.int64)
    np.add.at(out, inv, per_image)
    g = np.empty(len(u), dtype=np.asarray(groups).dtype)
    g[inv] = groups
    return out, g


def _resample(groups, n_boot, seed):
    """(n_boot, n_images) index matrix that resamples images with replacement within each group."""
    rng, groups = np.random.default_rng(seed), np.asarray(groups)
    cols = []
    for g in np.unique(groups):
        members = np.flatnonzero(groups == g)
        cols.append(members[rng.integers(0, len(members), size=(n_boot, len(members)))])
    return np.concatenate(cols, axis=1)


def bootstrap_f1(per_image, groups, n_boot=1000, seed=0, level=0.95, clusters=None):
    """Confidence interval (low, high) of pooled F1. per_image: (n_images, 4) counts;
    groups: the city of each image (resampling is stratified by city); clusters: e.g. sampling sessions."""
    per_image, groups = by_cluster(per_image, groups, clusters)
    f = f1(per_image[_resample(groups, n_boot, seed)].sum(1))
    a = (1 - level) / 2 * 100
    return float(np.percentile(f, a)), float(np.percentile(f, 100 - a))


def bootstrap_macro_f1(per_image, groups, n_boot=1000, seed=0, level=0.95, clusters=None):
    """Interval of the macro F1 (mean of the per-group pooled F1s)."""
    per_image, groups = by_cluster(per_image, groups, clusters)
    idx = _resample(groups, n_boot, seed)
    f = np.mean([f1(per_image[idx[:, groups[idx[0]] == g]].sum(1)) for g in np.unique(groups)], axis=0)
    a = (1 - level) / 2 * 100
    return float(np.percentile(f, a)), float(np.percentile(f, 100 - a))


def paired_bootstrap_diff(per_a, per_b, groups, n_boot=1000, seed=0, level=0.95, clusters=None):
    """F1(a) - F1(b) and its interval, scoring both models on the same resampled test images."""
    per_a, g = by_cluster(per_a, groups, clusters)
    per_b, groups = by_cluster(per_b, groups, clusters)
    idx = _resample(groups, n_boot, seed)
    d = f1(per_a[idx].sum(1)) - f1(per_b[idx].sum(1))
    a = (1 - level) / 2 * 100
    return float(f1(per_a.sum(0)) - f1(per_b.sum(0))), float(np.percentile(d, a)), float(np.percentile(d, 100 - a))


def per_image_f1(per_image):
    """F1 for each image; NaN for images with no shadow in either the truth or the prediction."""
    tp, fp, fn = per_image[:, 0], per_image[:, 1], per_image[:, 2]
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), np.nan)
