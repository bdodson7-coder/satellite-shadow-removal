"""Shadow detectors and the spatial cleanup step.

Baselines (brightness only):
  BrightnessShadow  one global brightness cutoff: V < t is shadow (t tuned on validation)
  OtsuShadow        a per-image cutoff found by Otsu's method on V, with the same guard as k-means
Compared models:
  KMeansShadow      clusters each image's pixels without looking at any mask; the darkest cluster(s)
                    are called shadow if they are clearly darker than the image average. Its settings
                    (k, rule, guard) are chosen on labeled validation images, so it is label-free at
                    prediction time but not during tuning.
  LogisticShadow    supervised linear model (2-class version of HW 9)
  MLPShadow         supervised neural network with ReLU hidden layer(s) (like the EC assignment)

Every detector has predict_features(F, shape) and predict_image(img) -> boolean HxW mask (True = shadow).
"""
import numpy as np
from scipy import ndimage
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from data import SEED
from features import V_COL, image_features

CLEANUP_SIZE = 3                                        # side of the square structuring element
THRESHOLD_GRID = np.round(np.linspace(0.05, 0.95, 37), 3)   # probability cutoffs tried on validation


def cleanup(mask, size=CLEANUP_SIZE):
    """Spatial cleanup: opening removes isolated speckle, closing fills small holes.

    The mask is edge-padded first so shadows touching the image border are not eroded."""
    st, p = np.ones((size, size), bool), size
    m = np.pad(mask, p, mode="edge")
    return ndimage.binary_closing(ndimage.binary_opening(m, st), st)[p:-p, p:-p]


class _Detector:
    """Shared: compute features from an image, then predict."""
    context = False

    def predict_image(self, img):
        return self.predict_features(image_features(img, self.context), img.shape[:2])


class BrightnessShadow(_Detector):
    """Baseline: every pixel with brightness V below one global cutoff is shadow."""

    def __init__(self, t=0.3):
        self.t = t

    def predict_features(self, F, shape):
        return (F[:, V_COL] < self.t).reshape(shape)


def otsu_threshold(v, bins=128):
    """Otsu's method: the cutoff on v (values in 0..1) that maximizes the between-class variance."""
    hist, edges = np.histogram(v, bins=bins, range=(0, 1))
    p = hist / max(hist.sum(), 1)
    centers = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p); w1 = 1 - w0
    mu0 = np.cumsum(p * centers); mu = mu0[-1]
    between = (mu * w0 - mu0) ** 2 / np.maximum(w0 * w1, 1e-12)
    return float(edges[int(np.argmax(between[:-1])) + 1])


class OtsuShadow(_Detector):
    """Baseline: per-image Otsu cutoff on V. The dark class is shadow only if its mean V is at most
    guard x the image's mean V (the same guard idea as k-means)."""

    def __init__(self, guard=0.7):
        self.guard = guard

    @staticmethod
    def dark_ratio(F):
        """(dark-class mask, dark-class mean V / image mean V) for one image."""
        v = F[:, V_COL]
        dark = v < otsu_threshold(v)
        return dark, (v[dark].mean() / max(v.mean(), 1e-6)) if dark.any() else np.inf

    def predict_features(self, F, shape):
        dark, ratio = self.dark_ratio(F)
        return (dark if ratio <= self.guard else np.zeros_like(dark)).reshape(shape)


class KMeansShadow(_Detector):
    """Unsupervised per-image shadow detector.

    k            number of clusters per image
    rule         "darkest": only the darkest cluster can be shadow;
                 "all": every cluster that passes the guard is shadow
    guard        a cluster counts as shadow only if its mean brightness V is at most
                 guard x the image's mean V (so shadow-free images like lakes are left alone)
    context      use the 12 color+context features instead of the 6 color features
    fit_pixels   KMeans is fitted on this many random pixels, then every pixel is assigned
                 (the generator is re-seeded per image, which makes predictions deterministic)
    """
    N_INIT = 3

    def __init__(self, k=4, guard=0.7, rule="darkest", context=False, fit_pixels=6000, seed=SEED):
        self.k, self.guard, self.rule, self.context = k, guard, rule, context
        self.fit_pixels, self.seed = fit_pixels, seed

    def clusters(self, F):
        """Cluster one image. Returns (rank, ratio): rank[i] = brightness rank of pixel i's cluster
        (0 = darkest), ratio[j] = mean V of the j-th darkest cluster / image mean V (ascending)."""
        v = F[:, V_COL]
        F = F.astype(np.float64)                           # float64: same clusters on every run/thread count
        Z = (F - F.mean(0)) / (F.std(0) + 1e-6)            # standardize within the image
        rng = np.random.default_rng(self.seed)
        km = KMeans(self.k, n_init=self.N_INIT, random_state=self.seed)
        km.fit(Z[rng.choice(len(Z), min(self.fit_pixels, len(Z)), replace=False)])
        lab = km.predict(Z)
        means = np.array([v[lab == c].mean() if (lab == c).any() else np.inf for c in range(self.k)])
        order = np.argsort(means)
        rank = np.empty(self.k, int); rank[order] = np.arange(self.k)
        return rank[lab], means[order] / max(v.mean(), 1e-6)

    @staticmethod
    def n_shadow(ratio, guard, rule):
        """How many of the darkest clusters are called shadow."""
        n = int((ratio <= guard).sum())
        return min(n, 1) if rule == "darkest" else n

    def predict_features(self, F, shape):
        rank, ratio = self.clusters(F)
        return (rank < self.n_shadow(ratio, self.guard, self.rule)).reshape(shape)


class _Supervised(_Detector):
    """Shared: standardize features (scaler fit on training pixels only), fit, predict with a cutoff."""

    def __init__(self, context=True):
        self.context, self.threshold, self.scaler = context, 0.5, StandardScaler()

    def fit(self, X, y):
        self.model.fit(self.scaler.fit_transform(X), y)
        return self

    def proba(self, X):
        """Probability that each pixel is shadow."""
        return self.model.predict_proba(self.scaler.transform(X))[:, 1]

    def predict_features(self, F, shape):
        return (self.proba(F) >= self.threshold).reshape(shape)


class LogisticShadow(_Supervised):
    """Logistic regression with class-balanced weights (shadow is only ~9% of pixels).

    The cutoff is tuned on validation afterwards, which also corrects for the class weighting."""

    def __init__(self, context=True, C=1.0):
        super().__init__(context)
        self.model = LogisticRegression(C=C, class_weight="balanced", max_iter=2000)


class MLPShadow(_Supervised):
    """Neural network: ReLU hidden layer(s), Adam, early stopping on a 10% internal split.

    sklearn's MLP has no class weights and stops early on accuracy, so the class imbalance is
    handled by tuning the cutoff on validation images."""

    def __init__(self, context=True, hidden=(64,), seed=SEED):
        super().__init__(context)
        self.model = MLPClassifier(hidden_layer_sizes=hidden, activation="relu", solver="adam",
                                   learning_rate_init=1e-3, batch_size=256, max_iter=60,
                                   early_stopping=True, n_iter_no_change=6, random_state=seed)
