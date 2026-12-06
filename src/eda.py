"""Exploratory data analysis: sample grid, shadow share per city, shadow vs. lit color histograms.

Run: python src/eda.py   (saves figures/fig01-fig03, fig19 and results/eda_summary.json)
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import CITIES, FIGS, RESULTS, SEED, SPLITS, list_files, load_mask, load_pair, load_split
from features import V_COL, image_features

CITY_COLORS = {"chicago": "#4c78a8", "miami": "#54a24b", "phoenix": "#b279a2"}   # distinct from the model colors
HIST_IMAGES = 60          # training images per city sampled for the color histograms
HIST_PIXELS = 2000        # x HIST_IMAGES = pixels pooled per city for the color histograms


def shadow_stats():
    """Share of shadow pixels in every image, for every city and split."""
    return {c: {s: [load_mask(c, s, n).mean() for n in list_files(c, s)] for s in SPLITS} for c in CITIES}


def sample_pairs(city, n=2, min_shadow=0.03, seed=SEED + 1):
    """n random training (image, mask) pairs with visible shadow (shadow-free tiles are shown in fig02 instead)."""
    order = np.random.default_rng([seed, CITIES.index(city)]).permutation(list_files(city, "train"))
    X, M = [], []
    for name in order:
        x, m = load_pair(city, "train", name)
        if m.mean() >= min_shadow:
            X.append(x); M.append(m)
        if len(X) == n:
            break
    return X, M


def fig_samples():
    """fig01: two training images per city next to their shadow masks, large enough to read in a report column."""
    fig, ax = plt.subplots(3, 4, figsize=(9, 7.2))
    for i, c in enumerate(CITIES):
        X, M = sample_pairs(c)
        for j in range(2):
            ax[i, 2 * j].imshow(X[j])
            ax[i, 2 * j + 1].imshow(M[j], cmap="gray")
            ax[i, 2 * j].set_title(f"{c.title()} image", fontsize=12)
            ax[i, 2 * j + 1].set_title(f"mask ({M[j].mean():.0%} shadow)", fontsize=12)
    for a in ax.ravel():
        a.axis("off")
    fig.suptitle("Sample training images and their shadow masks (white = shadow)", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig01_samples.png"), dpi=150)
    plt.close(fig)


def fig_shadow_share(stats):
    """fig02: mean shadow share per city and split, and the per-image distribution."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    means = [100 * np.mean(stats[c]["train"]) for c in CITIES]
    ax[0].bar([c.title() for c in CITIES], means, color=[CITY_COLORS[c] for c in CITIES])
    for i, m in enumerate(means):
        ax[0].text(i, m + .3, f"{m:.1f}%", ha="center", fontweight="bold")
    ax[0].set_ylim(0, max(means) * 1.2)
    ax[0].set_ylabel("% of pixels that are shadow")
    ax[0].set_title("Shadow share per city (train)")
    for c in CITIES:
        ax[1].hist(100 * np.array(stats[c]["train"]), bins=30, alpha=.55, color=CITY_COLORS[c], label=c.title())
    ax[1].set_xlabel("% shadow in an image")
    ax[1].set_ylabel("number of images")
    ax[1].set_title("How much shadow each image has")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig02_shadow_share.png"), dpi=150)
    plt.close(fig)


def pixel_sample(city):
    """Random pixels from training images: the 6 color features (same code as the models) and labels."""
    rng = np.random.default_rng(SEED)
    _, X, M = load_split(city, "train", limit=HIST_IMAGES, seed=SEED)
    F = np.concatenate([image_features(img, context=False) for img in X])
    M = M.reshape(-1)
    idx = rng.choice(len(M), size=HIST_IMAGES * HIST_PIXELS, replace=False)
    return F[idx], M[idx]


def fig_color_hist():
    """fig03: histograms of brightness, saturation and blue ratio for shadow vs lit pixels."""
    fig, ax = plt.subplots(3, 3, figsize=(13, 9))
    summary = {}
    for i, c in enumerate(CITIES):
        F, y = pixel_sample(c)
        v, s, br = F[:, V_COL], F[:, V_COL + 1], F[:, V_COL + 2]         # brightness, saturation, blue ratio
        for j, (feat, name) in enumerate([(v, "brightness V (0-1)"), (s, "saturation S (0-1)"), (br, "blue ratio B/(R+G+B)")]):
            bins = np.linspace(np.percentile(feat, .5), np.percentile(feat, 99.5), 60)
            ax[i, j].hist(feat[~y], bins=bins, density=True, histtype="stepfilled", alpha=.35, color="#e0a800", ec="#b88600", lw=1.5, label="lit")
            ax[i, j].hist(feat[y], bins=bins, density=True, histtype="step", color="#2b2d42", lw=2, label="shadow")
            ax[i, j].set_title(c.title(), fontsize=10)
            ax[i, j].set_xlabel(name, fontsize=9)
            if j == 0:
                ax[i, j].set_ylabel("density")
                ax[i, j].legend()
        summary[c] = {"V_shadow": float(v[y].mean()), "V_lit": float(v[~y].mean()),
                      "blue_shadow": float(br[y].mean()), "blue_lit": float(br[~y].mean())}
    fig.suptitle("Color of shadow vs. lit pixels (training data)", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig03_color_histograms.png"), dpi=150)
    plt.close(fig)
    return summary


def fig_session_example(city="chicago", session="chicago_session02",
                        labels=("lakefront", "pond", "factory roofs", "houses", "highway")):
    """fig19: all test photos of one sampling session, to show they are random spots in the city, not neighbors.
    labels describe what each photo shows (checked by eye for chicago_session02)."""
    names = [n for n in list_files(city, "test") if n.startswith(session + "_")]
    fig, ax = plt.subplots(1, len(names), figsize=(2.3 * len(names), 2.5))
    for i, (a, n) in enumerate(zip(ax, names)):
        a.imshow(load_pair(city, "test", n)[0])
        a.set_title(f"{i + 1}: {labels[i]}" if i < len(labels) else f"photo {n.rsplit('_', 1)[1][:-4]}", fontsize=13)
        a.axis("off")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig19_session_example.png"), dpi=130)
    plt.close(fig)


def main():
    os.makedirs(FIGS, exist_ok=True)
    os.makedirs(RESULTS, exist_ok=True)
    stats = shadow_stats()
    fig_samples()
    fig_session_example()
    fig_shadow_share(stats)
    colors = fig_color_hist()
    summary = {c: {s: {"images": len(stats[c][s]),
                       "shadow_pct": round(100 * float(np.mean(stats[c][s])), 2),
                       "no_shadow_images": int(sum(f == 0 for f in stats[c][s]))} for s in SPLITS} for c in CITIES}
    summary["color_means"] = colors
    with open(os.path.join(RESULTS, "eda_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
