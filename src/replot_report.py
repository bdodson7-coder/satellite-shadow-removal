"""Re-draw fig04, fig05, fig06 and fig13 at report size (6.5 in wide page column) from the saved results.

No models are re-run: this reads results/tuning.json, results/test_metrics.csv and results/cross_city_f1.csv.
Figures are drawn at their printed size so the fonts (9-11 pt) stay readable when placed 6.5 in wide.
Run: python src/replot_report.py      Outputs: figures/fig04_tuning.png, fig05_f1_by_city.png, fig13_cross_city.png
"""
import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import CITIES, FIGS, RESULTS
from evaluate import COLORS, K_GRID, MODELS, POSTS, RULES

plt.rcParams.update({"font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
                     "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 8.5})
W = 6.5   # inches: text width of the report page


def fig04(tuning):
    fig, ax = plt.subplots(2, 2, figsize=(W, 6.2), sharey=True)
    ax = ax.ravel()
    b = pd.DataFrame(tuning["Brightness threshold"]["grid"]); o = pd.DataFrame(tuning["Otsu (per image)"]["grid"])
    for p, ls in zip(POSTS, ["--", "-"]):
        ax[0].plot(b.t, b[p], ls, color=COLORS["Brightness threshold"], lw=2, label=p)
        ax[1].plot(o.guard, o[p], ls, color=COLORS["Otsu (per image)"], lw=2, label=p)
    ax[0].set_xlabel("cutoff t (V < t is shadow)"); ax[0].set_title("Brightness threshold")
    ax[1].set_xlabel("guard"); ax[1].set_title("Otsu (per image)")
    sel = tuning["selected_on_val"]["K-means"]
    tag, post = sel["features"], "clean" if sel["cleanup"] else "raw"
    g = pd.DataFrame(tuning[f"K-means|{tag}"]["grid"])
    for a, rule in zip(ax[2:], RULES):
        for k, alpha in zip(K_GRID, np.linspace(.3, 1, len(K_GRID))):
            s = g[(g.k == k) & (g.rule == rule)]
            a.plot(s.guard, s[post], color=COLORS["K-means"], alpha=alpha, lw=1.6, label=f"k={k}")
        a.set_xlabel("guard"); a.set_title(f"K-means, rule '{rule}'")
    for i, a in enumerate(ax):
        a.set_ylim(0, .8); a.grid(alpha=.3)
        a.legend(ncol=2, loc="upper left" if i < 2 else "lower right", handlelength=1.4)
    ax[0].set_ylabel("validation F1"); ax[2].set_ylabel("validation F1")
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig04_tuning.png"), dpi=200); plt.close(fig)


def fig05(df, tuning):
    sel = tuning["selected_on_val"]
    cats = CITIES + ["all", "macro"]
    fig, ax = plt.subplots(figsize=(W, 4.3)); w = .16
    for i, name in enumerate(MODELS):
        s = sel[name]
        sub = df[(df.model == name) & (df.features == s["features"]) & (df.cleanup == s["cleanup"])].set_index("city")
        vals = np.array([sub.loc[c, "f1"] for c in cats])
        err = np.array([vals - sub.loc[cats, "f1_ci_low"].values, sub.loc[cats, "f1_ci_high"].values - vals])
        xs = np.arange(len(cats)) + (i - 2) * w
        ax.bar(xs, vals, w, yerr=err, capsize=1.5, error_kw={"lw": .8}, color=COLORS[name], label=name)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([c.title() for c in CITIES] + ["All test\npixels", "Mean of\n3 cities"])
    ax.set_ylabel("test F1 (95% CI)"); ax.set_ylim(0, 1); ax.grid(axis="y", alpha=.3)
    ax.legend(ncol=3, loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig05_f1_by_city.png"), dpi=200); plt.close(fig)


def fig13(cc):
    names = ["K-means", "Logistic regression", "Neural network"]
    short = ["Chi", "Mia", "Phx"]
    fig, ax = plt.subplots(1, 3, figsize=(W, 2.9), sharey=True, constrained_layout=True)
    for a, name in zip(ax, names):
        mat = cc[cc.iloc[:, 0] == name].iloc[:, 2:].values.astype(float)
        im = a.imshow(mat, cmap="viridis", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                a.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=10.5,
                       color="black" if mat[i, j] > .6 else "white", fontweight="bold" if i == j else None)
        a.set_xticks(range(3)); a.set_xticklabels(short); a.set_xlabel("test city")
        a.set_yticks(range(3)); a.set_yticklabels(short); a.set_title(name.replace("Logistic regression", "Logistic reg."))
    ax[0].set_ylabel("train city")
    fig.colorbar(im, ax=ax, shrink=.85, label="test F1")
    fig.savefig(os.path.join(FIGS, "fig13_cross_city.png"), dpi=200); plt.close(fig)


def fig06(df):
    """Ablation: one group of bars per model; light = color (6), dark = color + context (12); hatched = no cleanup."""
    test = df[df.city == "all"]
    names = ["K-means", "Logistic regression", "Neural network"]
    combos = [("color", False), ("color", True), ("color+context", False), ("color+context", True)]
    labels = ["Color, no cleanup", "Color + cleanup", "Color+context, no cleanup", "Color+context + cleanup"]
    fig, ax = plt.subplots(figsize=(W, 4.0)); w = .2
    for i, name in enumerate(names):
        for j, (f, post) in enumerate(combos):
            v = test[(test.model == name) & (test.features == f) & (test.cleanup == post)].f1.item()
            x = i + (j - 1.5) * w
            ax.bar(x, v, w, color=COLORS[name], alpha=.45 if f == "color" else 1,
                   hatch="///" if not post else None, edgecolor="white", lw=.5)
            ax.text(x, v + .01, f"{v:.2f}", ha="center", fontsize=8.5)
    ax.set_xticks(range(3)); ax.set_xticklabels(names)
    ax.set_ylabel("test F1 (all test pixels)"); ax.set_ylim(.5, .8); ax.grid(axis="y", alpha=.3)
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor="gray", alpha=.45 if f == "color" else 1,
                             hatch="///" if not post else None, edgecolor="white") for f, post in combos]
    ax.legend(handles, labels, ncol=2, loc="upper left", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig06_ablation.png"), dpi=200); plt.close(fig)


def _frozen():
    import joblib
    return joblib.load(os.path.join(RESULTS, "detectors.joblib"))


def fig07(df):
    """Precision-recall curves (same pixel sample as evaluate.py) plus each model's chosen operating point."""
    from sklearn.metrics import precision_recall_curve
    from data import SEED, load_pair
    from evaluate import MAIN, SUPERVISED, image_names
    from features import image_features
    fz = _frozen(); configs, selected, sel_key = fz["configs"], fz["selected"], fz["sel_key"]
    test, names = df[df.city == "all"], image_names("test")
    fig, ax = plt.subplots(figsize=(W, 4.8))
    for name in SUPERVISED:
        d, _ = configs[sel_key[name]]; rng = np.random.default_rng(SEED)
        X, y = [], []
        for c in CITIES:
            for n in names[c][::3]:
                img, m = load_pair(c, "test", n); idx = rng.choice(m.size, 2000, replace=False)
                X.append(image_features(img, d.context)[idx]); y.append(m.reshape(-1)[idx])
        X, y = np.concatenate(X), np.concatenate(y)
        pr, rc, _ = precision_recall_curve(y, d.proba(X))
        ax.plot(rc, pr, color=COLORS[name], lw=2, label=f"{name} curve (all cutoffs)")
    for name in MODELS:
        s = selected[name]
        r = test[(test.model == name) & (test.features == s["features"]) & (test.cleanup == s["cleanup"])]
        ax.plot(r.recall, r.precision, "*" if name in MAIN else "s", ms=14 if name in MAIN else 9,
                color=COLORS[name], mec="k", label=f"{name}: chosen setting")
    ax.axhline(y.mean(), ls=":", color="gray", label=f"random guessing ({y.mean():.0%} shadow)")
    ax.set_xlabel("recall (share of true shadow found)"); ax.set_ylabel("precision (share of\npredictions that are shadow)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=.3)
    ax.legend(fontsize=8, loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "fig07_precision_recall.png"), dpi=200); plt.close(fig)


def fig12():
    """Four worst test photos (>= 2% shadow) for the MLP and K-means, as error overlays, 2 rows x 4."""
    from data import load_pair
    from evaluate import image_names, overlay, post_fn
    from metrics import per_image_f1
    fz = _frozen(); configs, sel_key = fz["configs"], fz["sel_key"]
    z = np.load(os.path.join(RESULTS, "test_counts.npz"), allow_pickle=True)
    names = image_names("test"); flat = [(c, n) for c in CITIES for n in names[c]]
    fig, ax = plt.subplots(2, 4, figsize=(W, 3.9), constrained_layout=True)
    for r, name in enumerate(["Neural network", "K-means"]):
        allp = z["|".join(sel_key[name])]; f1s = per_image_f1(allp); share = (allp[:, 0] + allp[:, 2]) / allp.sum(1)
        worst = [i for i in np.argsort(np.nan_to_num(f1s, nan=9)) if share[i] >= .02][:4]
        d, post = configs[sel_key[name]]
        for j, i in enumerate(worst):
            c, n = flat[i]; img, m = load_pair(c, "test", n); p = post_fn(post)(d.predict_image(img))
            ax[r, j].imshow(overlay(img, p, m))
            ax[r, j].set_title(f"{c.title()}, {share[i]:.0%} shadow\nF1 {f1s[i]:.2f}", fontsize=9)
        ax[r, 0].text(-.08, .5, "MLP" if r == 0 else "K-means", transform=ax[r, 0].transAxes, rotation=90,
                      ha="right", va="center", fontsize=11, fontweight="bold")
    for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
    fig.savefig(os.path.join(FIGS, "fig12_failure_cases.png"), dpi=200); plt.close(fig)


def fig11():
    """Example test overlays: one photo per city (rows) x photo + 4 detectors (columns), tight spacing."""
    from data import load_pair
    from evaluate import MAIN, overlay, post_fn
    from metrics import counts, f1
    from removal import pick_examples
    fz = _frozen(); configs, sel_key = fz["configs"], fz["sel_key"]
    show = ["Brightness threshold"] + MAIN
    short = {"Brightness threshold": "Brightness", "K-means": "K-means", "Logistic regression": "Logistic reg.",
             "Neural network": "MLP"}
    ex = pick_examples()
    fig, ax = plt.subplots(len(ex), len(show) + 1, figsize=(W, 1.42 * len(ex) + .2),
                           gridspec_kw={"wspace": .04, "hspace": .28})
    for i, (city, n) in enumerate(ex):
        img, m = load_pair(city, "test", n)
        ax[i, 0].imshow(img); ax[i, 0].set_title(f"{city.title()} photo", fontsize=8.5, fontweight="bold")
        for j, name in enumerate(show):
            d, post = configs[sel_key[name]]; p = post_fn(post)(d.predict_image(img))
            ax[i, j + 1].imshow(overlay(img, p, m))
            ax[i, j + 1].set_title(f"{short[name]}: F1 {f1(counts(p, m)):.2f}", fontsize=8.5)
    for a in ax.ravel(): a.axis("off")
    fig.subplots_adjust(left=.005, right=.995, top=.94, bottom=.005)
    fig.savefig(os.path.join(FIGS, "fig11_examples.png"), dpi=220); plt.close(fig)


def fig18():
    """UNC Charlotte check, cut to 4 scenes x (photo + K-means / LR / MLP); yellow = called shadow."""
    import outside_photos as op
    from evaluate import MAIN, post_fn
    fz = _frozen(); configs, sel_key = fz["configs"], fz["sel_key"]
    scenes = [s for s in op.SCENES if s[0] in ("dorms", "pond", "blueturf", "woods")]
    short = {"K-means": "K-means", "Logistic regression": "Logistic reg.", "Neural network": "MLP"}
    fig, ax = plt.subplots(len(scenes), 4, figsize=(W, 1.62 * len(scenes) + .35),
                           gridspec_kw={"wspace": .04, "hspace": .32})
    for r, (tag, label, hard, _) in enumerate(scenes):
        img = op.load(tag)
        ax[r, 0].imshow(img); ax[r, 0].set_title(label, fontsize=8.5, fontweight="bold")
        for c, m in enumerate(MAIN):
            d, post = configs[sel_key[m]]; mask = post_fn(post)(d.predict_image(img)).astype(bool)
            ax[r, c + 1].imshow(op.tint(img, mask))
            ax[r, c + 1].set_title(f"{short[m]}: {100 * mask.mean():.0f}% marked", fontsize=8.5)
    for a in ax.ravel(): a.axis("off")
    fig.subplots_adjust(left=.005, right=.995, top=.955, bottom=.005)
    fig.savefig(os.path.join(FIGS, "fig18_outside_photos.png"), dpi=220); plt.close(fig)


def fig14():
    """Real-photo removal: one test photo per city x (original, predicted mask, removed with it, removed with true mask)."""
    from data import load_pair
    from removal import pick_examples, remove_shadows
    fz = _frozen(); configs, sel_key, best = fz["configs"], fz["sel_key"], fz["best"]
    d, post = configs[sel_key[best]]
    from evaluate import post_fn
    ex = pick_examples()
    cols = ["Original", f"Predicted shadow\n({best})", "Removed\n(predicted mask)", "Removed\n(true mask)"]
    fig, ax = plt.subplots(len(ex), 4, figsize=(W, 1.62 * len(ex) + .3),
                           gridspec_kw={"wspace": .04, "hspace": .22})
    for i, (c, n) in enumerate(ex):
        img, true = load_pair(c, "test", n)
        pred = post_fn(post)(d.predict_image(img))
        ims = [img, pred, remove_shadows(img, pred)[0], remove_shadows(img, true)[0]]
        for j, im in enumerate(ims):
            ax[i, j].imshow(im, cmap="gray" if im.ndim == 2 else None); ax[i, j].axis("off")
            if i == 0: ax[i, j].set_title(cols[j], fontsize=8.5, fontweight="bold")
        ax[i, 0].text(-.04, .5, c.title(), transform=ax[i, 0].transAxes, rotation=90, ha="right", va="center", fontsize=9)
    fig.subplots_adjust(left=.03, right=.995, top=.92, bottom=.005)
    fig.savefig(os.path.join(FIGS, "fig14_removal.png"), dpi=220); plt.close(fig)


def fig15():
    """Synthetic removal test, cut to 4 columns. Panels are cropped from the full 6-column figure that
    removal.py saves (kept in figures/_original_wide/), so the slow synthetic test is not re-run."""
    from PIL import Image
    a = np.asarray(Image.open(os.path.join(FIGS, "_original_wide", "fig15_synthetic_removal.png")).convert("RGB"))
    xs = [(20, 371), (391, 741), (761, 1112), (1503, 1853)]     # original, shadowed, mean+std, border gain (true)
    ys = [(119, 470), (485, 835), (851, 1201)]                  # Chicago, Miami, Phoenix
    cols = ["Original\n(ground truth)", "With synthetic\nshadow", "Mean + std\nmatching", "Border gain\n(final method)"]
    fig, ax = plt.subplots(3, 4, figsize=(W, 5.55), gridspec_kw={"wspace": .04, "hspace": .04})
    for i, (y0, y1) in enumerate(ys):
        for j, (x0, x1) in enumerate(xs):
            ax[i, j].imshow(a[y0 + 14:y1 - 16, x0 + 2:x1 - 2]); ax[i, j].axis("off")
            if i == 0: ax[i, j].set_title(cols[j], fontsize=8.5, fontweight="bold")
        ax[i, 0].text(-.04, .5, ["Chicago", "Miami", "Phoenix"][i], transform=ax[i, 0].transAxes,
                      rotation=90, ha="right", va="center", fontsize=9)
    fig.subplots_adjust(left=.03, right=.995, top=.92, bottom=.005)
    fig.savefig(os.path.join(FIGS, "fig15_synthetic_removal_report.png"), dpi=220); plt.close(fig)


# Report figure number -> (pipeline file, short name). Pipeline names stay as they are (the website and
# other scripts use them); figures/report/ holds copies numbered the way the report numbers them.
REPORT_FIGS = {1: ("fig01_samples", "samples"), 2: ("fig02_shadow_share", "shadow_share"),
               3: ("fig03_color_histograms", "color_histograms"), 4: ("fig04_tuning", "tuning"),
               5: ("fig05_f1_by_city", "f1_by_city"), 6: ("fig06_ablation", "ablation"),
               7: ("fig07_precision_recall", "precision_recall"), 8: ("fig11_examples", "example_overlays"),
               9: ("fig12_failure_cases", "failure_cases"), 10: ("fig13_cross_city", "cross_city"),
               11: ("fig18_outside_photos", "uncc_outside"), 12: ("fig14_removal", "removal_examples"),
               13: ("fig15_synthetic_removal_report", "synthetic_removal")}


def export_report_copies():
    import shutil
    out = os.path.join(FIGS, "report"); os.makedirs(out, exist_ok=True)
    for n, (src, name) in REPORT_FIGS.items():
        shutil.copy(os.path.join(FIGS, src + ".png"), os.path.join(out, f"Figure_{n:02d}_{name}.png"))


def main():
    tuning = json.load(open(os.path.join(RESULTS, "tuning.json")))
    df = pd.read_csv(os.path.join(RESULTS, "test_metrics.csv"))
    cc = pd.read_csv(os.path.join(RESULTS, "cross_city_f1.csv"))
    fig04(tuning); fig05(df, tuning); fig06(df); fig13(cc); fig07(df); fig12(); fig11(); fig18(); fig14(); fig15()
    export_report_copies()
    print("saved figures and report-numbered copies to", os.path.join(FIGS, "report"))


if __name__ == "__main__":
    main()
