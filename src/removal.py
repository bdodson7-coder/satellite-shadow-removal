"""Shadow removal by a boundary-estimated brightness gain, and a quantitative test with synthetic shadows.

A shadow mostly removes direct sunlight, so it dims everything under it by a similar factor in each color
channel and leaves it bluer (shade is lit only by the sky). Each shadow is therefore relit by MULTIPLYING
it by a gain measured right across its border, where the same surface usually continues from shade into sun:
  1. Measure. Along the border, a Gaussian-weighted mean of a band just inside the shadow (1-6 px) is
     compared with a band just outside it (2-12 px). That gives a brightness gain (sunlit / shaded
     brightness), a per-channel color correction (limited to +-COLOR_MAX; it removes the blue of shade)
     and the local sunlit brightness.
  2. Spread. The border measurements are spread smoothly into the shadow (normalized Gaussian, SPREAD px),
     so each part of a large shadow uses the values measured next to it. Regions with too little border
     to measure borrow the photo's median.
  3. Decide how much of a shadow each pixel is (a soft "matte" alpha in 0..1). It reads a 5x5 MEDIAN of the
     brightness, which removes fine texture but keeps edges, so every pixel of a textured shadow gets the
     same gain and its texture is scaled up intact. Inside the mask, a pixel as dark as the expected shade
     (sunlit level / gain) gets alpha 1; one LIT_LO-LIT_HI times brighter than that fades to 0, so lit
     leaves or wall tops inside the mask are left alone. Within EDGE_IN/EDGE_OUT px of the border, alpha
     follows the brightness between the local shade and sunlit levels (soft edges, masks a pixel off), so
     pixels just outside the mask that are still dark are fixed too.
  4. Multiply: out = x * gain ** alpha (gain and color together), then a joint cap: no pixel ends up
     brighter than its region's sunlit band (CAP_Q percentile x CAP_K); all channels scale together,
     so the cap does not shift colors (a channel is never darkened, though). The blur of the matte is not
     allowed to spread gain onto lit pixels outside the mask, so no bright halo forms at the outline.
  5. Clean the rim. Within RIM_WIDTH px of the outline, where a mask a pixel off can leave a thin
     yellow or cyan line, the color (each channel minus the pixel's brightness) is replaced by its
     RIM_MEDIAN x RIM_MEDIAN median; brightness, and so texture, is untouched.

The matte makes the method cautious: where it is unsure, it leaves some shade rather than inventing
color. (An earlier per-pixel matte flattened texture; blind reviewers preferred the median version, and in a
second blind round they scored the rim cleanup higher on kept detail with the same shadow score.)
method="hard" skips the matte (every mask pixel gets the full gain) and method="meanstd" matches
each region's color mean and spread to a sunlit ring (the color-transfer idea of Reinhard et al.); both
are kept for comparison.

Real ShadowTransfer images have no shadow-free version, so removal on real shadows can only be judged by
eye. synthetic_eval() therefore darkens real shadow shapes onto sunlit ground with a random strength,
blue tint, skylight term and edge softness, removes them, and measures the error against the untouched
original. The method and its constants were developed on VALIDATION photos (synthetic_eval(split="val")
and by eye on validation photos with their real masks); results/removal_synthetic.csv reports TEST photos.

Run: python src/removal.py   (uses the detector saved by evaluate.py; writes figures/fig14_removal.png,
     fig15_synthetic_removal.png, results/removal_synthetic.csv and removal_synthetic_paired.json)
"""
import functools, json, os, sys
import joblib
import numpy as np
import pandas as pd
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import CITIES, FIGS, RESULTS, SEED, list_files, load_mask, load_pair
from metrics import _resample, counts, metrics

BAND = (1, 6)       # measurement: shadow band 1-6 px inside the border ...
OUTER = (2, 12)     # ... and sunlit band 2-12 px outside it (skips the soft penumbra)
SIGMA = 4.0         # width (px) of the local averaging along the border
SPREAD = 20.0       # how far (px) a border measurement reaches into the shadow
W0 = 0.02           # weight of the region/photo median far from any border
COLOR_MAX = 0.35    # largest per-channel color correction (+-35%; Miami shade needs about -22% blue)
GAIN_MAX = 4.0      # largest allowed brightening
CAP_Q, CAP_K = 90, 1.15   # no relit pixel brighter than 1.15 x the 90th percentile of its sunlit band
EDGE_IN, EDGE_OUT = 3, 2  # border zone (px inside / outside the mask) that uses the sunlit level right there
MATTE_SIGMA = 0.7   # light smoothing of the matte (px)
MATTE_MEDIAN = 5    # the matte reads a 5x5 median of brightness: drops fine texture, keeps edges
LIT_LO, LIT_HI = 1.4, 2.0   # inside the mask: brightness / expected shade level above 1.4 fades to no gain at 2.0
RIM_WIDTH, RIM_MEDIAN = 3, 5   # step 5: median-filter only the color within 3 px of the outline
MIN_BORDER = 10     # a region needs this many usable border pixels for its own gain
SKIP, RING = 2, 12  # mean/std comparison method: penumbra band and sunlit ring width
MIN_REGION, MIN_LIT, MIN_STD = 30, 20, 1.0
EXAMPLE_RANGE = (0.08, 0.35)          # example images are picked with 8-35% shadow
SYN_BASE_MAX = 0.15                   # synthetic test: base photos have at most 15% real shadow
SYN_MASK_RANGE = (0.05, 0.25)         # ... and borrow a mask shape with 5-25% shadow
SYN_PER_CITY = 30                     # synthetic test photos per city
SYN_DIM = (0.45, 0.65)                # fraction of brightness kept in synthetic shade (EDA: 0.56-0.65)
SYN_TINT_R, SYN_TINT_B = (0.85, 1.0), (0.94, 1.3)  # red / blue kept relative to green (measured range)
SYN_SKY = (0.0, 10.0)                 # added skylight (0-255 scale), not a pure multiplication
SYN_EDGE = (0.7, 2.0)                 # penumbra softness (Gaussian sigma, px)
N_BOOT = 10000


def _local_mean(x, m, sigma):
    """Gaussian-weighted mean of x (HxW or HxWxC) over the pixels where m is True, and the weight."""
    w = ndimage.gaussian_filter(m.astype(np.float32), sigma)
    if x.ndim == 2:
        return ndimage.gaussian_filter(x * m, sigma) / np.maximum(w, 1e-6), w
    num = np.dstack([ndimage.gaussian_filter(x[..., c] * m, sigma) for c in range(x.shape[-1])])
    return num / np.maximum(w, 1e-6)[..., None], w


def _border_fields(x, mask):
    """Steps 1-2: measure gain, color and sunlit level along the border and spread them inward.
    Returns None if the photo has no measurable border."""
    din = ndimage.distance_transform_edt(mask)
    dout, (iy, ix) = ndimage.distance_transform_edt(~mask, return_indices=True)
    inner = mask & (din > BAND[0]) & (din <= BAND[1])
    outer = ~mask & (dout > OUTER[0]) & (dout <= OUTER[1])
    shade, ws = _local_mean(x, inner, SIGMA)
    sun, wl = _local_mean(x, outer, SIGMA)
    usable = inner & (ws > .05) & (wl > .05)
    if usable.sum() < MIN_BORDER:
        return None
    Ls, Lh = sun.mean(-1), shade.mean(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        lg = np.where(usable, np.log(np.clip(Ls / Lh, 1.0, GAIN_MAX)), 0)
        lc = np.where(usable[..., None], np.clip(np.nan_to_num(np.log(sun / shade / (Ls / Lh)[..., None])),
                                                 np.log(1 - COLOR_MAX), np.log(1 + COLOR_MAX)), 0)
        ls = np.where(usable, np.log(np.maximum(Ls, 1.0)), 0)
    labels, n = ndimage.label(mask)
    near = labels[iy, ix]
    lab = np.where(mask, labels, near)                     # outside pixels belong to the nearest region
    med, own = np.zeros(n + 1, np.float32), np.zeros(n + 1, bool)
    for r, sl in enumerate(ndimage.find_objects(labels), start=1):
        sel = (labels[sl] == r) & usable[sl]
        if sel.sum() >= MIN_BORDER:
            own[r], med[r] = True, np.median(lg[sl][sel])
    med[1:][~own[1:]] = np.median(med[1:][own[1:]]) if own[1:].any() else np.median(lg[usable])
    cap = np.full(n + 1, np.inf, np.float32)               # sunlit brightness cap per region
    ob = outer & (near > 0)
    labs, vals = near[ob], x.max(-1)[ob]
    order = np.argsort(labs, kind="stable"); labs, vals = labs[order], vals[order]
    bounds = np.searchsorted(labs, np.arange(n + 2))
    for r in range(1, n + 1):
        if bounds[r + 1] > bounds[r]:
            cap[r] = np.percentile(vals[bounds[r]:bounds[r + 1]], CAP_Q) * CAP_K
    U = ndimage.gaussian_filter(usable.astype(np.float32), SPREAD)
    spread = lambda v, fallback: (ndimage.gaussian_filter(v, SPREAD) + W0 * fallback) / (U + W0)
    lc_med = np.median(lc[usable], axis=0)
    return dict(din=din, dout=dout, lab=lab, cap=cap, wl=wl, Ls=Ls, borrowed=int(n - own[1:].sum()),
                LG=spread(lg, med[lab]),                                        # log brightness gain
                LC=np.dstack([spread(lc[..., c], lc_med[c]) for c in range(3)]),  # log color correction
                LSUN=np.exp(spread(ls, np.median(ls[usable]))))                 # sunlit brightness nearby


def remove_shadows(img, mask, method="gain", return_alpha=False):
    """img: HxWx3 uint8, mask: HxW (bool or 0/1).
    method: "gain" (default: border gain with a soft matte), "hard" (border gain on every mask pixel,
    no matte) or "meanstd" (older color-matching comparison).
    Returns (relit uint8 image, number of regions that borrowed the photo's median gain or were skipped),
    plus the matte (HxW, 0..1) if return_alpha."""
    mask = np.asarray(mask).astype(bool)
    if method == "meanstd":
        return _remove_meanstd(img, mask)
    x = img.astype(np.float32) + 1.0                       # +1 avoids dividing by zero
    f = _border_fields(x, mask)
    if f is None:                                          # nothing measurable: leave the photo as is
        res = (img.copy(), int(ndimage.label(mask)[1]))
        return res + (np.zeros(mask.shape, np.float32),) if return_alpha else res
    LG = np.maximum(f["LG"], 1e-3)
    if method == "hard":
        alpha = mask.astype(np.float32)
    else:
        L = ndimage.median_filter(x.mean(-1), size=MATTE_MEDIAN)               # step 3: matte
        ratio = L / (f["LSUN"] / np.exp(LG))                                  # 1 = as dark as expected shade
        a_in = np.clip((LIT_HI - ratio) / (LIT_HI - LIT_LO), 0, 1)
        sun_here = np.where(f["wl"] > .02, f["Ls"], f["LSUN"])
        a_raw = np.clip(np.log(np.maximum(sun_here, 1.0) / L) / LG, 0, 1)
        a_in, a_edge = ndimage.gaussian_filter(a_in, MATTE_SIGMA), ndimage.gaussian_filter(a_raw, MATTE_SIGMA)
        a_edge = np.where(mask, a_edge, np.minimum(a_edge, a_raw))   # the blur must not leak gain onto lit pixels
        edge = (mask & (f["din"] <= EDGE_IN)) | (~mask & (f["dout"] <= EDGE_OUT))
        alpha = np.where(edge, a_edge, np.where(mask, a_in, 0.0))
    gain = np.exp(alpha[..., None] * (f["LG"][..., None] + f["LC"]))          # step 4
    scale = np.minimum(1.0, f["cap"][f["lab"]] / np.maximum((x * gain).max(-1), 1e-6))
    gain = np.maximum(gain * scale[..., None], 1.0)        # joint cap keeps hue; no channel is darkened
    out = x * gain - 1.0
    if method != "hard":                                   # step 5: clean colored rims at the outline
        edge = (mask & (f["din"] <= RIM_WIDTH)) | (~mask & (f["dout"] <= RIM_WIDTH))
        Y = out.mean(-1, keepdims=True)
        C = out - Y                                        # color without brightness
        Cm = np.dstack([ndimage.median_filter(C[..., k], size=RIM_MEDIAN) for k in range(3)])
        out = np.where(edge[..., None], Y + Cm, out)
    res = (np.clip(np.rint(out), 0, 255).astype(np.uint8), f["borrowed"])
    return res + (alpha,) if return_alpha else res


def _remove_meanstd(img, mask):
    """Comparison method: per region, match each channel's mean and std to a sunlit ring."""
    x = img.astype(np.float32)
    mask = ndimage.binary_dilation(mask, iterations=1)
    out, skipped = x.copy(), 0
    labels, n = ndimage.label(mask)
    pad = SKIP + RING + 1
    for r, sl in enumerate(ndimage.find_objects(labels), start=1):
        box = tuple(slice(max(s.start - pad, 0), s.stop + pad) for s in sl)
        reg = labels[box] == r
        near = ndimage.binary_dilation(reg, iterations=SKIP)
        lit = ndimage.binary_dilation(near, iterations=RING) & ~near & ~mask[box]
        if reg.sum() < MIN_REGION or lit.sum() < MIN_LIT:
            skipped += 1
            continue
        s, l = x[box][reg], x[box][lit]
        out[box][reg] = (s - s.mean(0)) / np.maximum(s.std(0), MIN_STD) * l.std(0) + l.mean(0)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8), skipped


@functools.lru_cache(maxsize=None)
def pick_examples(per_city=1, seed=SEED):
    """One random test image per city with a clear amount of shadow (cached)."""
    rng, ex = np.random.default_rng(seed), []
    lo, hi = EXAMPLE_RANGE
    for c in CITIES:
        names = [n for n in list_files(c, "test") if lo < load_mask(c, "test", n).mean() < hi]
        ex += [(c, str(n)) for n in rng.choice(names, per_city, replace=False)]
    return tuple(ex)


def figure(detector, post, name, path=os.path.join(FIGS, "fig14_removal.png")):
    """Before/after figure. post: apply the cleanup function to the detector's masks (or None)."""
    ex = pick_examples()
    fig, ax = plt.subplots(len(ex), 4, figsize=(14, 3.7 * len(ex)))
    for i, (c, n) in enumerate(ex):
        img, true = load_pair(c, "test", n)
        pred = detector.predict_image(img)
        pred = post(pred) if post else pred
        fixed_pred, _ = remove_shadows(img, pred)
        fixed_true, _ = remove_shadows(img, true)
        panels = [(f"{c.title()}: original", img), (f"predicted shadow ({name})", pred),
                  ("removed using predicted mask", fixed_pred), ("removed using true mask", fixed_true)]
        for j, (t, im) in enumerate(panels):
            ax[i, j].imshow(im, cmap="gray" if im.ndim == 2 else None)
            ax[i, j].set_title(t, fontsize=10); ax[i, j].axis("off")
    fig.suptitle("Shadow removal: each shadow is brightened by the gain measured across its border", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(path, dpi=140); plt.close(fig)
    return path


# ---------------------------------------------------------------- synthetic-shadow test
def add_shadow(img, mask, rng, hard=False):
    """Darken img inside mask like real shade: a random brightness factor, red kept a little less and
    blue a little more, plus a small skylight term (so it is not a pure multiplication), soft edges
    (hard=True: the shade ends exactly at the mask, so any brightening outside it counts as error)."""
    k = rng.uniform(*SYN_DIM)
    a = k * np.array([rng.uniform(*SYN_TINT_R), 1.0, rng.uniform(*SYN_TINT_B)], np.float32)
    b = rng.uniform(*SYN_SKY) * np.array([0.8, 0.9, 1.0], np.float32)
    w = (mask.astype(np.float32) if hard else
         np.clip(ndimage.gaussian_filter(mask.astype(np.float32), rng.uniform(*SYN_EDGE)) * 1.2, 0, 1))[..., None]
    x = img.astype(np.float32)
    return np.clip(np.rint((1 - w) * x + w * (a * x + b)), 0, 255).astype(np.uint8)


def synthetic_pairs(split="test", seed=SEED):
    """[(city, original, synthetic mask, real mask, shadowed, file name)]: photos with <= 15% real shadow, each given
    a real shadow shape from another photo of the same city, kept 3+ px away from the real shadows."""
    rng, pairs = np.random.default_rng([seed, 11]), []
    for c in CITIES:
        shares = {n: load_mask(c, split, n).mean() for n in list_files(c, split)}
        bases = [n for n, s in shares.items() if s <= SYN_BASE_MAX]
        shapes = [n for n, s in shares.items() if SYN_MASK_RANGE[0] <= s <= SYN_MASK_RANGE[1]]
        for b in rng.choice(bases, min(SYN_PER_CITY, len(bases)), replace=False):
            img, real = load_pair(c, split, b)
            m = load_mask(c, split, rng.choice(shapes)) & ~ndimage.binary_dilation(real, iterations=3)
            if m.sum() >= 500:
                pairs.append((c, img, m, real, add_shadow(img, m, rng), str(b)))
    return pairs


def rmse(a, b, where):
    """Root-mean-square error (0-255 scale) between two images over the pixels in where."""
    return float(np.sqrt(np.mean((a[where].astype(np.float32) - b[where].astype(np.float32)) ** 2)))


def _boot_mean(v, cities, sessions, seed, level=0.95, n=N_BOOT):
    """Bootstrap interval of the mean of v (one value per photo), resampling whole sampling sessions within
    each city, as the detection intervals do."""
    v, sessions = np.asarray(v, float), np.asarray(sessions)
    keys = sorted(set(sessions))
    sums = np.array([v[sessions == k].sum() for k in keys]); cnt = np.array([(sessions == k).sum() for k in keys])
    city_of = np.array([np.asarray(cities)[sessions == k][0] for k in keys])
    idx = _resample(city_of, n, seed)
    means = sums[idx].sum(1) / cnt[idx].sum(1)
    a = (1 - level) / 2 * 100
    return np.percentile(means, [a, 100 - a])


def real_mask_fringe(split="val", far=(5, 9)):
    """How shaded are the pixels just outside the hand-drawn masks? Per city, the mean log darkening of the
    pixels 1 and 2 px outside the mask relative to sunlit ground 5-9 px away (photos with >= 2% shadow).
    Synthetic shadows have either a soft penumbra (SYN_EDGE) or none (hard=True); this shows where real
    masks lie between the two."""
    out = {}
    for c in CITIES:
        d1, d2 = [], []
        for n in list_files(c, split):
            img, m = load_pair(c, split, n)
            if m.mean() < .02:
                continue
            L = np.log(img.astype(np.float32).mean(-1) + 1)
            d = ndimage.distance_transform_edt(~m)
            ref = L[(d > far[0]) & (d <= far[1])].mean()
            d1.append(ref - L[(d > 0) & (d <= 1)].mean()); d2.append(ref - L[(d > 1) & (d <= 2)].mean())
        out[c] = {"px1_darker_pct": float(100 * (1 - np.exp(-np.mean(d1)))), "px2_darker_pct": float(100 * (1 - np.exp(-np.mean(d2))))}
    return out


def synthetic_eval(detector=None, post=None, split="test", seed=SEED, figure=True):
    """Remove synthetic shadows and compare to the untouched original.

    Each method sees the synthetic shadow AND the photo's real shadows (as a detector would), but is scored
    only on the synthetic one: RMSE inside it, and RMSE in a 3-px ring around it (halos/outlines; pixels
    near real shadows excluded). Rows: no correction; mean/std matching, the border gain without the matte
    ("hard") and the border gain (default, with the matte) given the true mask; and the border gain given
    the detector's mask (plus the detector's F1 on these photos).
    The ring is also measured on a second copy of each photo whose synthetic shade ends exactly at the mask
    (hard edge): there, any brightening outside the mask is pure error, so a halo cannot hide.
    Intervals resample whole sampling sessions within each city. The paired comparisons (test only) put the
    default against each true-mask alternative on three error measures, Bonferroni-corrected."""
    rows, examples, det_counts = [], [], np.zeros(4, np.int64)
    alpha_low, alpha_n = 0, 0
    for i, (c, img, m, real, shadowed, name) in enumerate(synthetic_pairs(split, seed)):
        both = m | real
        hard_sh = add_shadow(img, m, np.random.default_rng([seed, 19, i]), hard=True)
        default = remove_shadows(shadowed, both, return_alpha=True)
        alpha_low += int((default[2][m] < 0.5).sum()); alpha_n += int(m.sum())
        outs = {"no correction": (shadowed, 0),
                "mean+std matching, true mask": remove_shadows(shadowed, both, "meanstd"),
                "border gain without matte, true mask": remove_shadows(shadowed, both, "hard"),
                "border gain, true mask": default[:2]}
        outs_hard = {"no correction": hard_sh,
                     "mean+std matching, true mask": remove_shadows(hard_sh, both, "meanstd")[0],
                     "border gain without matte, true mask": remove_shadows(hard_sh, both, "hard")[0],
                     "border gain, true mask": remove_shadows(hard_sh, both)[0]}
        if detector is not None:
            p = detector.predict_image(shadowed)
            p = post(p) if post else p
            det_counts += counts(p, both)
            outs["border gain, predicted mask"] = remove_shadows(shadowed, p)
        ring = ndimage.binary_dilation(m, iterations=3) & ~m & ~ndimage.binary_dilation(real, iterations=3)
        n_regions = int(ndimage.label(both)[1])
        for method, (o, skipped) in outs.items():
            rows.append({"city": c, "session": name.split("_highres")[0], "method": method, "rmse_in_shadow": rmse(o, img, m),
                         "rmse_edge_ring": rmse(o, img, ring) if ring.any() else np.nan,
                         "rmse_edge_ring_hard_edge": rmse(outs_hard[method], img, ring) if method in outs_hard and ring.any() else np.nan,
                         "regions_borrowed": skipped, "regions": n_regions})
        if len(examples) < 3 and c not in [e[0] for e in examples]:
            examples.append((c, img, shadowed, {k: v[0] for k, v in outs.items()}))
    df = pd.DataFrame(rows)
    summary = []
    for method, g in df.groupby("method", sort=False):
        lo, hi = _boot_mean(g.rmse_in_shadow.to_numpy(), g.city, g.session, [seed, 13])
        summary.append({"method": method, "rmse_in_shadow": g.rmse_in_shadow.mean(), "rmse_ci_low": lo, "rmse_ci_high": hi,
                        "rmse_edge_ring": g.rmse_edge_ring.mean(), "rmse_edge_ring_hard_edge": g.rmse_edge_ring_hard_edge.mean(),
                        "images": len(g), "regions_borrowed": int(g.regions_borrowed.sum()), "regions": int(g.regions.sum())})
    summary = pd.DataFrame(summary)
    if split == "test":
        summary.round(3).to_csv(os.path.join(RESULTS, "removal_synthetic.csv"), index=False)
        measures = ("rmse_in_shadow", "rmse_edge_ring", "rmse_edge_ring_hard_edge")
        others = ("mean+std matching, true mask", "border gain without matte, true mask")
        level = 1 - 0.05 / (len(measures) * len(others))
        base = df[df.method == "border gain, true mask"].reset_index(drop=True)
        paired = {"split": split, "images": int((df.method == "no correction").sum()), "n_boot": N_BOOT,
                  "interval_level": level, "resampling": "sampling sessions within each city",
                  "matte_below_half_share": alpha_low / max(alpha_n, 1), "comparisons": []}
        for other in others:
            g = df[df.method == other].reset_index(drop=True)
            for col in measures:
                d = g[col].to_numpy() - base[col].to_numpy()     # > 0: the default (with matte) has less error
                ok = np.isfinite(d)
                lo, hi = _boot_mean(d[ok], base.city[ok], base.session[ok], [seed, 13, len(paired["comparisons"])], level)
                paired["comparisons"].append({"other": other, "measure": col, "other_minus_default": float(d[ok].mean()),
                                              "ci_low": float(lo), "ci_high": float(hi),
                                              "default_better_on": int((d[ok] > 0).sum()), "images": int(ok.sum())})
        paired["real_mask_fringe_val"] = real_mask_fringe("val")
        if detector is not None:
            paired["detector_f1_on_synthetic_photos"] = float(metrics(det_counts)["f1"])
        with open(os.path.join(RESULTS, "removal_synthetic_paired.json"), "w") as f:
            json.dump(paired, f, indent=2)
    if figure:
        _synthetic_figure(examples)
    return summary


def _synthetic_figure(examples):
    """fig15: original, synthetic shadow, and each correction for one photo per city."""
    names = {"mean+std matching, true mask": "mean+std matching", "border gain without matte, true mask": "no matte (true mask)",
             "border gain, true mask": "border gain (true mask)",
             "border gain, predicted mask": "border gain (detected mask)"}
    keys = list(examples[0][3])[1:]
    cols = ["original (ground truth)", "with synthetic shadow"] + [names[k] for k in keys]
    fig, ax = plt.subplots(len(examples), len(cols), figsize=(3.4 * len(cols), 3.7 * len(examples)), squeeze=False)
    for i, (c, img, shadowed, outs) in enumerate(examples):
        for j, (t, im) in enumerate(zip(cols, [img, shadowed] + [outs[k] for k in keys])):
            ax[i, j].imshow(im); ax[i, j].axis("off")
            ax[i, j].set_title((f"{c.title()}: " if j == 0 else "") + t, fontsize=12)
    fig.suptitle("Synthetic shadow test: add a shadow where the truth is known, remove it, compare", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(os.path.join(FIGS, "fig15_synthetic_removal.png"), dpi=110)
    plt.close(fig)


def main():
    """Removal figures and the synthetic test with the compared model that was best on validation."""
    saved = joblib.load(os.path.join(RESULTS, "detectors.joblib"))
    best = saved["best"]
    det, post = saved["configs"][saved["sel_key"][best]]
    from models import cleanup
    clean = cleanup if post == "clean" else None
    figure(det, clean, best.lower())
    summary = synthetic_eval(det, clean)
    print(f"removal used: {best} ({saved['sel_key'][best]})")
    print(summary.round(3).to_string(index=False))
    return summary


if __name__ == "__main__":
    main()
