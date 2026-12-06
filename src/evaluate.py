"""Tune on validation, train, and score every detector on the full test split.

Protocol (the test split is used only for final scoring, never for any choice):
  1. Supervised models are trained on pixels sampled from all 1,350 training images. C / hidden-layer
     size is picked by F1 on sampled validation pixels.
  2. Every detector is then tuned on ALL 450 validation images, separately for raw masks and for
     masks after spatial cleanup:
        brightness baseline: the cutoff t        Otsu baseline: the guard
        k-means: k, rule (darkest / all) and guard       LR / NN: the probability cutoff
  3. For each model, the feature set (color vs color+context) and cleanup on/off are chosen by
     validation F1. tuning.json and the fitted detectors are saved at this point (selection is frozen).
  4. Test: pooled pixel metrics per city, overall and macro-averaged, with confusion counts; bootstrap
     95% CIs that resample sampling sessions within each city; paired bootstrap differences with a
     Bonferroni correction; false alarms on shadow-free images.
  5. Extra analyses: 5 training seeds, k-means with fixed default settings and with only a few labeled
     validation photos, cross-city transfer, a training-size learning curve, run time.

Run: python src/evaluate.py       Outputs: results/*.csv|json|joblib, figures/fig04-fig13, fig16
Smoke test: set SHADOW_SMOKE=4 to use only 4 images per city and split (fast, numbers meaningless).
"""
import copy, json, os, sys, time
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import CITIES, FIGS, RESULTS, SEED, list_files, load_pair
from features import COLOR_NAMES, V_COL, feature_names, image_features
from metrics import bootstrap_f1, bootstrap_macro_f1, counts, f1, metrics, paired_bootstrap_diff, per_image_f1
from models import (THRESHOLD_GRID, BrightnessShadow, KMeansShadow, LogisticShadow, MLPShadow,
                    OtsuShadow, cleanup)

SMOKE = int(os.environ.get("SHADOW_SMOKE", 0)) or None   # images per city/split in smoke-test mode
PER_IMAGE = 150                 # training pixels per training image (1,350 images -> 202,500 pixels)
LEARNING_SIZES = (25, 50, 150, 500)   # training pixels per image tried in the learning curve
VAL_PIXELS = 1000               # validation pixels per image, used only to pick C / hidden size
K_GRID = (3, 4, 5, 6, 8, 10)
RULES = ("darkest", "all")
GUARD_GRID = np.round(np.arange(0.40, 0.951, 0.025), 3)
BRIGHT_GRID = np.round(np.arange(0.10, 0.701, 0.02), 2)
LR_C_GRID = (0.1, 1.0, 10.0)
NN_HIDDEN_GRID = ((32,), (64,), (64, 32))
ROBUST_SEEDS = tuple(SEED + i for i in range(1, 5))   # extra seeds (SEED is the main run): 5 runs in total
SEED_WINDOW = 0.1               # extra-seed cutoffs are re-tuned within +-0.1 of the main cutoff
N_BOOT = 10000
KM_DEFAULTS = dict(k=4, guard=0.7, rule="darkest")     # fixed before any tuning: k-means with no label use
LABEL_BUDGET = (1, 3, 10, 30)   # labeled validation photos per city used to tune k-means' rule and guard
BUDGET_DRAWS = 50               # random draws of those photos per budget
ALPHA = 0.05
FEATURE_SETS = {"color": False, "color+context": True}
POSTS = ("raw", "clean")
BASELINES = ["Brightness threshold", "Otsu (per image)"]
MAIN = ["K-means", "Logistic regression", "Neural network"]
MODELS = BASELINES + MAIN
SUPERVISED = {"Logistic regression": (LogisticShadow, "C", LR_C_GRID),
              "Neural network": (MLPShadow, "hidden", NN_HIDDEN_GRID)}
PAIRS = [("Neural network", "Logistic regression"), ("Neural network", "K-means"),
         ("Logistic regression", "K-means"), ("K-means", "Brightness threshold"), ("K-means", "Otsu (per image)"),
         ("Brightness threshold", "Otsu (per image)")]
COLORS = {"Brightness threshold": "#a39e93", "Otsu (per image)": "#5c6b73",
          "K-means": "#7b6fd0", "Logistic regression": "#e07a2f", "Neural network": "#2a9d8f"}
ERR_COLORS = {"tp": (0.94, 0.89, 0.26), "fp": (0.85, 0.11, 0.38), "fn": (0.12, 0.53, 0.90)}   # colorblind-safe
plt.rcParams.update({"font.size": 12, "axes.titlesize": 13, "legend.fontsize": 10})


# ---------------------------------------------------------------- data helpers
def session(name):
    """Sampling session of a photo (a batch the dataset drew with one random seed; its photos are not neighbours),
    e.g. "chicago_session17_highres_paired_003.png" -> "chicago_session17"."""
    return name.split("_highres")[0]


def image_names(split):
    """{city: [file names]} for a split (only the first SMOKE files in smoke-test mode)."""
    return {c: list_files(c, split)[:SMOKE] for c in CITIES}


def iter_images(split, names, cities=CITIES):
    """Yield (city, image, mask, F12) for every listed image. F12 holds all 12 features; the 6 color
    features are its first 6 columns, so one computation serves both feature sets."""
    for c in cities:
        for n in names[c]:
            img, m = load_pair(c, split, n)
            yield c, img, m, image_features(img, True)


def cols(F12, context):
    """The feature columns a detector uses."""
    return F12 if context else F12[:, :len(COLOR_NAMES)]


def post_fn(post):
    return cleanup if post == "clean" else (lambda m: m)


def sample_pixels(split, names, draws):
    """Random pixels from every listed image, drawn once per seed.

    draws: {seed: pixels per image}. Returns {seed: (X12, y, rank, city)}; rank is each pixel's draw
    order within its image, so X[rank < n] is a nested n-per-image subset of the same draw."""
    rngs = {s: np.random.default_rng(s) for s in draws}
    out = {s: ([], [], [], []) for s in draws}
    for c, img, m, F in iter_images(split, names):
        for s, n in draws.items():
            idx = rngs[s].choice(m.size, n, replace=False)
            for lst, v in zip(out[s], (F[idx], m.reshape(-1)[idx], np.arange(n), np.full(n, c))):
                lst.append(v)
    return {s: tuple(np.concatenate(v) for v in out[s]) for s in draws}


def fit_supervised(name, context, X, y, value, seed=SEED):
    """Train one LR (value = C) or NN (value = hidden sizes) and record its training time."""
    cls, key, _ = SUPERVISED[name]
    kw = {key: value} if name == "Logistic regression" else {key: value, "seed": seed}
    t0 = time.time()
    m = cls(context, **kw).fit(cols(X, context), y)
    m.train_sec, m.value = time.time() - t0, value
    return m


def pixel_f1(m, X, y):
    """Best F1 over the cutoff grid on sampled validation pixels (used only to pick C / hidden size)."""
    p = m.proba(cols(X, m.context))
    return float(max(f1(counts(p >= t, y)) for t in THRESHOLD_GRID))


# ---------------------------------------------------------------- validation sweeps
def sweep_unsupervised(names):
    """One pass over validation images for the brightness, Otsu and k-means detectors.

    Stores per-image counts for every setting so any grid point can be scored by lookup:
      bright[i, t, post]        counts for cutoff BRIGHT_GRID[t]
      otsu: ratio[i], dark[i, post], empty[i]
      km[(tag, k)]: ratio[i] (k ascending cluster-brightness ratios), prefix[i, j, post] = counts
                    when the j darkest clusters are called shadow (j = 0..k)"""
    st = {"city": [], "bright": [], "otsu_ratio": [], "otsu_dark": [], "empty": [],
          "km": {(t, k): ([], []) for t in FEATURE_SETS for k in K_GRID}}
    for c, img, m, F12 in iter_images("val", names):
        st["city"].append(c)
        st["empty"].append(counts(np.zeros_like(m), m))
        v = F12[:, V_COL].reshape(m.shape)
        st["bright"].append([[counts(post_fn(p)(v < t), m) for p in POSTS] for t in BRIGHT_GRID])
        dark, ratio = OtsuShadow.dark_ratio(F12)
        st["otsu_ratio"].append(ratio)
        st["otsu_dark"].append([counts(post_fn(p)(dark.reshape(m.shape)), m) for p in POSTS])
        for tag, context in FEATURE_SETS.items():
            for k in K_GRID:
                rank, ratio = KMeansShadow(k, context=context).clusters(cols(F12, context))
                rank = rank.reshape(m.shape)
                pre = [[counts(post_fn(p)(rank < j), m) for p in POSTS] for j in range(k + 1)]
                st["km"][(tag, k)][0].append(ratio); st["km"][(tag, k)][1].append(pre)
    st = {k: (np.array(v) if k != "km" else v) for k, v in st.items()}
    st["km"] = {key: (np.array(r), np.array(p)) for key, (r, p) in st["km"].items()}
    return st


def kmeans_stats(split, names, tag, k):
    """Per-image k-means cluster ratios and prefix counts for one feature set and k (see sweep_unsupervised)."""
    ratio, pre = [], []
    for c, img, m, F12 in iter_images(split, names):
        rank, r = KMeansShadow(k, context=FEATURE_SETS[tag]).clusters(cols(F12, FEATURE_SETS[tag]))
        rank = rank.reshape(m.shape); ratio.append(r)
        pre.append([[counts(post_fn(p)(rank < j), m) for p in POSTS] for j in range(k + 1)])
    return np.array(ratio), np.array(pre)


def kmeans_counts(ratio, pre, guard, rule, post):
    """(n_images, 4) counts of k-means with one rule and guard, from kmeans_stats / sweep arrays."""
    j = np.array([KMeansShadow.n_shadow(r, guard, rule) for r in ratio])
    return pre[np.arange(len(j)), j, POSTS.index(post)]


def kmeans_grid(st, tag, k, cities=CITIES):
    """Pooled val F1 of every (rule, guard) for one feature set and k, on the given cities' images."""
    sel = np.isin(st["city"], cities)
    ratio, pre = st["km"][(tag, k)]
    rows = []
    for rule in RULES:
        for g in GUARD_GRID:
            j = np.array([KMeansShadow.n_shadow(r, g, rule) for r in ratio])
            tot = pre[np.arange(len(j)), j][sel].sum(0)               # (posts, 4)
            rows.append({"k": k, "rule": rule, "guard": float(g), "raw": float(f1(tot[0])), "clean": float(f1(tot[1]))})
    return rows


def tune_cutoffs(jobs, names):
    """Tune supervised probability cutoffs on full validation images (one pass for all jobs).

    jobs: {key: (detector, post, cutoff grid, cities)}. Sets each detector's threshold to the cutoff
    with the best pooled val F1 under its cleanup setting. Returns {key: [{"t", "f1"}]}."""
    acc = {k: np.zeros((len(g), 4), np.int64) for k, (_, _, g, _) in jobs.items()}
    cities = sorted({c for (_, _, _, cs) in jobs.values() for c in cs}, key=CITIES.index)
    for c, img, m, F12 in iter_images("val", names, cities):
        prob = {}
        for key, (d, post, grid, cs) in jobs.items():
            if c not in cs:
                continue
            if id(d.model) not in prob:
                prob[id(d.model)] = d.proba(cols(F12, d.context)).reshape(m.shape)
            for i, t in enumerate(grid):
                acc[key][i] += counts(post_fn(post)(prob[id(d.model)] >= t), m)
    out = {}
    for key, (d, _, grid, _) in jobs.items():
        s = f1(acc[key])
        d.threshold = float(grid[int(np.argmax(s))])
        out[key] = [{"t": float(t), "f1": float(v)} for t, v in zip(grid, s)]
    return out


# ---------------------------------------------------------------- scoring
def predict(det, F12, shape, cache):
    """Predict one image, sharing expensive work (clusters, Otsu, probabilities) between settings."""
    F = cols(F12, det.context)
    if isinstance(det, KMeansShadow):
        key = ("km", det.context, det.k, det.seed)
        if key not in cache:
            cache[key] = det.clusters(F)
        rank, ratio = cache[key]
        return (rank < det.n_shadow(ratio, det.guard, det.rule)).reshape(shape)
    if isinstance(det, OtsuShadow):
        if "otsu" not in cache:
            cache["otsu"] = det.dark_ratio(F)
        dark, ratio = cache["otsu"]
        return (dark if ratio <= det.guard else np.zeros_like(dark)).reshape(shape)
    if hasattr(det, "model"):
        key = ("p", id(det.model))
        if key not in cache:
            cache[key] = det.proba(F)
        return (cache[key] >= det.threshold).reshape(shape)
    return det.predict_features(F, shape)


def score(configs, split, names):
    """Run every config {key: (detector, post)} over full images.
    Returns ({key: (n_images, 4) counts}, city of each image)."""
    per, groups = {k: [] for k in configs}, []
    for c, img, m, F12 in iter_images(split, names):
        groups.append(c); cache = {}
        for key, (det, post) in configs.items():
            per[key].append(counts(post_fn(post)(predict(det, F12, m.shape, cache)), m))
    return {k: np.array(v) for k, v in per.items()}, np.array(groups)


def city_counts(per, groups):
    """Pooled counts per city and for all cities."""
    out = {c: per[groups == c].sum(0) for c in CITIES}
    out["all"] = per.sum(0)
    return out


def timing(configs, names, n=20):
    """Mean milliseconds per test image: feature extraction (per feature set), and each detector's
    prediction (+ cleanup if its setting uses it) on precomputed features (nothing shared between detectors)."""
    ft = {False: [], True: []}; pt = {k: [] for k in configs}
    for c in CITIES:
        for name in names[c][:n]:
            img, m = load_pair(c, "test", name)
            for context in ft:
                t0 = time.perf_counter(); F = image_features(img, context); ft[context].append(time.perf_counter() - t0)
            for key, (det, post) in configs.items():
                t0 = time.perf_counter()
                post_fn(post)(det.predict_features(cols(F, det.context), m.shape))
                pt[key].append(time.perf_counter() - t0)
    return {k: 1000 * float(np.mean(v)) for k, v in ft.items()}, {k: 1000 * float(np.mean(v)) for k, v in pt.items()}


# ---------------------------------------------------------------- main experiment
def main():
    os.makedirs(RESULTS, exist_ok=True); os.makedirs(FIGS, exist_ok=True)
    train_names, val_names, test_names = image_names("train"), image_names("val"), image_names("test")
    tuning = {"protocol": {"val_images": sum(map(len, val_names.values())), "per_image": PER_IMAGE,
                           "threshold_grid": THRESHOLD_GRID.tolist(), "guard_grid": GUARD_GRID.tolist(),
                           "bright_grid": BRIGHT_GRID.tolist(), "k_grid": K_GRID, "rules": RULES}}

    print("== sampling training and validation pixels", flush=True)
    tr = sample_pixels("train", train_names, {SEED: max(LEARNING_SIZES), **{s: PER_IMAGE for s in ROBUST_SEEDS}})
    va = sample_pixels("val", val_names, {SEED: VAL_PIXELS})[SEED]
    X0, y0, rank0, city0 = tr[SEED]
    main_px = rank0 < PER_IMAGE

    print("== choosing C / hidden size on validation pixels", flush=True)
    sup = {}
    for tag, context in FEATURE_SETS.items():
        for name, (_, key, grid) in SUPERVISED.items():
            table, best = [], None
            for value in grid:
                m = fit_supervised(name, context, X0[main_px], y0[main_px], value)
                s = pixel_f1(m, va[0], va[1])
                table.append({key: str(value), "val_pixel_f1": s, "train_sec": round(m.train_sec, 1)})
                if best is None or s > best[0]:
                    best = (s, m)
            sup[(name, tag)] = best[1]
            tuning[f"{name}|{tag}"] = {"hyper_grid": table, "chosen": str(best[1].value)}
            print(f"  {name} ({tag}): {table}", flush=True)

    print("== learning curve (training pixels per image)", flush=True)
    curve = []
    for name in SUPERVISED:
        value = sup[(name, "color+context")].value
        for n in LEARNING_SIZES:
            sel = rank0 < n
            m = fit_supervised(name, True, X0[sel], y0[sel], value)
            curve.append({"model": name, "pixels_per_image": n, "train_pixels": int(sel.sum()),
                          "val_pixel_f1": pixel_f1(m, va[0], va[1]), "train_sec": round(m.train_sec, 1)})
            print(f"  {curve[-1]}", flush=True)
    pd.DataFrame(curve).round(4).to_csv(os.path.join(RESULTS, "learning_curve.csv"), index=False)

    print("== tuning brightness, Otsu and k-means on all validation images", flush=True)
    st = sweep_unsupervised(val_names)
    configs, val_f1 = {}, {}
    bright = f1(st["bright"].sum(0))                                    # (t, posts)
    otsu_rows = []
    for g in GUARD_GRID:
        tot = np.where((st["otsu_ratio"] <= g)[:, None, None], st["otsu_dark"], st["empty"][:, None, :]).sum(0)
        otsu_rows.append({"guard": float(g), "raw": float(f1(tot[0])), "clean": float(f1(tot[1]))})
    tuning["Brightness threshold"] = {"grid": [{"t": float(t), "raw": float(r), "clean": float(c)} for t, (r, c) in zip(BRIGHT_GRID, bright)]}
    tuning["Otsu (per image)"] = {"grid": otsu_rows}
    for pi, post in enumerate(POSTS):
        i = int(np.argmax(bright[:, pi]))
        configs[("Brightness threshold", "brightness", post)] = (BrightnessShadow(float(BRIGHT_GRID[i])), post)
        val_f1[("Brightness threshold", "brightness", post)] = float(bright[i, pi])
        r = max(otsu_rows, key=lambda r: r[post])
        configs[("Otsu (per image)", "brightness", post)] = (OtsuShadow(r["guard"]), post)
        val_f1[("Otsu (per image)", "brightness", post)] = r[post]
    for tag, context in FEATURE_SETS.items():
        rows = [r for k in K_GRID for r in kmeans_grid(st, tag, k)]
        tuning[f"K-means|{tag}"] = {"grid": rows}
        for post in POSTS:
            r = max(rows, key=lambda r: r[post])
            configs[("K-means", tag, post)] = (KMeansShadow(r["k"], r["guard"], r["rule"], context), post)
            val_f1[("K-means", tag, post)] = r[post]
            tuning[f"K-means|{tag}"][post] = {"k": r["k"], "rule": r["rule"], "guard": r["guard"], "val_f1": r[post]}
        print(f"  K-means ({tag}): raw {tuning[f'K-means|{tag}']['raw']}, clean {tuning[f'K-means|{tag}']['clean']}", flush=True)

    print("== tuning probability cutoffs on all validation images", flush=True)
    jobs = {}
    for (name, tag), m in sup.items():
        for post in POSTS:
            d = copy.copy(m)                        # shares the fitted model, own threshold
            jobs[(name, tag, post)] = (d, post, THRESHOLD_GRID, CITIES)
    curves = tune_cutoffs(jobs, val_names)
    for key, (d, post, _, _) in jobs.items():
        configs[key] = (d, post)
        val_f1[key] = max(r["f1"] for r in curves[key])
        tuning[f"{key[0]}|{key[1]}"][post] = {"threshold": d.threshold, "val_f1": val_f1[key], "curve": curves[key]}

    selected = {}
    for name in MODELS:
        (n, tag, post), v = max(((k, v) for k, v in val_f1.items() if k[0] == name), key=lambda kv: kv[1])
        selected[name] = {"features": tag, "cleanup": post == "clean", "val_f1": v}
    tuning["selected_on_val"] = selected
    sel_key = {n: (n, s["features"], "clean" if s["cleanup"] else "raw") for n, s in selected.items()}
    best = max(MAIN, key=lambda n: selected[n]["val_f1"])      # used for shadow removal
    # k-means with settings fixed in advance (no label use at all), for reference
    d = KM_DEFAULTS; dkey = ("K-means (fixed defaults)", "color", "clean")
    r = [r for r in kmeans_grid(st, "color", d["k"]) if r["rule"] == d["rule"] and abs(r["guard"] - d["guard"]) < 1e-9][0]
    tuning["K-means (fixed defaults)"] = {**d, "features": "color", "cleanup": True, "val_f1": r["clean"]}
    configs[dkey] = (KMeansShadow(d["k"], d["guard"], d["rule"], False), "clean")
    joblib.dump({"configs": configs, "selected": selected, "sel_key": sel_key, "best": best},
                os.path.join(RESULTS, "detectors.joblib"))
    with open(os.path.join(RESULTS, "tuning.json"), "w") as f:
        json.dump(tuning, f, indent=2, default=float)
    print("  selected (frozen before testing):", json.dumps(selected), flush=True)

    print("== scoring every setting on the test split", flush=True)
    per, groups = score(configs, "test", test_names)
    sessions = np.array([f"{c}|{session(n)}" for c in CITIES for n in test_names[c]])   # same order as score()
    np.savez_compressed(os.path.join(RESULTS, "test_counts.npz"), city=groups, session=sessions,
                        **{"|".join(k): v for k, v in per.items()})
    rows = []
    for key, pc in per.items():
        name, tag, post = key
        cc = city_counts(pc, groups)
        for city, c in cc.items():
            sel = slice(None) if city == "all" else groups == city
            lo, hi = bootstrap_f1(pc[sel], groups[sel], N_BOOT, SEED, clusters=sessions[sel])
            rows.append({"model": name, "features": tag, "cleanup": post == "clean",
                         "selected_on_val": key == sel_key[name] if name in sel_key else None, "city": city,
                         **metrics(c), "f1_ci_low": lo, "f1_ci_high": hi, **dict(zip(["tp", "fp", "fn", "tn"], map(int, c)))})
        macro = {m: float(np.mean([metrics(cc[c])[m] for c in CITIES])) for m in ["accuracy", "precision", "recall", "f1", "iou"]}
        lo, hi = bootstrap_macro_f1(pc, groups, N_BOOT, SEED, clusters=sessions)
        rows.append({"model": name, "features": tag, "cleanup": post == "clean",
                     "selected_on_val": key == sel_key[name] if name in sel_key else None,
                     "city": "macro", **macro, "f1_ci_low": lo, "f1_ci_high": hi})
    any_key = next(iter(per))
    for city, c in city_counts(per[any_key], groups).items():
        shadow = c[0] + c[2]; total = c.sum()            # always-lit baseline: never predicts shadow
        rows.append({"model": "Always lit", "features": "-", "cleanup": False, "selected_on_val": None, "city": city,
                     **metrics(np.array([0, 0, shadow, total - shadow])), "tp": 0, "fp": 0, "fn": int(shadow), "tn": int(total - shadow)})
    df = pd.DataFrame(rows).round(4)
    df[["tp", "fp", "fn", "tn"]] = df[["tp", "fp", "fn", "tn"]].astype("Int64")   # blank for macro rows
    df.to_csv(os.path.join(RESULTS, "test_metrics.csv"), index=False)

    level = 1 - ALPHA / len(PAIRS)                       # Bonferroni-corrected interval level
    sig = {f"{a} - {b}": dict(zip(["diff", "ci_low", "ci_high"],
                                  paired_bootstrap_diff(per[sel_key[a]], per[sel_key[b]], groups, N_BOOT, SEED, level,
                                                        clusters=sessions)))
           for a, b in PAIRS}
    # per-city paired differences (same level), to show where a pooled ranking does not hold
    sig_city = {c: {f"{a} - {b}": dict(zip(["diff", "ci_low", "ci_high"], paired_bootstrap_diff(
                    per[sel_key[a]][groups == c], per[sel_key[b]][groups == c], groups[groups == c], N_BOOT, SEED, level,
                    clusters=sessions[groups == c]))) for a, b in PAIRS} for c in CITIES}

    # false alarms on test images that contain no shadow at all
    free = []
    for name in MODELS:
        pc = per[sel_key[name]]; none = (pc[:, 0] + pc[:, 2]) == 0
        for city in CITIES + ["all"]:
            s = none & ((groups == city) if city != "all" else True)
            fp = pc[s, 1]
            free.append({"model": name, "city": city, "shadow_free_images": int(s.sum()),
                         "images_with_false_alarm": int((fp > 0).sum()),
                         "false_alarm_pixel_pct": float(100 * fp.sum() / max(pc[s].sum(), 1))})
    pd.DataFrame(free).round(4).to_csv(os.path.join(RESULTS, "shadow_free.csv"), index=False)

    print("== timing", flush=True)
    feat_ms, pred_ms = timing({sel_key[n]: configs[sel_key[n]] for n in MODELS}, test_names)
    runtime = [{"model": n, "features": t, "cleanup": p == "clean",
                "train_sec": round(getattr(configs[(n, t, p)][0], "train_sec", 0.0), 1),
                "feature_ms_per_image": round(feat_ms[t == "color+context"], 1),
                "predict_ms_per_image": round(pred_ms[(n, t, p)], 1)} for (n, t, p) in (sel_key[m] for m in MODELS)]
    pd.DataFrame(runtime).to_csv(os.path.join(RESULTS, "runtime.csv"), index=False)

    main_f1 = {n: float(f1(per[sel_key[n]].sum(0))) for n in MAIN}
    robust, transfer = robustness_and_transfer(sel_key, configs, main_f1, tr, st, val_names, test_names)
    budget = label_budget(sel_key, configs, st, test_names, per, groups)
    with open(os.path.join(RESULTS, "significance.json"), "w") as f:
        json.dump({"interval_level": level, "n_boot": N_BOOT, "resampling_unit": "sampling session, within city",
                   "test_sessions": {c: int(len(set(sessions[groups == c]))) for c in CITIES},
                   "paired_bootstrap_f1_differences": sig, "per_city_paired_differences": sig_city,
                   "seed_robustness": robust}, f, indent=2, default=float)
    figures(df, configs, selected, sel_key, tuning, per, groups, test_names, transfer, curve, budget)
    return {"configs": configs, "selected": selected, "sel_key": sel_key, "metrics": df, "significance": sig}


# ---------------------------------------------------------------- extra experiments
def label_budget(sel_key, configs, st, test_names, per, groups):
    """How many labeled photos does k-means need? Its rule and guard are re-tuned on n random validation
    photos per city (k, features and cleanup as selected), BUDGET_DRAWS times, and scored on test."""
    print("== k-means label budget", flush=True)
    _, tag, post = sel_key["K-means"]; km = configs[sel_key["K-means"]][0]
    t_ratio, t_pre = kmeans_stats("test", test_names, tag, km.k)
    v_ratio, v_pre = st["km"][(tag, km.k)]
    city = np.asarray(st["city"]); rng = np.random.default_rng([SEED, 17])
    grid = [(rule, g) for rule in RULES for g in GUARD_GRID]
    v_cnt = np.stack([kmeans_counts(v_ratio, v_pre, g, rule, post) for rule, g in grid])     # (grid, images, 4)
    t_f1 = np.array([f1(kmeans_counts(t_ratio, t_pre, g, rule, post).sum(0)) for rule, g in grid])
    rows = []
    for n in LABEL_BUDGET:
        for draw in range(BUDGET_DRAWS):
            idx = np.concatenate([rng.choice(np.flatnonzero(city == c), min(n, (city == c).sum()), replace=False) for c in CITIES])
            i = int(np.argmax(f1(v_cnt[:, idx].sum(1))))
            rows.append({"photos_per_city": n, "draw": draw, "rule": grid[i][0], "guard": float(grid[i][1]), "test_f1": float(t_f1[i])})
    df = pd.DataFrame(rows)
    out = df.groupby("photos_per_city").test_f1.describe(percentiles=[.1, .5, .9])[["mean", "10%", "50%", "90%"]].reset_index()
    full = {"photos_per_city": int((city == CITIES[0]).sum()), "mean": float(f1(per[sel_key["K-means"]].sum(0)))}
    out = pd.concat([out, pd.DataFrame([{**full, "10%": full["mean"], "50%": full["mean"], "90%": full["mean"]}])])
    out.round(4).to_csv(os.path.join(RESULTS, "kmeans_label_budget.csv"), index=False)
    print(out.round(3).to_string(index=False), flush=True)
    return out


def robustness_and_transfer(sel_key, configs, main_f1, tr, st, val_names, test_names):
    """Seed robustness (5 seeds) and cross-city transfer (train on one city, test on all three).

    Seeds: supervised models are retrained on a new pixel sample (and, for the network, new initial
    weights), and k-means is re-run with a new initialization. Cross-city: supervised models are trained
    only on the source city's training pixels, with cutoffs tuned on its validation photos; k-means'
    rule and guard are tuned only on its validation photos. C / hidden size, k, the feature set and
    cleanup are kept from the all-city selection. As an oracle check, the supervised cutoff is also
    re-tuned on the TARGET city's validation photos (uses target labels)."""
    print("== seed robustness and cross-city transfer", flush=True)
    X0, y0, rank0, city0 = tr[SEED]
    jobs, test_cfg = {}, {}
    for name in SUPERVISED:
        _, tag, post = sel_key[name]; base, _ = configs[sel_key[name]]; context = FEATURE_SETS[tag]
        lo, hi = base.threshold - SEED_WINDOW, base.threshold + SEED_WINDOW
        window = THRESHOLD_GRID[(THRESHOLD_GRID >= lo - 1e-9) & (THRESHOLD_GRID <= hi + 1e-9)]
        for s in ROBUST_SEEDS:
            X, y, _, _ = tr[s]
            jobs[("seed", name, s)] = (fit_supervised(name, context, X, y, base.value, seed=s), post, window, CITIES)
        for src in CITIES:
            sel = (city0 == src) & (rank0 < 3 * PER_IMAGE)       # same pixel budget as the main model
            jobs[("city", name, src)] = (fit_supervised(name, context, X0[sel], y0[sel], base.value), post, THRESHOLD_GRID, [src])
            for dst in CITIES:
                if dst != src:
                    jobs[("city_tgt", name, src, dst)] = (copy.copy(jobs[("city", name, src)][0]), post, THRESHOLD_GRID, [dst])
    tune_cutoffs(jobs, val_names)
    for key, (d, post, _, _) in jobs.items():
        test_cfg[key] = (d, post)
    _, tag, post = sel_key["K-means"]; km, _ = configs[sel_key["K-means"]]
    for s in ROBUST_SEEDS:
        test_cfg[("seed", "K-means", s)] = (KMeansShadow(km.k, km.guard, km.rule, km.context, seed=s), post)
    for src in CITIES:
        r = max(kmeans_grid(st, tag, km.k, [src]), key=lambda r: r[post])
        test_cfg[("city", "K-means", src)] = (KMeansShadow(km.k, r["guard"], r["rule"], km.context), post)
    per, groups = score(test_cfg, "test", test_names)

    robust = {}
    for name in MAIN:
        scores = [main_f1[name]] + [float(f1(per[("seed", name, s)].sum(0))) for s in ROBUST_SEEDS]
        robust[name] = {"seeds": [SEED, *ROBUST_SEEDS], "test_f1": scores,
                        "mean": float(np.mean(scores)), "sd": float(np.std(scores, ddof=1))}
        print(f"  {name} seeds: {robust[name]}", flush=True)
    transfer, detail = {}, []
    for name in MAIN:
        mat = np.array([[f1(city_counts(per[("city", name, src)], groups)[dst]) for dst in CITIES] for src in CITIES])
        transfer[name] = mat
        print(f"  {name} transfer:\n{np.round(mat, 3)}", flush=True)
        for src in CITIES:
            for dst in CITIES:
                m = metrics(city_counts(per[("city", name, src)], groups)[dst])
                row = {"model": name, "train_city": src, "test_city": dst, "precision": m["precision"],
                       "recall": m["recall"], "f1": m["f1"]}
                if ("city_tgt", name, src, dst) in per:
                    row["f1_target_cutoff_oracle"] = float(f1(city_counts(per[("city_tgt", name, src, dst)], groups)[dst]))
                detail.append(row)
    pd.concat({n: pd.DataFrame(m, index=[f"train {c}" for c in CITIES], columns=[f"test {c}" for c in CITIES])
               for n, m in transfer.items()}).round(4).to_csv(os.path.join(RESULTS, "cross_city_f1.csv"))
    pd.DataFrame(detail).round(4).to_csv(os.path.join(RESULTS, "cross_city_detail.csv"), index=False)
    return robust, transfer


# ---------------------------------------------------------------- figures
def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(FIGS, name), dpi=150); plt.close(fig)


def overlay(img, pred, true):
    """Photo (dimmed) with correct shadow (TP) in yellow, false alarms (FP) in magenta and misses (FN) in
    blue (a colorblind-safe set), blended so the ground stays visible."""
    out = img.astype(np.float32) / 255 * 0.6
    for m, col in [(pred & true, ERR_COLORS["tp"]), (pred & ~true, ERR_COLORS["fp"]), (~pred & true, ERR_COLORS["fn"])]:
        out[m] = 0.35 * img[m].astype(np.float32) / 255 + 0.65 * np.array(col, np.float32)
    return out


def figures(df, configs, selected, sel_key, tuning, per, groups, test_names, transfer, curve, budget):
    """fig04-fig13, fig16 and fig17 from the saved results."""
    from removal import pick_examples
    test = df[df.city == "all"]
    det = lambda name: configs[sel_key[name]]

    # fig04: tuning curves on validation (brightness cutoff, Otsu guard, k-means guard per k and rule)
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.6))
    b = pd.DataFrame(tuning["Brightness threshold"]["grid"]); o = pd.DataFrame(tuning["Otsu (per image)"]["grid"])
    for p, ls in zip(POSTS, ["--", "-"]):
        ax[0].plot(b.t, b[p], ls, color=COLORS["Brightness threshold"], label=p)
        ax[1].plot(o.guard, o[p], ls, color=COLORS["Otsu (per image)"], label=p)
    ax[0].set_xlabel("brightness cutoff t (V < t is shadow)"); ax[0].set_title("Brightness threshold")
    ax[1].set_xlabel("guard"); ax[1].set_title("Otsu (per image)")
    km_tag = selected["K-means"]["features"]; post = "clean" if selected["K-means"]["cleanup"] else "raw"
    g = pd.DataFrame(tuning[f"K-means|{km_tag}"]["grid"])
    for a, rule in zip(ax[2:], RULES):
        for k, alpha in zip(K_GRID, np.linspace(.35, 1, len(K_GRID))):
            s = g[(g.k == k) & (g.rule == rule)]
            a.plot(s.guard, s[post], color=COLORS["K-means"], alpha=alpha, label=f"k = {k}")
        a.set_xlabel("guard (cluster V <= guard x photo V)")
        a.set_title(f"K-means, rule '{rule}' ({km_tag}, {post})")
    for a in ax:
        a.set_ylabel("validation F1"); a.set_ylim(0, 1); a.legend(fontsize=9, ncol=2); a.grid(alpha=.3)
    fig.suptitle("Tuning on validation images (the setting with the highest F1 is used on test)", fontsize=12)
    save(fig, "fig04_tuning.png")

    # fig05: test F1 per city for the validation-selected settings, with 95% session-bootstrap CIs
    fig, ax = plt.subplots(figsize=(13, 5.4)); w = .16
    cats = CITIES + ["all", "macro"]
    for i, name in enumerate(MODELS):
        s = selected[name]
        sub = df[(df.model == name) & (df.features == s["features"]) & (df.cleanup == s["cleanup"])].set_index("city")
        vals = [sub.loc[c, "f1"] for c in cats]
        xs = np.arange(len(cats)) + (i - 2) * w
        err = np.array([[vals[i] - sub.loc[c, "f1_ci_low"] for i, c in enumerate(cats)],
                        [sub.loc[c, "f1_ci_high"] - vals[i] for i, c in enumerate(cats)]])
        ax.bar(xs, vals, w, yerr=err, capsize=2, error_kw={"lw": 1}, color=COLORS[name], label=name)
        for x, v, e in zip(xs, vals, err[1]): ax.text(x, v + e + .012, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(range(len(cats))); ax.set_xticklabels([c.title() for c in CITIES] + ["All test pixels", "Mean of\n3 cities"])
    ax.set_ylabel("F1 on test set (95% CI)"); ax.set_ylim(0, 1); ax.legend(fontsize=10, ncol=5, loc="upper left")
    ax.set_title("Test F1 by city (each model uses the settings chosen on validation)")
    save(fig, "fig05_f1_by_city.png")

    # fig06: ablation of features x cleanup (test set, post-hoc; selection was made on validation)
    fig, ax = plt.subplots(figsize=(11, 5)); w = .2
    for i, name in enumerate(MAIN):
        for j, post in enumerate([False, True]):
            vals = [test[(test.model == name) & (test.features == f) & (test.cleanup == post)].f1.item() for f in FEATURE_SETS]
            xs = np.arange(2) * 1.6 + (i * 2 + j - 2.5) * w
            ax.bar(xs, vals, w, color=COLORS[name], alpha=1 if post else .5, label=f"{name}{' + cleanup' if post else ''}")
            for x, v in zip(xs, vals): ax.text(x, v + .01, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_xticks(np.arange(2) * 1.6); ax.set_xticklabels(["Color features only (6)", "Color + context features (12)"])
    ax.set_ylabel("F1 (all test images)"); ax.set_ylim(0, 1); ax.legend(fontsize=9, ncol=3, loc="upper left")
    ax.set_title("Ablation on the test set: feature set x cleanup (each bar tuned on validation)")
    save(fig, "fig06_ablation.png")

    # fig07: precision-recall curves on sampled test pixels, plus the operating points
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for name in SUPERVISED:
        d, _ = det(name); rng = np.random.default_rng(SEED)     # same pixels for both models
        X, y = [], []
        for c in CITIES:
            for n in test_names[c][::3]:
                img, m = load_pair(c, "test", n); idx = rng.choice(m.size, 2000, replace=False)
                X.append(image_features(img, d.context)[idx]); y.append(m.reshape(-1)[idx])
        X, y = np.concatenate(X), np.concatenate(y)
        pr, rc, _ = precision_recall_curve(y, d.proba(X))
        ax.plot(rc, pr, color=COLORS[name], label=f"{name} (raw pixels, all cutoffs)")
    for name in MODELS:
        r = test[(test.model == name) & (test.features == selected[name]["features"]) & (test.cleanup == selected[name]["cleanup"])]
        ax.plot(r.recall, r.precision, "*" if name in MAIN else "s", ms=13 if name in MAIN else 8,
                color=COLORS[name], mec="k", label=f"{name}: selected setting")
    ax.axhline(y.mean(), ls=":", color="gray", label=f"random guessing ({y.mean():.0%} shadow)")
    ax.set_xlabel("recall (share of true shadow found)"); ax.set_ylabel("precision (share of predictions that are shadow)")
    ax.set_title("Precision-recall (curves: raw probabilities on\n2,000 pixels of every 3rd test photo; markers: chosen settings)", fontsize=11)
    ax.legend(fontsize=8); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    save(fig, "fig07_precision_recall.png")

    # fig08: neural network training curves
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for tag, ls in zip(FEATURE_SETS, ["--", "-"]):
        mlp = configs[("Neural network", tag, "raw")][0].model
        ax[0].plot(mlp.loss_curve_, ls, color=COLORS["Neural network"], label=f"{tag} {mlp.hidden_layer_sizes}")
        ax[1].plot(mlp.validation_scores_, ls, color=COLORS["Neural network"], label=tag)
    ax[0].set_title("Training loss (cross-entropy)"); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss")
    ax[1].set_title("Held-out accuracy (10% of training pixels,\nused for early stopping)"); ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy")
    for a in ax: a.legend()
    save(fig, "fig08_nn_training_curves.png")

    # fig09: logistic regression coefficients (features are standardized, so sizes are comparable)
    lr = configs[("Logistic regression", "color+context", "raw")][0]
    coef = pd.Series(lr.model.coef_[0], index=feature_names(True)).sort_values()
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.barh(coef.index, coef.values, color=np.where(coef.values > 0, "#2b2d42", "#f2c14e"))
    ax.axvline(0, color="k", lw=.8); ax.set_xlabel("weight (positive = pushes toward shadow)")
    ax.set_title("Logistic regression weights (standardized features)\ncorrelated features share weight: not importances", fontsize=11)
    save(fig, "fig09_logreg_weights.png")

    # fig10: per-image F1 distribution
    fig, ax = plt.subplots(figsize=(13, 5.6))
    data, pos, cols_ = [], [], []
    for j, city in enumerate(CITIES):
        for i, name in enumerate(MODELS):
            v = per_image_f1(per[sel_key[name]][groups == city]); data.append(v[~np.isnan(v)])
            pos.append(j * 6 + i); cols_.append(COLORS[name])
    bp = ax.boxplot(data, positions=pos, widths=.8, patch_artist=True, showfliers=False,
                    medianprops={"color": "black", "lw": 2})
    for patch, c in zip(bp["boxes"], cols_): patch.set_facecolor(c)
    ax.set_xticks([2, 8, 14]); ax.set_xticklabels([c.title() for c in CITIES]); ax.set_ylabel("F1 per test image")
    ax.legend([plt.Rectangle((0, 0), 1, 1, color=COLORS[m]) for m in MODELS], MODELS, fontsize=10, ncol=5,
              loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False)
    ax.set_title("F1 per test image (images with no shadow and no prediction excluded)")
    save(fig, "fig10_per_image_f1.png")

    # fig11: example predictions as error overlays (same images as the removal figure and website)
    show = ["Brightness threshold"] + MAIN
    ex = pick_examples()
    fig, ax = plt.subplots(len(ex), len(show) + 1, figsize=(3.2 * (len(show) + 1), 3.4 * len(ex)))
    for i, (city, n) in enumerate(ex):
        img, m = load_pair(city, "test", n)
        ax[i, 0].imshow(img); ax[i, 0].set_title(f"{city.title()}: image", fontsize=10)
        for j, name in enumerate(show):
            d, post = det(name); p = post_fn(post)(d.predict_image(img))
            ax[i, j + 1].imshow(overlay(img, p, m)); ax[i, j + 1].set_title(f"{name}: F1 {f1(counts(p, m)):.2f}", fontsize=9)
    for a in ax.ravel(): a.axis("off")
    fig.suptitle("Test predictions: yellow = correct shadow, magenta = false alarm, blue = missed shadow", fontsize=14)
    save(fig, "fig11_examples.png")

    # fig12: the four worst test images (with at least 2% shadow) of the neural network and of k-means
    flat = [(c, n) for c in CITIES for n in test_names[c]]
    fig, ax = plt.subplots(4, 4, figsize=(14, 15), constrained_layout=True)
    for r, name in enumerate(["Neural network", "K-means"]):
        allp = per[sel_key[name]]; f1s = per_image_f1(allp); share = (allp[:, 0] + allp[:, 2]) / allp.sum(1)
        worst = [i for i in np.argsort(np.nan_to_num(f1s, nan=9)) if share[i] >= .02][:4]
        d, post = det(name)
        for j, i in enumerate(worst):
            c, n = flat[i]; img, m = load_pair(c, "test", n); p = post_fn(post)(d.predict_image(img))
            ax[2 * r, j].imshow(img); ax[2 * r, j].set_title(f"{c.title()} ({share[i]:.0%} shadow)", fontsize=11)
            ax[2 * r + 1, j].imshow(overlay(img, p, m)); ax[2 * r + 1, j].set_title(f"{name}: F1 {f1s[i]:.2f}", fontsize=11)
    for a in ax.ravel(): a.axis("off")
    fig.suptitle("Failure cases: each model's four worst test photos (magenta = false alarm, blue = missed)", fontsize=14)
    fig.savefig(os.path.join(FIGS, "fig12_failure_cases.png"), dpi=120); plt.close(fig)

    # fig13: cross-city transfer
    fig, ax = plt.subplots(1, 3, figsize=(16, 5), sharey=True, constrained_layout=True)
    for a, (name, mat) in zip(ax, transfer.items()):
        im = a.imshow(mat, cmap="viridis", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                a.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=13,
                       color="black" if mat[i, j] > .6 else "white", fontweight="bold" if i == j else None)
        a.set_xticks(range(3)); a.set_xticklabels([f"test\n{c.title()}" for c in CITIES])
        a.set_yticks(range(3)); a.set_yticklabels([f"train {c.title()}" for c in CITIES]); a.set_title(name)
    fig.colorbar(im, ax=ax, shrink=.8, label="test F1")
    fig.suptitle("Cross-city transfer: test F1 when training / tuning on one city\n"
                 "(C / hidden size, k, features and cleanup kept from the all-city selection)", fontsize=12)
    fig.savefig(os.path.join(FIGS, "fig13_cross_city.png"), dpi=150, bbox_inches="tight"); plt.close(fig)

    # fig16: learning curve
    lc = pd.DataFrame(curve)
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for name in SUPERVISED:
        s = lc[lc.model == name]
        ax.plot(s.train_pixels, s.val_pixel_f1, "o-", color=COLORS[name], label=name)
    ax.set_xscale("log"); ax.set_xlabel("training pixels (log scale)"); ax.set_ylabel("validation F1 (sampled pixels)")
    ax.set_title("Learning curve: does more training data help?"); ax.legend(); ax.grid(alpha=.3)
    save(fig, "fig16_learning_curve.png")

    # fig17: k-means label budget
    b = budget[budget.photos_per_city <= max(LABEL_BUDGET)]
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.fill_between(b.photos_per_city, b["10%"], b["90%"], color=COLORS["K-means"], alpha=.2, label="k-means, 10-90% of draws")
    ax.plot(b.photos_per_city, b["50%"], "o-", color=COLORS["K-means"], label="k-means, median of draws")
    full = budget.iloc[-1]
    ax.axhline(full["mean"], color=COLORS["K-means"], ls="--", label=f"k-means tuned on all {int(full.photos_per_city)} photos/city")
    for name in ["Brightness threshold", "Logistic regression", "Neural network"]:
        ax.axhline(test[(test.model == name) & (test.features == selected[name]["features"]) & (test.cleanup == selected[name]["cleanup"])].f1.item(),
                   color=COLORS[name], ls=":", label=name)
    ax.set_xscale("log"); ax.set_xticks(LABEL_BUDGET); ax.set_xticklabels(LABEL_BUDGET)
    ax.set_xlabel("labeled validation photos per city used to tune k-means' rule and guard")
    ax.set_ylabel("test F1"); ax.set_ylim(0, 1); ax.legend(fontsize=9, loc="lower right"); ax.grid(alpha=.3)
    ax.set_title("How many labeled photos does k-means need?")
    save(fig, "fig17_kmeans_label_budget.png")


if __name__ == "__main__":
    main()
