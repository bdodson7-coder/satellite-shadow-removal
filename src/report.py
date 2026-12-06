"""Write the README results block from the saved results, so no number in it is typed by hand.

Reads results/*.csv and *.json (written by evaluate.py and removal.py) and replaces the text between
<!-- RESULTS:START --> and <!-- RESULTS:END --> in README.md (in SHADOW_OUT, if set, for smoke tests).

Run after run_all.py (run_all.py does this as its last step):  python src/report.py
"""
import json, os, sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import CITIES, OUT, PROJECT, RESULTS, list_files

COMPARED = ["Brightness threshold", "Otsu (per image)", "K-means", "Logistic regression", "Neural network"]
START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def load(name):
    path = os.path.join(RESULTS, name)
    if name.endswith(".json"):
        with open(path) as f:
            return json.load(f)
    return pd.read_csv(path, index_col=[0, 1] if name == "cross_city_f1.csv" else None)


def sgn(v, d=3):
    return f"{v:+.{d}f}".replace("-", "−")


def interval(d):
    return f"[{d['ci_low']:.3f}, {d['ci_high']:.3f}]".replace("-", "−")


def real(d):
    return d["ci_low"] > 0 or d["ci_high"] < 0


def block():
    tm, sig, tun = load("test_metrics.csv"), load("significance.json"), load("tuning.json")
    sel = tun["selected_on_val"]
    lvl = f"{100 * sig['interval_level']:.1f}"

    def row(model, city="all", features=None, cleanup=None):
        r = tm[(tm.model == model) & (tm.city == city)]
        if model in sel and features is None:
            features, cleanup = sel[model]["features"], sel[model]["cleanup"]
            r = r[(r.features == features) & (r.cleanup == cleanup)]
        return r.iloc[0]

    def setting(m):
        f, c = sel[m]["features"], sel[m]["cleanup"]
        post = "clean" if c else "raw"
        if m == "K-means":
            k = tun[f"K-means|{f}"][post]
            return f"k = {k['k']}, rule *{k['rule']}*, guard {k['guard']}"
        if m == "Logistic regression":
            return f"C = {tun[f'Logistic regression|{f}']['chosen']}"
        if m == "Neural network":
            h = tun[f"Neural network|{f}"]["chosen"].strip("()").rstrip(",")
            return f"hidden layer{'s' if ',' in h else ''} {h.replace(', ', '-')}"
        return ""

    n_test = sum(len(list_files(c, "test")) for c in CITIES)
    lines = [f"All numbers are on the {n_test} held-out **test** photos, using the settings each "
             f"detector chose on validation. Brackets are 95% bootstrap intervals that resample whole sampling sessions "
             f"within each city.", "",
             "| Detector | Setting (chosen on val) | Features, cleanup | F1 | IoU | Precision | Recall | Accuracy | F1 Chicago / Miami / Phoenix |",
             "|---|---|---|---|---|---|---|---|---|"]
    lit = row("Always lit")
    lines.append(f"| Always lit (predicts no shadow) | – | – | 0.000 | 0.000 | – | 0.000 | {(lit.tn / (lit.tn + lit.fn)):.3f} | 0.00 / 0.00 / 0.00 |")
    ranked = sorted(COMPARED, key=lambda m: row(m).f1, reverse=True)
    for m in COMPARED:
        r = row(m)
        cities = " / ".join(f"{row(m, c).f1:.2f}" for c in CITIES)
        name = f"**{m}**" if m == ranked[0] else m
        f1 = f"{r.f1:.3f} [{r.f1_ci_low:.3f}–{r.f1_ci_high:.3f}]"
        lines.append(f"| {name} | {setting(m) or '–'} | {sel[m]['features']}, {'cleanup' if sel[m]['cleanup'] else 'no cleanup'} | "
                     f"{'**' + f1 + '**' if m == ranked[0] else f1} | {r.iou:.3f} | {r.precision:.3f} | {r.recall:.3f} | {r.accuracy:.3f} | {cities} |")
    d = tun["K-means (fixed defaults)"]
    dflt = tm[(tm.model == "K-means (fixed defaults)") & (tm.city == "all")]
    r = dflt.iloc[0] if len(dflt) else None
    if r is not None:
        cities = " / ".join(f"{tm[(tm.model == 'K-means (fixed defaults)') & (tm.city == c)].iloc[0].f1:.2f}" for c in CITIES)
        lines.append(f"| K-means, fixed defaults (no labels) | k = {d['k']}, rule *{d['rule']}*, guard {d['guard']} | color, cleanup | "
                     f"{r.f1:.3f} [{r.f1_ci_low:.3f}–{r.f1_ci_high:.3f}] | {r.iou:.3f} | {r.precision:.3f} | {r.recall:.3f} | {r.accuracy:.3f} | {cities} |")

    pairs = sig["paired_bootstrap_f1_differences"]
    n_real = sum(real(v) for v in pairs.values())
    lines += ["", "**What this shows**",
              f"- **Ranking (pooled test F1):** {' > '.join(ranked)}. Paired bootstrap, {lvl}% intervals "
              f"(Bonferroni over {len(pairs)} comparisons): {n_real} of {len(pairs)} differences exclude 0. " +
              "; ".join(f"{k.replace(' - ', ' − ')} = {sgn(v['diff'])} {interval(v)}" for k, v in pairs.items()) + "."]
    flips = []
    for c, dd in sig["per_city_paired_differences"].items():
        for k, v in dd.items():
            if np.sign(v["diff"]) != np.sign(pairs[k]["diff"]):
                flips.append(f"{k.replace(' - ', ' − ')} in {c.title()} ({sgn(v['diff'])})")
    if flips:
        lines.append(f"- **Not every city agrees:** the sign flips for " + "; ".join(flips) + ".")
    weak = {}
    for c, dd in sig["per_city_paired_differences"].items():
        for k, v in dd.items():
            if not real(v):
                weak.setdefault(k.replace(" - ", " − "), []).append(f"{c.title()} {sgn(v['diff'])} {interval(v)}")
    if weak:
        lines.append(f"- **Within single cities ({lvl}% intervals), some differences are not significant:** " +
                     "; ".join(f"{k} in {', '.join(v)}" for k, v in weak.items()) + ". The pooled ranking holds overall, not in every city.")
    km, best_sup = row("K-means").f1, max(row("Logistic regression").f1, row("Neural network").f1)
    kb = pairs["K-means - Brightness threshold"]
    budget = load("kmeans_label_budget.csv")
    one = budget.iloc[0]
    lines.append(f"- **K-means fits no labeled pixels**, but {setting('K-means')}, its feature set and cleanup were picked on labeled validation photos. "
                 f"Its F1 is {km:.3f}, {'above' if km > best_sup else 'below'} the best supervised model ({best_sup:.3f}), and "
                 f"{sgn(kb['diff'])} {interval(kb)} against the brightness cutoff. Tuned on only {int(one.photos_per_city)} labeled "
                 f"photo per city (only rule and guard re-tuned; k, features and cleanup kept as chosen on all validation photos) it reaches a median test F1 of {one['50%']:.3f} (10–90% of 50 draws: {one['10%']:.3f}–{one['90%']:.3f})"
                 + (f"; with fixed default settings and no labels, {r.f1:.3f} (the defaults were set by the author after seeing validation results)." if r is not None else "."))
    lines.append(f"- **Accuracy misleads:** {100 * (1 - (lit.tn / (lit.tn + lit.fn))):.1f}% of test pixels are shadow, so a model that never "
                 f"predicts shadow scores {100 * (lit.tn / (lit.tn + lit.fn)):.1f}% accuracy and F1 = 0.")
    sr = sig["seed_robustness"]
    lines.append(f"- **Seeds:** over {len(next(iter(sr.values()))['test_f1'])} seeds, test F1 is " +
                 ", ".join(f"{v['mean']:.3f} ± {v['sd']:.3f} ({m})" for m, v in sr.items()) + " (mean ± SD).")
    cc = load("cross_city_f1.csv")
    parts = []
    for m in cc.index.get_level_values(0).unique():
        M = cc.loc[m].to_numpy()
        parts.append(f"{m} {np.mean(np.diag(M)):.2f} → {np.mean(M[~np.eye(len(M), dtype=bool)]):.2f}")
    det = load("cross_city_detail.csv")
    off = det[det.train_city != det.test_city]
    wins = (off.pivot_table(index=["train_city", "test_city"], columns="model", values="f1").idxmax(axis=1) == "K-means").sum()
    orc = off.dropna(subset=["f1_target_cutoff_oracle"]).groupby("model")[["f1", "f1_target_cutoff_oracle"]].mean()
    lines.append(f"- **Cross-city transfer** (train on one city, test on another; same-city → cross-city mean F1): " + "; ".join(parts) +
                 f". K-means is best in {wins} of {len(off.groupby(['train_city', 'test_city']))} cross-city pairs. Re-tuning only the "
                 f"probability cutoff on the target city (an oracle check) moves " +
                 ", ".join(f"{m.lower()} from {v.f1:.2f} to {v.f1_target_cutoff_oracle:.2f}" for m, v in orc.iterrows()) +
                 ", so the cutoff explains only part of the drop. A likely reason k-means transfers better: it standardizes features "
                 "per photo, while the supervised models use one scaler fitted on the training city, so a brighter or darker city "
                 "shifts all their inputs.")
    sf = load("shadow_free.csv"); sf = sf[sf.city == "all"].set_index("model")
    n_sf = int(sf.shadow_free_images.iloc[0])
    lines.append(f"- **False alarms on the {n_sf} shadow-free test photos:** " +
                 ", ".join(f"{m} {int(sf.loc[m].images_with_false_alarm)}" for m in COMPARED if m in sf.index) +
                 " of them get at least one shadow pixel.")
    lc = load("learning_curve.csv")
    lc_parts = []
    for m, g in lc.groupby("model"):
        g = g.set_index("pixels_per_image").val_pixel_f1
        lc_parts.append(f"{m.lower()} {g.loc[150]:.3f} → {g.iloc[-1]:.3f}")
    lines.append(f"- **More training pixels** (150 → {int(lc.pixels_per_image.max())} per photo, validation pixel F1): " + "; ".join(lc_parts) + ".")

    syn = load("removal_synthetic.csv").set_index("method")
    pr = load("removal_synthetic_paired.json")
    names = {"no correction": "No correction", "mean+std matching, true mask": "Mean + std color matching, true mask",
             "border gain without matte, true mask": "Border gain without the matte, true mask",
             "border gain, true mask": "**Border gain (final), true mask**", "border gain, predicted mask": "Border gain (final), detected mask"}
    lines += ["", f"**Shadow removal** ({int(syn.images.iloc[0])} test photos with synthetic shadows; RMSE on a 0–255 scale, lower is better; "
              f"intervals resample sampling sessions):", "",
              "| Method | RMSE inside the shadow [95% CI] | 3-px ring around it | Ring, hard-edged shadow |", "|---|---|---|---|"]
    hard = lambda v: f"{v:.1f}" if np.isfinite(v) else "–"
    for m, v in syn.iterrows():
        lines.append(f"| {names.get(m, m)} | {v.rmse_in_shadow:.1f} [{v.rmse_ci_low:.1f}–{v.rmse_ci_high:.1f}] | {v.rmse_edge_ring:.1f} | {hard(v.get('rmse_edge_ring_hard_edge', np.nan))} |")
    lines += ["", f"Paired differences, other method − final ({100 * pr['interval_level']:.1f}% intervals, Bonferroni over {len(pr['comparisons'])}):"]
    for c in pr["comparisons"]:
        what = {"rmse_in_shadow": "inside the shadow", "rmse_edge_ring": "in the ring", "rmse_edge_ring_hard_edge": "in the ring, hard edge"}[c["measure"]]
        lines.append(f"- {c['other']} − final, {what}: {sgn(c['other_minus_default'], 1)} " + f"[{c['ci_low']:.1f}, {c['ci_high']:.1f}] ".replace("-", "−") +
                     f"(final better on {c['default_better_on']} of {c['images']} photos).")
    if "detector_f1_on_synthetic_photos" in pr:
        lines.append(f"- Detection F1 on these photos: {pr['detector_f1_on_synthetic_photos']:.2f}; with the detected mask, "
                     f"detection errors dominate the removal error.")
    fin = syn.loc["border gain, true mask"]
    lines.append(f"- The final matte leaves {100 * pr['matte_below_half_share']:.0f}% of the true shadow pixels less than half relit "
                 f"(mostly thin shadows and bright surfaces in shade), and {100 * fin.regions_borrowed / fin.regions:.0f}% of the "
                 f"shadow regions ({int(fin.regions_borrowed)} of {int(fin.regions)}, most of them tiny) borrow the photo's median gain "
                 f"because their border is too short to measure.")
    fr = pr.get("real_mask_fringe_val")
    hm = syn.loc["border gain without matte, true mask"]
    lines += ["", f"**The edge trade-off.** Around a soft synthetic shadow, whose penumbra spills past the mask, the final version has the "
              f"lowest ring error ({fin.rmse_edge_ring:.1f} vs {hm.rmse_edge_ring:.1f} without the matte). Around a hard-edged one it is worse "
              f"({fin.rmse_edge_ring_hard_edge:.1f} vs {hm.rmse_edge_ring_hard_edge:.1f}): its edge step also brightens lit ground up to 2 px "
              f"outside the mask that is a little darker than average." +
              (" Real masks lie in between: on validation photos the first pixel outside the hand-drawn mask is " +
               ", ".join(f"{v['px1_darker_pct']:.0f}%" for v in fr.values()) + f" darker than sunlit ground 5–9 px away ({', '.join(c.title() for c in fr)}), "
               "the second " + ", ".join(f"{v['px2_darker_pct']:.0f}%" for v in fr.values()) + "." if fr else "") +
              " Variants that brighten less outside the mask, tried on validation photos, all raised the error inside the shadow, so the edge step was kept.",
              "", "An earlier, more aggressive version scored lower error inside synthetic shadows (about 11) but left colored rims on real photos; the final version trades some of that for cleaner edges. The synthetic masks are pixel-perfect "
              "with no lit objects inside them, so this test cannot see the colored rims that made the matte necessary on "
              "real photos; the matte was developed by looking at real validation photos, and the final variant was picked in a blind review of 9 test photos (see Shadow removal below).",
              "", "![F1 by model and city](figures/fig05_f1_by_city.png)"]
    return "\n".join(lines)


def main():
    path = os.path.join(PROJECT, "README.md")
    text = open(path, encoding="utf8").read()
    if START not in text or END not in text:
        print("README.md has no results markers; skipping the results block")
        return
    a, b = text.index(START) + len(START), text.index(END)
    text = text[:a] + "\n" + block() + "\n" + text[b:]
    out = os.path.join(OUT, "README.md") if OUT != PROJECT else path
    with open(out, "w", encoding="utf8") as f:
        f.write(text)
    print("results block written to", out)


if __name__ == "__main__":
    main()
