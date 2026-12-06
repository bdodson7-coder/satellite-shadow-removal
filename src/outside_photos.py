"""Try the trained detectors on photos from outside the dataset: 12 scenes of the UNC Charlotte campus.

ShadowTransfer covers only Chicago, Miami and Phoenix. This script takes twelve 384 x 384 patches from a
2025 NAIP photo of Charlotte, NC (public domain, same 0.3 m/pixel resolution as the dataset), runs the
five detectors that evaluate.py selected (results/detectors.joblib, nothing is retrained) and removes the
shadows with the same model and method as removal.py.

There is no hand-drawn mask for these photos, so there is no F1 score: this is a visual check. The table
reports how much of each photo every model marks as shadow and how often two models agree.

Run after src/evaluate.py:  python src/outside_photos.py
Photos are downloaded once into data/outside/ (about 3.3 MB in total) and reused after that.
Outputs: figures/fig18_outside_photos.png (6 representative scenes for print readability),
results/outside_photos.csv (all 12)
"""
import json, os, shutil, sys, time, urllib.request
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import DOCS, FIGS, PROJECT, RESULTS
from evaluate import MODELS, post_fn
import removal

OUTSIDE = os.path.join(PROJECT, "data", "outside")
SITE = os.path.join(DOCS, "assets", "outside")
SIZE = 384                     # same patch size as ShadowTransfer
GSD = 0.3                      # metres per pixel, same as the ShadowTransfer highres set
# NAIP 2025, North Carolina, quarter-quad m_3508043_sw (covers the UNC Charlotte main campus), taken
# 22 June 2025. Served by Microsoft's Planetary Computer; the photo is in UTM zone 17N (EPSG:26917).
ITEM = "nc_m_3508043_sw_17_030_20250622"
ORIGIN = (522714.3, 3907755.3)  # top-left corner of the full photo (metres, EPSG:26917)
API = "https://planetarycomputer.microsoft.com/api/data/v1/item/bbox"
# (file tag, row label, what makes it hard, top-left pixel (column, row) in the full photo)
SCENES = [
    ("dorms",    "Dorm buildings",   "real building shadows",       (4667, 3530)),
    ("woodward", "Woodward Hall",    "rotunda, building shadows",   (4180, 1730)),
    ("library",  "Atkins Library",   "tower shadow, courtyard",     (5220, 2320)),
    ("union",    "Student Union",    "angled walls, tree shadows",  (4740, 1310)),
    ("fretwell", "Fretwell",         "deep shadows, dark skylight", (6150, 2240)),
    ("stadium",  "Football stadium", "dark paint, short shadows",   (2867, 620)),
    ("pond",     "Campus pond",      "dark water, not shadow",      (5552, 3098)),
    ("parking",  "Parking lot",      "dark asphalt, cars",          (7203, 1167)),
    ("blueturf", "Blue turf field",  "bright blue turf, not shadow",(2420, 1820)),
    ("woods",    "Campus woods",     "dark tree canopy",            (3050, 3250)),
    ("plaza",    "Library & plaza",  "bright roofs, brick paths",   (5550, 2500)),
    ("baseball", "Baseball field",   "red clay, turf, stands",      (3100, 1480)),
]
# Six scenes shown in static fig18 (kept readable on one report page); all 12 go to the CSV.
FIG_SCENES = ("dorms", "woodward", "union", "pond", "blueturf", "woods")
TINT = np.array([0.94, 0.89, 0.26], np.float32)   # same yellow as "correct shadow" in the other figures


def path(tag):
    return os.path.join(OUTSIDE, f"uncc_{tag}.png")


def fetch(tag, col, row):
    """Download one SIZE x SIZE patch on the photo's own 0.3 m grid (no resampling), unless it is on disk."""
    out = path(tag)
    if os.path.exists(out):
        return
    os.makedirs(OUTSIDE, exist_ok=True)
    minx, maxy = ORIGIN[0] + col * GSD, ORIGIN[1] - row * GSD
    maxx, miny = minx + SIZE * GSD, maxy - SIZE * GSD
    url = (f"{API}/{minx:.1f},{miny:.1f},{maxx:.1f},{maxy:.1f}/{SIZE}x{SIZE}.png?collection=naip&item={ITEM}"
           "&assets=image&asset_bidx=image%7C1,2,3&coord_crs=epsg:26917&dst_crs=epsg:26917")
    for attempt in range(4):
        try:
            data = urllib.request.urlopen(url, timeout=90).read()
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(5 * 2 ** attempt)
    tmp = out + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    with Image.open(tmp) as im:
        im.convert("RGB").save(out)                # drop the alpha band
    os.remove(tmp)


def load(tag):
    return np.array(Image.open(path(tag)).convert("RGB"))


def tint(img, mask):
    """Photo (dimmed) with the pixels a model calls shadow in yellow."""
    out = img.astype(np.float32) / 255 * 0.6
    out[mask] = 0.35 * img[mask].astype(np.float32) / 255 + 0.65 * TINT
    return out


def slug(name):
    """Short file-name tag for a model, e.g. "Neural network" -> "neural"."""
    return name.split()[0].lower().replace("-", "")


def export_site(panels, best):
    """Images and numbers for the website's outside-photo viewer (docs/assets/outside/)."""
    os.makedirs(SITE, exist_ok=True)
    jpg = lambda a, name: Image.fromarray(a).save(os.path.join(SITE, name), quality=88)
    scenes = []
    for (tag, label, hard, _), (_, _, img, masks, fixed) in zip(SCENES, panels):
        jpg(img, f"{tag}_photo.jpg"); jpg(fixed, f"{tag}_removed.jpg")
        for m in MODELS:
            jpg((tint(img, masks[m]) * 255).astype(np.uint8), f"{tag}_{slug(m)}.jpg")
        scenes.append({"tag": tag, "label": label, "hard": hard,
                       "pct": {m: round(100 * float(masks[m].mean()), 2) for m in MODELS},
                       "slug": {m: slug(m) for m in MODELS}})
    data = {"date": "22 June 2025", "gsd": GSD, "item": ITEM, "removalModel": best, "scenes": scenes}
    with open(os.path.join(SITE, "outside.js"), "w", encoding="utf8") as f:
        f.write("window.OUTSIDE = " + json.dumps(data) + ";\n")


def main():
    for tag, _, _, (col, row) in SCENES:
        fetch(tag, col, row)
    saved = joblib.load(os.path.join(RESULTS, "detectors.joblib"))
    configs, sel_key, best = saved["configs"], saved["sel_key"], saved["best"]

    rows, panels = [], []
    for tag, label, hard, _ in SCENES:
        img = load(tag)
        masks = {}
        for m in MODELS:
            det, post = configs[sel_key[m]]
            masks[m] = post_fn(post)(det.predict_image(img)).astype(bool)
        fixed, _ = removal.remove_shadows(img, masks[best])
        for m in MODELS:
            rows.append({"scene": tag, "model": m, "shadow_pct": 100 * masks[m].mean(),
                         **{f"agree_{o}": 100 * (masks[m] == masks[o]).mean() for o in MODELS}})
        panels.append((label, hard, img, masks, fixed))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, "outside_photos.csv"), index=False, float_format="%.2f")

    fig_panels = [p for (tag, *_), p in zip(SCENES, panels) if tag in FIG_SCENES]
    cols = ["Photo"] + MODELS + [f"Shadows removed\n({best})"]
    fig, axes = plt.subplots(len(fig_panels), len(cols), figsize=(2.25 * len(cols), 2.25 * len(fig_panels) + 0.65), layout="constrained")
    for r, (label, hard, img, masks, fixed) in enumerate(fig_panels):
        ims = [img] + [tint(img, masks[m]) for m in MODELS] + [fixed]
        for c, im in enumerate(ims):
            ax = axes[r, c]
            ax.imshow(im); ax.set_xticks([]); ax.set_yticks([])
            if r == 0:
                ax.set_title(cols[c], fontsize=11)
            if 1 <= c <= len(MODELS):
                ax.set_xlabel(f"{100 * masks[MODELS[c - 1]].mean():.0f}% marked", fontsize=10)
        axes[r, 0].set_ylabel(f"{label}\n({hard})", fontsize=11)
    fig.suptitle(f"Photos the models never saw: UNC Charlotte campus (NAIP, 22 June 2025, 0.3 m/pixel)\n"
                 f"Showing {len(fig_panels)} of {len(SCENES)} scenes (all {len(SCENES)} in site viewer and CSV). "
                 "Yellow = pixels called shadow; no mask exists, so this is a visual check.", fontsize=12)
    os.makedirs(FIGS, exist_ok=True)
    fig_path = os.path.join(FIGS, "fig18_outside_photos.png")
    fig.savefig(fig_path, dpi=110)
    plt.close(fig)
    print(df.pivot(index="model", columns="scene", values="shadow_pct").round(1).to_string())
    print("wrote figures/fig18_outside_photos.png and results/outside_photos.csv")
    return df


if __name__ == "__main__":
    main()
