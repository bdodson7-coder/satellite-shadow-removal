"""Rebuild every figure and result from scratch (about 45 minutes on a laptop CPU).

    python src/download_data.py   # once: fetch ShadowTransfer (~617 MB) into data/raw/
    python src/run_all.py         # EDA -> tune/train/test -> shadow removal -> outside photos -> report figures
"""
import glob, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import FIGS
import eda, evaluate, outside_photos, removal, replot_report


def main():
    t0 = time.time()
    for f in glob.glob(os.path.join(FIGS, "fig*.png")):     # no stale figures from older runs
        os.remove(f)
    print("== 1/5 Exploratory data analysis", flush=True)
    eda.main()
    print("== 2/5 Tune on validation, train, score on test", flush=True)
    out = evaluate.main()
    print("== 3/5 Shadow removal", flush=True)
    removal.main()       # uses the compared model with the best *validation* F1 (no peeking at test)
    print("== 4/5 Photos from outside the dataset (UNC Charlotte)", flush=True)
    outside_photos.main()   # downloads 12 small NAIP patches once into data/outside/
    print("== 5/5 Report figures (figures/report/)", flush=True)
    replot_report.main()
    print(f"done in {(time.time() - t0) / 60:.1f} min; see figures/ and results/", flush=True)
    return out


if __name__ == "__main__":
    main()
