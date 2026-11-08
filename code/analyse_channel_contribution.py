"""Pooled diagnostics for the per-channel contribution of the anomaly score.

The AUTHORITATIVE per-channel numbers printed on panel (h) are produced by
``composite_panels._channel_contribution`` and written next to the composite as
``fused_latent_composite_channel_contribution.csv``:

    share  = mean share within the last 20 % of each fault record, averaged over the 8
             experiments. The score is the arithmetic mean of the four channel ratios,
             so one window's shares sum to 1 and the four printed values sum to 100 %.
    end/base = pooled median end-of-record / start-of-record rise, in multiples of the
             channel's own baseline (amplitude, not contribution).

This script does not recompute those two; it reads them and adds pooled diagnostics
that answer the adjacent questions

* how heavy-tailed each channel's ratio is (mean vs median ratio) -- the arithmetic
  mean in the score is dominated by a handful of extreme windows;
* what the share looks like among the top 10 % of fault windows by score, i.e. the
  windows the model actually acts on.

Usage: ``python analyse_channel_contribution.py [--scope all|test]``
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import latent_common as lc

HERE = Path(__file__).resolve().parent
CACHE = HERE.parent / "replotted_figures" / "_aligned_cache" / "windows_with_contrib.csv"
OUT = HERE.parent / "replotted_figures" / "fused_latent_composite"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scope", choices=["all", "test"], default="all")
    args = ap.parse_args()
    stem = ("fused_latent_composite" if args.scope == "all"
            else "fused_latent_composite_test_scope")

    canonical = OUT / f"{stem}_channel_contribution.csv"
    tab = pd.read_csv(canonical)
    order = list(tab["channel"])

    head = pd.read_csv(CACHE, nrows=0)
    contrib = [c for c in head.columns if c.startswith(lc.CONTRIB_PREFIX)]
    groups = lc.feature_groups(contrib)
    cols = ["file_name", "window_true_label", "score"] + contrib
    d = pd.read_csv(CACHE, usecols=cols)
    fault_files = d.loc[d["window_true_label"] == 1, "file_name"].unique()
    f = d[d["file_name"].isin(fault_files)].copy()
    grouped, _ = lc.group_features(f, groups)
    for label in grouped.columns:
        f[label] = grouped[label]
    families = [c for c in grouped.columns]
    ratio = f[families].to_numpy(float)
    total = np.nansum(ratio, axis=1, keepdims=True)
    share = np.divide(ratio, total, out=np.full_like(ratio, np.nan), where=total > 0)

    top = (f["score"] >= f["score"].quantile(0.90)).to_numpy()
    rows = []
    for i, fam in enumerate(families):
        lab = lc.short_channel(fam)
        if lab not in order:
            continue
        rows.append({
            "channel": lab,
            "mean_ratio": float(np.nanmean(ratio[:, i])),
            "median_ratio": float(np.nanmedian(ratio[:, i])),
            "mean_share_all_pct": 100.0 * float(np.nanmean(share[:, i])),
            "mean_share_top10pct_pct": 100.0 * float(np.nanmean(share[top, i])),
        })
    extra = pd.DataFrame(rows)
    merged = tab.merge(extra, on="channel", how="left")
    merged = merged.set_index("channel").loc[[c for c in order if c in set(merged["channel"])]]
    merged = merged.reset_index()

    from sklearn.metrics import roc_auc_score

    grouped_all, _ = lc.group_features(d, groups)
    for lab in grouped_all.columns:
        d[lab] = grouped_all[lab]
    r_all = d[families].to_numpy(float)
    y_all = d["window_true_label"].to_numpy(int)
    auc_full = float(roc_auc_score(y_all, np.nanmean(r_all, axis=1)))
    auc_saved = float(roc_auc_score(y_all, d["score"].to_numpy(float)))
    loo = {}
    for i, fam in enumerate(families):
        keep = [j for j in range(len(families)) if j != i]
        loo[lc.short_channel(fam)] = float(
            roc_auc_score(y_all, np.nanmean(r_all[:, keep], axis=1)))
    print(f"\nleave-one-channel-out AUC (all {len(d):,} windows, in-sample):")
    print(f"  four channels, recomputed      {auc_full:.4f}")
    print(f"  four channels, saved score     {auc_saved:.4f}")
    for lab, v in sorted(loo.items(), key=lambda kv: kv[1]):
        print(f"  without {lab:10s}            {v:.4f}   (drop {auc_full - v:+.4f})")
    pd.DataFrame([{"variant": "four_channels_recomputed", "auc": auc_full},
                  {"variant": "four_channels_saved_score", "auc": auc_saved}]
                 + [{"variant": f"without_{k}", "auc": v} for k, v in loo.items()]
                 ).to_csv(OUT / f"{stem}_channel_leave_one_out_auc.csv", index=False,
                          encoding="utf-8-sig")

    with pd.option_context("display.width", 220, "display.max_columns", 40):
        print(merged[["channel", "share_last20pct", "end_base_x", "median_ratio",
                      "mean_ratio", "mean_share_all_pct",
                      "mean_share_top10pct_pct"]].to_string(
            index=False, float_format=lambda v: f"{v:,.2f}"))
    print(f"\nmean_ratio is arithmetic-mean heavy-tailed: median/mean = "
          f"{(merged['median_ratio'] / merged['mean_ratio']).round(4).tolist()}")
    print(f"fault windows: {len(f):,}   top-10% windows: {int(top.sum()):,}")
    out = OUT / f"{stem}_channel_contribution_pooled.csv"
    merged.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[pooled diagnostics] {out}")


if __name__ == "__main__":
    main()
