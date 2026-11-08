"""One PCA row per runaway record -- PNG + EMF, mirroring tsne_row_house_style/.

Everything matches the delivered t-SNE row that this replaces:
  * same four groups (other / target) x (predicted normal / fault), same palette;
  * same three selected windows (^ * o) and selection rule;
  * ONE projection for all eight figures (the t-SNE rows also shared one embedding,
    computed once on the whole pool) -- here a single PCA-2 per space, fitted on all
    232,876 windows;
  * 600 dpi PNG + EMF (via Inkscape), one file per runaway record.

The third panel is the reconstruction error |x_hat - x| (the quantity the alarm score
is built on) instead of the signed residual that the old "Output t-SNE" panel plotted.

Writes to tsne_truth_replot/pca_row_house_style/ (never over the delivered figures).

Run:  D:/ProgramData/anaconda3/python.exe build_pca_rows_all.py
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, r"C:\Users\xiaoyukang\.agents\skills\rdbu-bold-panels\assets")
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from figure_style import (
    apply_style, dump_json, footnote, panel_title, style_axes, write_readme,
)

HERE = Path(__file__).resolve().parent
REPO = next(p for p in [HERE, *HERE.parents] if (p / "无监督学习热失控数据").is_dir())

FEAT = HERE / "pca_4groups" / "features_s4.npz"
OUT = HERE / "pca_row_house_style"
XLSX = (REPO / "完整ae代码打包" / "论文" / "论文成稿"
        / "outputs_0728_201150_all_temp_p9999_0814_172807"
        / ("predicted_tsne_with_samples_test_0_初始1C充放电-0kg预紧力-1度线性加热终止温度400"
           "_0_初始1C充放电-0kg预紧力-1度线性加热终止温度400_合并_data.xlsx"))
FAULT_DIR = REPO / "无监督学习热失控数据"
SEQ = 16
SPACES = ("input", "latent", "abserr")
TITLES = {"input": "Input space", "latent": r"Latent $\mu$",
          "abserr": r"Reconstruction error $|\hat{x}-x|$"}
PALETTE4 = {"other_normal": "#AACFD3", "other_fault": "#D08C8B",
            "target_normal": "#42949E", "target_fault": "#B64342"}
SIZES = {"other_normal": (1.1, 0.30), "other_fault": (1.3, 0.40),
         "target_normal": (4.0, 0.90), "target_fault": (4.6, 0.92)}
INKSCAPE = r"E:\Inkscape\bin\inkscape.exe"


def safe(name: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", name)[:48].strip("_")


def flatten_svg_rasters(svg_path: Path) -> int:
    """Composite every embedded RGBA bitmap onto white, in place, before EMF conversion.

    EMF has no alpha channel.  The scatter is saved with ``rasterized=True`` and a
    per-artist ``alpha``, so matplotlib writes it into the SVG as a transparent-background
    RGBA PNG.  Inkscape turns that into a 32bpp DIB, and because EMF/GDI drops the alpha
    byte the transparent pixels keep their RGB -- which matplotlib leaves at (0,0,0) --
    so PowerPoint and Word paint the whole scatter layer solid black.

    Flattening the alpha here bakes in the white page underneath, so the bitmap arrives
    opaque and the semi-transparent dots keep the colour they have on screen.
    ``--export-background=white`` does NOT help: that only sets the page background.
    """
    import base64
    import io
    import re as _re

    from PIL import Image

    text = svg_path.read_text(encoding="utf-8")
    n = 0

    def _flatten(match):
        nonlocal n
        try:
            im = Image.open(io.BytesIO(base64.b64decode("".join(match.group(1).split()))))
        except Exception:
            return match.group(0)
        if im.mode not in ("RGBA", "LA", "PA", "P"):
            return match.group(0)
        im = im.convert("RGBA")
        canvas = Image.new("RGBA", im.size, (255, 255, 255, 255))
        canvas = Image.alpha_composite(canvas, im)
        buf = io.BytesIO()
        canvas.convert("RGB").save(buf, format="PNG")
        n += 1
        return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    text = _re.sub(r'data:image/png;base64,([A-Za-z0-9+/=\s]+?)(?=["\'])', _flatten, text)
    svg_path.write_text(text, encoding="utf-8")
    return n


def render(path_png: Path, coords: dict, groups: dict, picks: dict) -> None:
    apply_style(font_size=10)
    fig = plt.figure(figsize=(7.2, 3.15), facecolor="white")
    lefts = (0.085, 0.397, 0.709)
    width, bottom, height = 0.262, 0.225, 0.62
    for k, (key, left) in enumerate(zip(SPACES, lefts)):
        ax = fig.add_axes([left, bottom, width, height])
        P = coords[key]
        for name in ("other_normal", "other_fault", "target_normal", "target_fault"):
            m = groups[name]
            s, a = SIZES[name]
            ax.scatter(P[m, 0], P[m, 1], s=s, c=PALETTE4[name], alpha=a,
                       edgecolors="none", rasterized=True, zorder=2)
        for marker, j in picks.items():
            ax.scatter(P[j, 0], P[j, 1], marker=marker, s=34, c="black",
                       linewidths=0.4, zorder=6)
        style_axes(ax)
        if k:
            ax.tick_params(labelleft=False)
        panel_title(ax, TITLES[key], pad=6, size=10)
        ax.set_xlabel("PC 1", labelpad=2)
        if k == 0:
            ax.set_ylabel("PC 2")

    fig.legend(handles=[
        plt.Line2D([], [], marker="o", ls="none", ms=7.5, mec="none", mfc=PALETTE4["other_normal"]),
        plt.Line2D([], [], marker="o", ls="none", ms=7.5, mec="none", mfc=PALETTE4["other_fault"]),
        plt.Line2D([], [], marker="o", ls="none", ms=8.5, mec="none", mfc=PALETTE4["target_normal"]),
        plt.Line2D([], [], marker="o", ls="none", ms=8.5, mec="none", mfc=PALETTE4["target_fault"]),
        (plt.Line2D([], [], marker="^", ls="none", ms=6.5, mfc="black", mec="black"),
         plt.Line2D([], [], marker="*", ls="none", ms=7.5, mfc="black", mec="black"),
         plt.Line2D([], [], marker="o", ls="none", ms=6.5, mfc="black", mec="black")),
    ], labels=["other · normal", "other · fault", "target · normal", "target · fault",
               "selected windows (^ * o)"],
        loc="upper center", ncol=5, frameon=False, fontsize=7.4,
        bbox_to_anchor=(0.5, 0.985), handletextpad=0.4, columnspacing=0.9,
        borderaxespad=0.0, handlelength=3.0,
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.25)})

    footnote(fig, "PCA (PC1-PC2) of the same three spaces; same grouping and markers as the "
                  "t-SNE row; record side = truth, target split = alarm threshold.",
             y=0.07, width=150, size=7.0)

    path_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path_png, dpi=600, facecolor="white")
    with tempfile.TemporaryDirectory(prefix="pcarow_") as tmp:
        svg = Path(tmp) / (path_png.stem + ".svg")
        fig.savefig(svg, format="svg", dpi=600, facecolor="white")
        n_flat = flatten_svg_rasters(svg)
        if n_flat:
            print(f"    flattened {n_flat} raster(s) onto white for EMF")
        subprocess.run([INKSCAPE, str(svg), "--export-background=white",
                        "--export-background-opacity=1",
                        "--export-filename=" + str(path_png.with_suffix(".emf"))],
                       check=False)
    plt.close(fig)


def main() -> int:
    z = np.load(FEAT, allow_pickle=True)
    n_blocks = 0
    while f"input_{n_blocks}" in z:
        n_blocks += 1
    feats = {k: np.vstack([z[f"{k}_{i}"] for i in range(n_blocks)]) for k in SPACES}
    fids, wins = z["fids"], z["wins"]

    src = pd.read_excel(XLSX, engine="openpyxl",
                        usecols=["anomaly_score", "is_abnormal_pred", "file_name"])
    src["stem"] = src["file_name"].astype(str).str.replace(r"\.xlsx$", "", regex=True)
    src["pos"] = src.groupby("stem", sort=False).cumcount()
    lookup = {stem: (g["is_abnormal_pred"].to_numpy(int), g["anomaly_score"].to_numpy(float))
              for stem, g in src.groupby("stem", sort=False)}

    from glob import glob

    def _files(root: str) -> list[str]:
        pattern = str(Path(root) / "**" / "合并结果" / "*.xlsx")
        return sorted(f for f in glob(pattern, recursive=True)
                      if not Path(f).name.startswith("~$"))

    paths = _files(str(REPO / "无监督学习正常充放电数据")) + _files(str(REPO / "无监督学习热失控数据"))
    KEYS = [f"{Path(p).parent.parent.name}_{Path(p).stem}" for p in paths]
    RECORD = [Path(p).parent.parent.name for p in paths]
    print(f"{len(paths)} records, first key: {KEYS[0][:40]}")

    pred = np.full(len(fids), -1, int)
    score = np.full(len(fids), np.nan)
    for idx, key in enumerate(KEYS):
        entry = lookup.get(key)
        if entry is None:
            continue
        lab, sc = entry
        sel = np.flatnonzero(fids == idx)
        pos = wins[sel] // 4
        ok = pos < len(lab)
        pred[sel[ok]] = lab[pos[ok]]
        score[sel[ok]] = sc[pos[ok]]
    keep = pred >= 0
    print(f"windows {keep.sum():,} / {len(fids):,}")

    coords = {}
    for key in SPACES:
        X = feats[key][keep].astype(np.float32, copy=False)
        scaler = StandardScaler().fit(X[::5])
        Z = np.clip(scaler.transform(X), -5.0, 5.0).astype(np.float32, copy=False)
        pca = PCA(2, svd_solver="randomized", random_state=0).fit(Z)
        coords[key] = pca.transform(Z)
        del Z
        print(f"{key:9s} PC1+PC2 = {sum(pca.explained_variance_ratio_):.2f}")

    fids_k, wins_k = fids[keep], wins[keep]
    pred_k, sc_k = pred[keep], score[keep]
    nsamp_by_fid = np.zeros(len(KEYS), int)
    for i in range(len(KEYS)):
        m = fids == i
        if m.any():
            nsamp_by_fid[i] = int(wins[m].max()) + SEQ
    nsamp_k = nsamp_by_fid[fids_k]
    fault_prefixes = ("0%", "10次", "3C充电", "3C持续", "初始状态")
    is_fault_record = np.array([r.startswith(fault_prefixes) for r in RECORD])
    record_fault = is_fault_record[fids_k]

    audit = []
    for idx, (key, record) in enumerate(zip(KEYS, RECORD)):
        if not record.startswith(fault_prefixes):
            continue
        tgt = fids_k == idx
        if tgt.sum() == 0:
            continue
        groups = {
            "other_normal": (~tgt) & ~record_fault,
            "other_fault": (~tgt) & record_fault,
            "target_normal": tgt & (pred_k == 0),
            "target_fault": tgt & (pred_k == 1),
        }
        idxs = np.flatnonzero(tgt)
        tn = idxs[pred_k[idxs] == 0]
        tf = idxs[pred_k[idxs] == 1]
        picks = {}
        if len(tn):
            picks["^"] = int(tn[np.argmin(np.abs(sc_k[tn] - np.median(sc_k[tn])))])
        if len(tf):
            picks["*"] = int(tf[np.argmin(sc_k[tf])])
            picks["o"] = int(tf[np.argmax(sc_k[tf])])
        name = f"pca_row_{safe(key)}"
        render(OUT / f"{name}.png", coords, groups, picks)
        audit.append({"target": key, "file": name,
                      "counts": {k: int(v.sum()) for k, v in groups.items()},
                      "picks": picks})
        print(f"[ok] {name}  target {int(tgt.sum()):,} windows "
              f"(fault {int(tf.size):,} / normal {int(tn.size):,})")

    dump_json(OUT, "_audit.json", {"n_windows": int(keep.sum()), "records": audit,
                                   "source_labels": str(XLSX),
                                   "projection": "single PCA-2 per space, fitted once on all windows"})
    write_readme(OUT, "8 条热失控记录的 PCA 行（PNG + EMF）", [
        "## 和 tsne_row_house_style/ 的对应关系\n"
        "- 同样四组：other·normal / other·fault / target·normal / target·fault，"
        "同样三个黑标（^ * o）。\n"
        "- **记录侧（other / target）用真值**：28 条正常记录 = other·normal，"
        "其余 7 条热失控记录整条 = other·fault。\n"
        "- **目标记录内部按报警阈值切**：`target·normal` = 阈值前（score ≤ τ，模型未报警）"
        "的窗口，`target·fault` = 越过阈值之后的窗口。这就是\"热失控数据阈值前用另一种颜色\"。"
        "τ = 14.3889（validation 正常分数 P99.99），并沿用连续 5 窗口规则。\n"
        "- 8 条热失控记录各一张，命名 `pca_row_<记录名>.png/.emf`；每张都同时有"
        "阈值前（深青）和阈值后（深红）两段。",
        "## 三处不同\n"
        "1. 降维：t-SNE → PCA（三格同一变换，坐标可比）。\n"
        "2. 第三格：带符号残差 x̂−x → **重构误差 |x̂−x|**（异常分数的依据）。\n"
        "3. 窗口：全部 232,876 个（seq=16, stride=4），与原导出行数 1:1。",
        "## 注意\n"
        "- 记录侧是真值，目标内部是模型阈值，两者语义不同，图注已写明；"
        "checkpoint 被标为仅供诊断（数据泄漏）。\n"
        "- EMF 由 Inkscape 从 600 dpi SVG 转换，点图层为栅格。",
    ])
    print("done ->", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
