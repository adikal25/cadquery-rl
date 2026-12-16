"""Draw the figures of the final report from the saved run artifacts.

From the repository root, with the dataset splits in ``data/splits``:

    uv run --with matplotlib python reports/latex/make_figures.py

``--dev-split`` points at ``dev.jsonl`` when it lives elsewhere. No model is called. The gallery
re-executes a few saved programs in the sandbox to recover their meshes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
OUT = ROOT / "reports/figures"

INK, MUTED, GRID = "#1f1f1e", "#6b6a66", "#e4e3de"
SFT, DPO, GRPO = "#8a8984", "#eb6834", "#2a78d6"
PASS_IOU, STRICT_IOU = 0.70, 0.90

EVALS = {
    "SFT": RUNS / "eval/dpo_run1b_dev_full/sft.jsonl",
    "DPO step 10": RUNS / "eval/dpo_run1b_dev_full/dpo_step10.jsonl",
    "DPO step 20": RUNS / "eval/dpo_run1b_dev_full/dpo_step20.jsonl",
    "DPO step 30": RUNS / "eval/dpo_run1b_dev_full/dpo_step30.jsonl",
    "DPO step 38": RUNS / "eval/dpo_run1b_dev_full/dpo_step38.jsonl",
    "GRPO step 20": RUNS / "eval/grpo_dev_full/step20.jsonl",
    "GRPO step 30": RUNS / "eval/grpo_dev_full/step30.jsonl",
}

# (row id, caption, camera azimuth): three fixes and one regression.
GALLERY = [
    ("00545847", "(a) inner loop", -60),
    ("00056582", "(b) five profiles", -60),
    ("00109815", "(c) part offsets", -60),
    ("00875937", "(d) regression", -15),
]


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def by_id(path: Path) -> dict[str, dict]:
    return {r["row_id"]: r for r in read_jsonl(path)}


def style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "Times"], "mathtext.fontset": "stix",
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.titlelocation": "left", "legend.frameon": False, "legend.fontsize": 8, "pdf.fonttype": 42,
    })


def smooth(y: np.ndarray, k: int = 5) -> np.ndarray:
    """Centred moving average with a window that shrinks at the ends."""
    h = k // 2
    return np.array([y[max(0, i - h) : i + h + 1].mean() for i in range(len(y))])


def training_figure() -> None:
    # A resumed DPO run logs the repeated steps twice; keep the rows of the run that continued.
    dpo = {m["step"]: m for m in read_jsonl(RUNS / "dpo_tinker/run1b/metrics.jsonl")}
    grpo = read_jsonl(RUNS / "grpo_tinker/run1/metrics.jsonl")
    ds, gs = np.array(sorted(dpo)) + 1, np.array([m["step"] for m in grpo]) + 1

    def d(key: str) -> np.ndarray:
        return np.array([dpo[s][key] for s in sorted(dpo)])

    def g(key: str) -> np.ndarray:
        return np.array([m[key] for m in grpo])

    fig, ax = plt.subplots(2, 3, figsize=(6.5, 3.75))
    a = ax[0]
    a[0].plot(ds, d("dpo_loss"), color=DPO, lw=1.6)
    a[0].axhline(np.log(2), color=MUTED, lw=0.8, ls=(0, (4, 3)))
    a[0].text(38, np.log(2) + 0.004, "ln 2", ha="right", va="bottom", fontsize=7.5, color=MUTED)
    a[0].set(title="DPO: loss", ylim=(0.54, 0.72))
    a[1].plot(ds, d("accuracy") * 100, color=DPO, lw=1.6)
    a[1].set(title="DPO: pairs ranked correctly (%)", ylim=(35, 104))
    a[2].plot(ds, d("chosen_drift"), color=DPO, lw=1.6)
    a[2].plot(ds, d("rejected_drift"), color=DPO, lw=1.6, ls=(0, (3, 1.5)))
    a[2].text(38, 0.75, "chosen", ha="right", fontsize=8)
    a[2].text(5, -1.55, "rejected", fontsize=8)
    a[2].set(title="DPO: log-prob. change (nats)", ylim=(-2.9, 1.3))
    b = ax[1]
    for axis, key, title, lim in (
        (b[0], "rollout/pass_rate", "GRPO: sampled pass rate (%)", (70, 102)),
        (b[1], "rollout/zero_var_group_frac", "GRPO: groups with no signal (%)", (0, 72)),
        (b[2], "rollout/mean_group_reward_std", "GRPO: reward s.d. within group", (0, 0.24)),
    ):
        y = g(key) * (1 if "std" in key else 100)
        axis.plot(gs, y, color=GRPO, lw=0.8, alpha=0.35)
        axis.plot(gs, smooth(y), color=GRPO, lw=1.8)
        axis.axvline(20, color=MUTED, lw=0.8, ls=(0, (4, 3)))
        axis.set(title=title, ylim=lim)
    for axis in ax.flat:
        axis.set_xlabel("update")
        axis.set_xlim(0, 39)
        axis.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.2, h_pad=1.0)
    fig.savefig(OUT / "training.pdf")


def passes(rows: dict[str, dict], ids: list[str], threshold: float) -> np.ndarray:
    return np.array([rows[i]["valid"] and rows[i]["iou"] >= threshold for i in ids], dtype=float)


def effects_figure() -> None:
    """Paired gain over SFT for every evaluated checkpoint (bootstrap as in the notebook)."""
    evals = {k: by_id(p) for k, p in EVALS.items()}
    ids = sorted(evals["SFT"])
    names = [n for n in EVALS if n != "SFT"]
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.05), sharey=True, sharex=True)
    for ax, t, title in zip(axes, (PASS_IOU, STRICT_IOU), ("Pass (IoU ≥ 0.70)", "Strict pass (IoU ≥ 0.90)"), strict=True):
        for y, n in enumerate(names):
            diff = passes(evals[n], ids, t) - passes(evals["SFT"], ids, t)
            idx = np.random.default_rng(0).integers(0, len(diff), size=(10_000, len(diff)))
            lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5]) * 100
            m = diff.mean() * 100
            c = GRPO if n.startswith("GRPO") else DPO
            ax.plot([lo, hi], [y, y], color=c, lw=2, solid_capstyle="round")
            ax.plot(m, y, "o", color=c, ms=6, mec="white", mew=1)
            ax.text(6.7, y, (f"{m:+.1f}" if m else "0.0").replace("-", "−"), va="center", ha="right", fontsize=8)
            print(f"{title} {n}: {m:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set(title=title, xlim=(-1.3, 6.8), ylim=(len(names) - 0.5, -0.5), xticks=range(-1, 6), xlabel="gain over SFT (percentage points)")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(names)), names, color=INK)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(OUT / "effects.pdf")


def render(meshes: list, lo: np.ndarray, hi: np.ndarray, color: str, view: tuple[float, float], px: int = 700) -> np.ndarray:
    """Orthographic z-buffer render with flat shading and outlines, framed on the box lo..hi."""
    az, el = np.radians(view)
    fwd = -np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.array([-np.sin(az), np.cos(az), 0.0])
    up = np.cross(right, fwd)
    basis = np.stack([right, up, -fwd])
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]) @ basis.T
    cmin, cmax = corners.min(0), corners.max(0)
    scale = px * 0.94 / max(cmax[0] - cmin[0], cmax[1] - cmin[1])
    centre = (cmin + cmax) / 2
    depth = np.full((px, px), -np.inf)
    normal = np.zeros((px, px, 3))
    for v, t in meshes:
        p = (np.asarray(v) @ basis.T - centre) * scale
        p[:, 0], p[:, 1] = p[:, 0] + px / 2, px / 2 - p[:, 1]
        for tri in np.asarray(t):
            a, b, c = p[tri]
            w = np.asarray(v)[tri]
            n = np.cross(w[1] - w[0], w[2] - w[0])
            ln = np.linalg.norm(n)
            area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if ln == 0 or abs(area) < 1e-9:
                continue
            x0, y0 = np.maximum(np.floor(np.min([a, b, c], 0)[:2]).astype(int), 0)
            x1, y1 = np.minimum(np.ceil(np.max([a, b, c], 0)[:2]).astype(int) + 1, px)
            if x0 >= x1 or y0 >= y1:
                continue
            xx, yy = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
            u = ((b[0] - xx) * (c[1] - yy) - (b[1] - yy) * (c[0] - xx)) / area
            s = ((c[0] - xx) * (a[1] - yy) - (c[1] - yy) * (a[0] - xx)) / area
            r = 1 - u - s
            z = u * a[2] + s * b[2] + r * c[2]
            win = (slice(y0, y1), slice(x0, x1))
            hit = (u >= -1e-6) & (s >= -1e-6) & (r >= -1e-6) & (z > depth[win])
            depth[win][hit] = z[hit]
            normal[win][hit] = n / ln
    mask = np.isfinite(depth)
    light = np.array([0.35, -0.25, 0.9])
    shade = 0.50 + 0.50 * np.clip(normal @ (light / np.linalg.norm(light)), 0, 1)
    base = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)]) / 255
    img = np.ones((px, px, 4))
    img[..., 3] = mask
    img[..., :3] = np.where(mask[..., None], base * shade[..., None] + (1 - shade[..., None]) * 0.12, 1)
    edge = np.zeros_like(mask)
    for axis in (0, 1):
        for step in (1, -1):
            edge |= (np.roll(mask, step, axis) != mask) | ((np.roll(normal, step, axis) * normal).sum(-1) < 0.9) & mask
    edge |= np.roll(edge, 1, 0) | np.roll(edge, 1, 1)
    img[edge] = [0.12, 0.12, 0.12, 1]
    return img


def gallery_figure(dev_split: Path) -> None:
    from cadrl.program import extract_program
    from cadrl.sandbox import run_program

    dev, sft, grpo = by_id(dev_split), by_id(EVALS["SFT"]), by_id(EVALS["GRPO step 20"])
    fig, axes = plt.subplots(3, len(GALLERY), figsize=(6.5, 3.0))
    for col, (rid, caption, azimuth) in enumerate(GALLERY):
        programs = (dev[rid]["answer"], extract_program(sft[rid]["text"]), extract_program(grpo[rid]["text"]))
        runs = [run_program(p) for p in programs]
        boxes = np.array([r.bbox for r in runs])
        lo, hi = boxes[:, :3].min(0), boxes[:, 3:].max(0)
        for row, (r, c) in enumerate(zip(runs, ("#c9c7bf", "#b5b3ab", "#7fb0ea"), strict=True)):
            ax = axes[row, col]
            ax.imshow(render(r.meshes, lo, hi, c, (azimuth, 42)), interpolation="antialiased")
            ax.axis("off")
            ax.set_ylim(570, 130)  # the parts are wide and flat; crop the empty bands
            if row:
                iou = (sft, grpo)[row - 1][rid]["iou"]
                ax.text(0.5, -0.02, f"IoU {iou:.2f} {'pass' if iou >= PASS_IOU else 'fail'}", transform=ax.transAxes, ha="center", va="top", fontsize=8)
        axes[0, col].set_title(caption, loc="center")
    for row, name in enumerate(("Reference", "SFT", "GRPO")):
        axes[row, 0].text(-0.12, 0.5, name, transform=axes[row, 0].transAxes, rotation=90, va="center", ha="center", fontsize=9)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.93, bottom=0.07, wspace=0.06, hspace=0.16)
    fig.savefig(OUT / "gallery.pdf", dpi=300)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev-split", type=Path, default=ROOT / "data/splits/dev.jsonl")
    args = ap.parse_args()
    style()
    training_figure()
    effects_figure()
    gallery_figure(args.dev_split)


if __name__ == "__main__":
    main()
