"""Draw every figure from results/bench_*.json, plus the pattern images and the video."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import gray_scott as gs

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
CPU, GPU = "#257de0", "#f47230"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": SOFT,
                     "xtick.color": SOFT, "ytick.color": SOFT, "axes.edgecolor": GRID, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8,
                     "axes.axisbelow": True, "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})
ORDER = ["python", "numpy", "numpy_opt", "numba", "jax_cpu", "numba_par", "numba_flush",
         "cupynumeric", "cupy", "jax_gpu", "cupy_kernel"]
IS_GPU = {"cupy", "cupynumeric", "jax_gpu", "cupy_kernel"}


def load(system):
    p = ROOT / "results" / f"bench_{system}.json"
    return json.loads(p.read_text()) if p.exists() else {}


def results():
    """Windows results, plus the versions that only run on Linux (from WSL2, marked).

    The GPU timings of CuPy and of the CUDA kernel agree on both systems, so the
    Linux-only GPU versions can be shown next to the Windows ones."""
    d, linux = load("windows"), load("wsl")
    for mode in ("scaling", "full"):
        for n, v in linux.get(mode, {}).items():
            if n not in d.setdefault(mode, {}):
                d[mode][n] = dict(v, label=v["label"] + " *")
    return d


def color(name):
    return GPU if name in IS_GPU else CPU


def fmt(ms):
    return f"{ms:,.0f}" if ms >= 100 else f"{ms:.1f}" if ms >= 10 else f"{ms:.2f}" if ms >= .1 else f"{ms:.3f}"


def at_1080(d):
    return {n: next(r for r in v["rows"] if r["shape"][0] == 1080) for n, v in d["scaling"].items()}


def key(ax, **kw):
    for c, l in ((CPU, "CPU"), (GPU, "GPU")):
        ax.plot([], [], "o", color=c, label=l)
    ax.legend(frameon=False, **kw)


def fig_versions(d):
    rows = at_1080(d)
    names = [n for n in ORDER if n in rows][::-1]
    fig, ax = plt.subplots(figsize=(8.6, .42 * len(names) + 1.2))
    for y, n in enumerate(names):
        ms = rows[n]["ms_per_step"]
        ax.plot(ms, y, "o", ms=10, color=color(n))
        ax.annotate(fmt(ms), (ms, y), xytext=(10, 0), textcoords="offset points", va="center")
    ax.set_yticks(range(len(names)), [d["scaling"][n]["label"] for n in names], color=INK)
    ax.set_xscale("log")
    ax.set_xlim(right=8000)
    ax.set_xlabel("ms per step, 1080 x 1920 grid (log scale, lower is better)")
    ax.grid(axis="y", visible=False)
    key(ax, loc="lower right")
    return fig


def fig_sizes(d):
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ends = []
    for n in ("numpy", "numpy_opt", "numba_flush", "jax_cpu", "cupy", "cupynumeric", "jax_gpu", "cupy_kernel"):
        if n not in d["scaling"]:
            continue
        r = d["scaling"][n]["rows"]
        x = [a["shape"][0] * a["shape"][1] for a in r]
        y = [a["ms_per_step"] for a in r]
        ax.plot(x, y, "-o", lw=2, ms=6, color=color(n))
        ends.append([np.log10(y[-1]), x[-1], y[-1], d["scaling"][n]["label"]])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ends.sort()
    lo, hi = np.log10(ax.get_ylim())
    gap, pos = (hi - lo) * .055, -9e9
    for e in ends:                                  # keep labels apart, with a thin leader line
        pos = max(e[0], pos + gap)
        ax.annotate(e[3], (e[1], e[2]), xytext=(e[1] * 1.35, 10 ** pos), va="center", color=INK,
                    arrowprops=dict(arrowstyle="-", color=SOFT, lw=.7, shrinkA=2, shrinkB=5))
    ax.set_xticks([gs_[0] * gs_[1] for gs_ in ((270, 480), (540, 960), (1080, 1920), (2160, 3840))],
                  ["270x480", "540x960", "1080x1920", "2160x3840"])
    ax.minorticks_off()
    ax.set_xlabel("grid size")
    ax.set_ylabel("ms per step (log scale)")
    key(ax, loc="upper left")
    return fig


def fig_threads(d):
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    for n, c in (("numba_par", CPU), ("numba_flush", "#00b894")):
        r = d["threads"][n]["rows"]
        x, y = [a["threads"] for a in r], [r[0]["ms_per_step"] / a["ms_per_step"] for a in r]
        ax.plot(x, y, "-o", lw=2, ms=6, color=c, label=d["threads"][n]["label"])
        ax.annotate(f"{y[-1]:.1f}x", (x[-1], y[-1]), xytext=(9, 0), textcoords="offset points", va="center")
    ax.plot([1, 6], [1, 6], "--", lw=1.5, color=SOFT, label="ideal")
    ax.set_xticks([1, 2, 4, 6, 8, 10, 14, 20])
    ax.set_ylim(0, 6.5)
    ax.set_xlabel("threads")
    ax.set_ylabel("speed-up over 1 thread")
    ax.legend(frameon=False, loc="upper right", ncols=3)
    return fig


def fig_subnormals(d):
    fig, ax = plt.subplots(figsize=(8.6, 3.9))
    for n, c, lab in (("numba", CPU, "Numba (1 thread)"), ("numba_flush", "#00b894", "Numba (1 thread + flush)"),
                      ("jax_cpu", "#f47230", "JAX (CPU)")):
        r = d["subnormals"][n]["rows"]
        ax.plot([a["step"] for a in r], [a["ms_per_step"] for a in r], lw=2, color=c, label=lab)
    ax.set_ylim(0)
    ax.set_xlabel("simulation step")
    ax.set_ylabel("ms per step, 270 x 480")
    ax.legend(frameon=False, loc="upper right")
    return fig


def fig_pattern(backend, steps=(1000, 5000, 10000, 20000)):
    b = gs.make(backend)
    b.load(*gs.init_arrays(270, 480))
    fig, axs = plt.subplots(2, 2, figsize=(8.6, 5.3))
    done = 0
    for ax, s in zip(axs.flat, steps):
        while done < s:
            b.image(10)
            done += 10
        ax.imshow(b.fetch()[1][1:-1, 1:-1], cmap="viridis", vmin=0, vmax=.4)
        ax.set_title(f"step {s:,}", fontsize=11, loc="left")
        ax.axis("off")
    fig.tight_layout()
    return fig


def video(backend, path, nimages=300, dsteps=60):
    import cv2
    imgs = gs.simulate(backend, 540, 960, nimages, dsteps)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (960, 540))
    for im in imgs:
        out.write(cv2.applyColorMap((255 * np.clip(im / .4, 0, 1)).astype(np.uint8), cv2.COLORMAP_VIRIDIS))
    out.release()


def main():
    FIG.mkdir(exist_ok=True)
    d = results()
    fast = next(n for n in ("cupy_kernel", "numba_flush") if gs.available(n)[0])
    for name, fig in dict(versions=fig_versions(d), sizes=fig_sizes(d), threads=fig_threads(d),
                          subnormals=fig_subnormals(d), pattern=fig_pattern(fast)).items():
        fig.savefig(FIG / f"{name}.png")
        plt.close(fig)
    video(fast, ROOT / "results" / "gray_scott.mp4")


if __name__ == "__main__":
    main()
