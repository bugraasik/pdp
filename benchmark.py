"""Benchmarks. Each backend runs alone in its own process, one after the other.

  python benchmark.py scaling [names...]   time per step for several grid sizes
  python benchmark.py full    [names...]   whole simulation: 1080x1920, 100 images x 10 steps
  python benchmark.py threads              Numba speed-up with the number of threads
  python benchmark.py subnormals           CPU step time as the simulation advances (270x480)
  python benchmark.py compile              one-off compilation cost of Numba and JAX

Computation only: no file output, no copy back to the CPU. GPU queues are drained
before the clock stops. Compilation / first call is timed separately.
Results are merged into results/bench_<system>.json.
"""
import json
import platform
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import gray_scott as gs

ROOT = Path(__file__).resolve().parent
SYSTEM = "wsl" if "microsoft" in platform.release().lower() else platform.system().lower()
OUT = ROOT / "results" / f"bench_{SYSTEM}.json"
SIZES = [(270, 480), (540, 960), (1080, 1920), (2160, 3840)]
DSTEPS = 10



def timed(b, dsteps, images=1):
    b.sync()
    t = time.perf_counter()
    for _ in range(images):
        b.image(dsteps)
    b.sync()
    return time.perf_counter() - t


def start_state(shape):
    """State after 100 steps. Every timed run of every backend starts here: the cost of
    a CPU step depends on the field (subnormal numbers), so the field must be the same."""
    b = gs.make("numba_par")
    b.load(*gs.init_arrays(*shape))
    for _ in range(10):
        b.image(DSTEPS)
    return b.fetch()


def measure(b, state):
    """Return (list of seconds per step, seconds of the very first call)."""
    b.load(*state)
    first = timed(b, DSTEPS)                      # includes compilation
    b.load(*state)
    est = timed(b, DSTEPS)
    images = max(1, min(10, round(0.2 / est)))    # 10 to 100 steps per run
    runs = []
    for _ in range(3 if est > 1 else 15):
        b.load(*state)
        runs.append(timed(b, DSTEPS, images) / (images * DSTEPS))
    return runs, first


def scaling(name):
    rows = []
    for shape in SIZES:
        b = gs.make(name)
        if name == "python":                      # seconds per step: three single steps
            if shape[0] > 1080:
                continue
            b.load(*start_state(shape))
            runs, first = [timed(b, 1) for _ in range(3)], None
        else:
            runs, first = measure(b, start_state(shape))
        ms = sorted(1e3 * r for r in runs)
        rows.append(dict(shape=shape, ms_per_step=st.median(ms), ms_min=ms[0], ms_max=ms[-1], first_call_s=first))
        print(f"{name:12s} {shape[0]:5d}x{shape[1]:<5d} {st.median(ms):10.3f} ms/step "
              f"[{ms[0]:.3f} - {ms[-1]:.3f}]", file=sys.stderr, flush=True)
    return dict(label=b.label, rows=rows)


def full(name, nimages=100):
    b = gs.make(name)
    b.load(*gs.init_arrays(32, 32))               # warm up libraries on a tiny grid
    b.image(DSTEPS)
    b.sync()
    b.load(*gs.init_arrays(1080, 1920))
    t = timed(b, DSTEPS, nimages)                 # compilation for this size is included
    V = b.fetch()[1]
    print(f"{name:12s} full simulation {t:8.2f} s", file=sys.stderr, flush=True)
    return dict(label=b.label, seconds=t, steps=nimages * DSTEPS, v_mean=float(V.mean()), v_max=float(V.max()))


def threads(name):
    import numba
    rows, n = [], numba.config.NUMBA_NUM_THREADS
    state = start_state((1080, 1920))
    b = gs.make(name)
    for t in sorted({t for t in (1, 2, 4, 6, 8, 10, 14, n) if t <= n}):
        numba.set_num_threads(t)
        ms = sorted(1e3 * r for r in measure(b, state)[0] + measure(b, state)[0])
        rows.append(dict(threads=t, ms_per_step=st.median(ms), ms_min=ms[0], ms_max=ms[-1]))
        print(f"{name:12s} {t:3d} threads {st.median(ms):8.3f} ms/step", file=sys.stderr, flush=True)
    return dict(label=b.label, rows=rows)


def subnormals(name):
    import numpy as np
    import numba
    tiny = np.finfo(np.float32).tiny
    b = gs.make(name)
    numba.set_num_threads(1)                      # like for like: both Numba versions on 1 thread
    b.load(*gs.init_arrays(270, 480))
    timed(b, DSTEPS)
    b.load(*gs.init_arrays(270, 480))
    rows, step = [], 0
    while step < 6000:
        V = b.fetch()[1]
        n = int(((V > 0) & (V < tiny)).sum())
        ms = 1e3 * timed(b, DSTEPS, 10) / (10 * DSTEPS)
        rows.append(dict(step=step, ms_per_step=ms, subnormal_cells=n))
        step += 10 * DSTEPS
    return dict(label=b.label, rows=rows)


def compile(name):
    b = gs.make(name)
    b.load(*gs.init_arrays(270, 480))
    first = timed(b, DSTEPS)
    return dict(label=b.label, seconds=first - timed(b, DSTEPS))


def main():
    mode, names = sys.argv[1], sys.argv[2:]
    if mode == "_worker":
        print(json.dumps(globals()[names[0]](names[1])))
        return
    if mode == "threads":
        names = names or ["numba_par", "numba_flush"]
    elif mode == "subnormals":
        names = names or ["numba", "numba_flush", "jax_cpu"]
    elif mode == "compile":
        names = names or ["numba", "numba_par", "jax_cpu", "jax_gpu"]
    elif not names:
        names = [n for n in gs.BACKENDS if not (mode == "full" and n == "python")]
    for name in names:
        chk = subprocess.run([sys.executable, "-c", f"import gray_scott as g,sys; ok,w=g.available('{name}'); "
                              "print(w); sys.exit(not ok)"], cwd=ROOT, capture_output=True, text=True)
        if chk.returncode:
            print(f"{name:12s} skipped: {chk.stdout.strip()[:120]}")
            continue
        r = subprocess.run([sys.executable, __file__, "_worker", mode, name], cwd=ROOT, stdout=subprocess.PIPE, text=True)
        if r.returncode:
            print(f"{name}: FAILED")
            continue
        data = json.loads(OUT.read_text()) if OUT.exists() else {}
        res = json.loads(r.stdout.strip().splitlines()[-1])
        data.setdefault(mode, {})[name] = res
        OUT.parent.mkdir(exist_ok=True)
        OUT.write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
