"""Every backend must reproduce the NumPy code given in class."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import gray_scott as gs

NOTEBOOK = ROOT / "ders_kodu" / "Python_Implementation_Solutions.ipynb"


def class_code():
    """Execute the function definitions of the original class notebook."""
    if not NOTEBOOK.exists():
        pytest.skip("class notebook not found")
    ns = {"np": np, "stencil": gs.STENCIL}
    for c in json.loads(NOTEBOOK.read_text(encoding="utf8"))["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "code" and src.startswith((
                "def laplacian_numpy", "def init_arrays", "def gray_scott_dsteps",
                "def reset_borders", "def simulate_images_chunk")):
            exec(src, ns)
    return ns


def run(name, shape, nimages, dsteps):
    b = gs.make(name)
    b.load(*gs.init_arrays(*shape))
    for _ in range(nimages):
        b.image(dsteps)
    b.sync()
    return b.fetch()


def test_numpy_backend_equals_class_notebook():
    ns = class_code()
    U, V = ns["init_arrays"](90, 160)
    imgs = ns["simulate_images_chunk"](U, V, *gs.PARAMS.values(), gs.STENCIL, 10, 10)
    assert np.array_equal(imgs, gs.simulate("numpy", 90, 160, 10, 10))


@pytest.mark.parametrize("name", [n for n in gs.BACKENDS if n != "numpy"])
@pytest.mark.parametrize("shape,nimages,dsteps", [((45, 80), 1, 1), ((45, 80), 3, 7), ((64, 50), 20, 10)])
def test_backend_matches_numpy(name, shape, nimages, dsteps):
    ok, why = gs.available(name)
    if not ok:
        pytest.skip(why)
    U0, V0 = run("numpy", shape, nimages, dsteps)
    U, V = run(name, shape, nimages, dsteps)
    assert U.dtype == V.dtype == np.float32 and U.shape == U0.shape
    assert V0[1:-1, 1:-1].std() > 1e-3          # the reaction is alive, not a trivial field
    np.testing.assert_allclose(U, U0, atol=1e-4)
    np.testing.assert_allclose(V, V0, atol=1e-4)


def test_load_does_not_modify_input():
    for name in ("numpy", "numpy_opt", "numba"):
        U, V = gs.init_arrays(20, 20)
        b = gs.make(name)
        b.load(U, V)
        b.image(3)
        U1, V1 = gs.init_arrays(20, 20)
        assert np.array_equal(U, U1) and np.array_equal(V, V1)
