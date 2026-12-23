"""Gray-Scott reaction-diffusion: one model, several implementations.

Every backend computes exactly the same thing as the NumPy code given in class:
  * float32 arrays of size (nrow+2, ncol+2), i.e. one ghost cell on each side
  * 9-point Moore stencil (8 neighbours weight 1, centre -8), zero on the ghost cells
  * explicit Euler steps; the ghost cells are reset to 0 after every image

Backend interface:  b = make(name); b.load(U, V); b.image(dsteps); b.sync(); U, V = b.fetch()
"""
import os

import numpy as np

STENCIL = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], dtype=np.float32)
PARAMS = dict(Du=0.1, Dv=0.05, f=0.014, k=0.054, dt=1.0)


def init_arrays(nrow, ncol):
    """Initial state from the class material: u=1, v=0, with a u=0, v=1 rectangle."""
    r0, r1 = int(-4 + 7 * nrow / 16), int(-4 + 8 * nrow / 16)
    c0, c1 = int(7 * ncol / 16), int(8 * ncol / 16)
    U = np.ones((nrow + 2, ncol + 2), dtype=np.float32)
    V = np.zeros((nrow + 2, ncol + 2), dtype=np.float32)
    U[r0:r1, c0:c1] = 0
    V[r0:r1, c0:c1] = 1
    return U, V


# --------------------------------------------------------------- 1. pure Python
class PurePython:
    """Nested loops over lists of lists: the "classical" version."""
    label = "Python"

    def load(self, U, V):
        self.U, self.V = U.tolist(), V.tolist()

    def image(self, dsteps):
        Du, Dv, f, k, dt = PARAMS.values()
        n, m = len(self.U), len(self.U[0])
        for _ in range(dsteps):
            U, V = self.U, self.V
            Un = [[0.0] * m for _ in range(n)]
            Vn = [[0.0] * m for _ in range(n)]
            for i in range(n):
                for j in range(m):
                    u, v = U[i][j], V[i][j]
                    lu = lv = 0.0
                    if 0 < i < n - 1 and 0 < j < m - 1:
                        for di in (-1, 0, 1):
                            for dj in (-1, 0, 1):
                                w = -8.0 if di == 0 and dj == 0 else 1.0
                                lu += w * U[i + di][j + dj]
                                lv += w * V[i + di][j + dj]
                    uvv = u * v * v
                    Un[i][j] = u + (Du * lu - uvv + f * (1 - u)) * dt
                    Vn[i][j] = v + (Dv * lv + uvv - (f + k) * v) * dt
            self.U, self.V = Un, Vn
        for A in (self.U, self.V):
            A[0], A[-1] = [0.0] * m, [0.0] * m
            for row in A:
                row[0] = row[-1] = 0.0

    def sync(self):
        pass

    def fetch(self):
        return np.array(self.U, np.float32), np.array(self.V, np.float32)


# ------------------------------- 2. array code: NumPy / CuPy / cuPyNumeric
class ArrayCode:
    """The class NumPy code, unchanged; `xp` selects the array library."""

    def __init__(self, xp, label):
        self.xp, self.label = xp, label

    def load(self, U, V):
        self.U, self.V = self.xp.array(U), self.xp.array(V)
        if self.xp.__name__ == "cupynumeric":
            # An array built from NumPy data stays in host memory and is copied to the GPU
            # for every operation (7x slower). The result of an operation lives on the GPU.
            self.U, self.V = self.U * 1.0, self.V * 1.0

    def laplacian(self, U):
        n, m = U.shape
        lap = self.xp.zeros_like(U)
        for r in (-1, 0, 1):
            for c in (-1, 0, 1):
                lap[1:-1, 1:-1] += float(STENCIL[r + 1, c + 1]) * U[1 + r:n - 1 + r, 1 + c:m - 1 + c]
        return lap

    def image(self, dsteps):
        Du, Dv, f, k, dt = PARAMS.values()
        U, V = self.U, self.V
        for _ in range(dsteps):
            UVV = U * V * V
            U += (Du * self.laplacian(U) - UVV + f * (1 - U)) * dt
            V += (Dv * self.laplacian(V) + UVV - (f + k) * V) * dt
        for A in (U, V):
            A[0, :] = 0
            A[-1, :] = 0
            A[:, 0] = 0
            A[:, -1] = 0

    def sync(self):
        if self.xp.__name__ == "cupy":
            self.xp.cuda.Device().synchronize()
        elif self.xp.__name__ == "cupynumeric":
            from legate.core import get_legate_runtime
            get_legate_runtime().issue_execution_fence(block=True)

    def fetch(self):
        get = self.xp.asnumpy if self.xp.__name__ == "cupy" else np.asarray
        return np.array(get(self.U)), np.array(get(self.V))


# ------------------------------------------------- 3. NumPy without temporaries
class NumpyOpt(ArrayCode):
    """Same maths, but every operation writes into a preallocated buffer and the
    3x3 sum is split into a row sum followed by a column sum."""

    def __init__(self):
        super().__init__(np, "NumPy (optimised)")

    def load(self, U, V):
        super().load(U, V)
        n, m = U.shape
        self.rows = np.empty((n, m - 2), np.float32)
        self.lu, self.lv = np.zeros_like(U), np.zeros_like(U)
        self.uvv, self.tmp = np.empty_like(U), np.empty_like(U)

    def lap_into(self, A, out):
        r, inner = self.rows, out[1:-1, 1:-1]
        np.add(A[:, :-2], A[:, 1:-1], out=r)
        np.add(r, A[:, 2:], out=r)                 # sum over 3 columns
        np.add(r[:-2], r[1:-1], out=inner)
        np.add(inner, r[2:], out=inner)            # sum over 3 rows
        np.multiply(A[1:-1, 1:-1], 9, out=self.tmp[1:-1, 1:-1])
        np.subtract(inner, self.tmp[1:-1, 1:-1], out=inner)   # centre: 1 - 9 = -8

    def image(self, dsteps):
        Du, Dv, f, k, dt = PARAMS.values()
        U, V, lu, lv, uvv = self.U, self.V, self.lu, self.lv, self.uvv
        for _ in range(dsteps):
            self.lap_into(U, lu)
            self.lap_into(V, lv)
            np.multiply(V, V, out=uvv)
            uvv *= U
            # U <- U(1 - f dt) + dt (Du lap(U) - uvv + f)
            lu *= Du * dt
            lv *= Dv * dt
            uvv *= dt
            U *= 1 - f * dt
            U += lu
            U -= uvv
            U += f * dt
            V *= 1 - (f + k) * dt
            V += lv
            V += uvv
            for A in (lu, lv):                     # ghost cells have no diffusion
                A[0] = A[-1] = 0
                A[:, 0] = A[:, -1] = 0
        for A in (U, V):
            A[0] = A[-1] = 0
            A[:, 0] = A[:, -1] = 0


# ------------------------------------------------------------------- 4. Numba
def _numba_kernels():
    from numba import njit, prange

    def step(U, V, Un, Vn, Du, Dv, f, k, dt, cut):
        n, m = U.shape
        one, eight = np.float32(1), np.float32(8)
        for i in prange(n):
            if i == 0 or i == n - 1:
                for j in range(m):
                    u, v = U[i, j], V[i, j]
                    uvv = u * v * v
                    Un[i, j] = u + (f * (one - u) - uvv) * dt
                    Vn[i, j] = v + (uvv - (f + k) * v) * dt
                continue
            for j in (0, m - 1):
                u, v = U[i, j], V[i, j]
                uvv = u * v * v
                Un[i, j] = u + (f * (one - u) - uvv) * dt
                Vn[i, j] = v + (uvv - (f + k) * v) * dt
            for j in range(1, m - 1):
                u, v = U[i, j], V[i, j]
                lu = (U[i-1, j-1] + U[i-1, j] + U[i-1, j+1] + U[i, j-1] + U[i, j+1]
                      + U[i+1, j-1] + U[i+1, j] + U[i+1, j+1] - eight * u)
                lv = (V[i-1, j-1] + V[i-1, j] + V[i-1, j+1] + V[i, j-1] + V[i, j+1]
                      + V[i+1, j-1] + V[i+1, j] + V[i+1, j+1] - eight * v)
                uvv = u * v * v
                Un[i, j] = u + (Du * lu - uvv + f * (one - u)) * dt
                vn = v + (Dv * lv + uvv - (f + k) * v) * dt
                Vn[i, j] = vn if vn > cut else np.float32(0)

    return njit(fastmath=True)(step), njit(fastmath=True, parallel=True)(step)


class Numba:
    """The pure-Python loops compiled by LLVM, on one or several threads.

    Default 6 threads = number of performance cores of the i5-14500HX used here,
    about 4x faster than 1 thread. Beyond 10 threads this version gets slower again
    (see benchmark.py threads).

    flush=True replaces v < 1e-15 by 0. The spreading front of v otherwise underflows
    to subnormal floats (< 1.2e-38), which the CPU handles several times more slowly."""
    THREADS = int(os.environ.get("GS_THREADS", 6))
    _kernels = None

    def __init__(self, parallel, flush=False):
        if Numba._kernels is None:
            Numba._kernels = _numba_kernels()
        self.step = Numba._kernels[int(parallel)]
        if parallel:
            import numba
            numba.set_num_threads(min(self.THREADS, numba.config.NUMBA_NUM_THREADS))
        self.label = "Numba (parallel)" if parallel else "Numba (1 thread)"
        if flush:
            self.label = "Numba (parallel + flush)"
        cut = 1e-15 if flush else -1e30
        self.p = [np.float32(x) for x in (*PARAMS.values(), cut)]

    def load(self, U, V):
        self.U, self.V = U.copy(), V.copy()
        self.Un, self.Vn = np.empty_like(U), np.empty_like(V)

    def image(self, dsteps):
        for _ in range(dsteps):
            self.step(self.U, self.V, self.Un, self.Vn, *self.p)
            self.U, self.Un, self.V, self.Vn = self.Un, self.U, self.Vn, self.V
        for A in (self.U, self.V):
            A[0] = A[-1] = 0
            A[:, 0] = A[:, -1] = 0

    def sync(self):
        pass

    def fetch(self):
        return self.U.copy(), self.V.copy()


# --------------------------------------------------------------------- 5. JAX
class Jax:
    """Pure function + jit: XLA fuses a whole image (all dsteps) into one program."""

    def __init__(self, platform):
        import jax
        import jax.numpy as jnp
        from functools import partial
        self.jax, self.dev = jax, jax.devices(platform)[0]
        self.label = f"JAX ({platform.upper()})"
        Du, Dv, f, k, dt = PARAMS.values()

        def lap(A):
            s = (A[:-2, :-2] + A[:-2, 1:-1] + A[:-2, 2:] + A[1:-1, :-2] + A[1:-1, 2:]
                 + A[2:, :-2] + A[2:, 1:-1] + A[2:, 2:] - 8 * A[1:-1, 1:-1])
            return jnp.pad(s, 1)

        def step(_, UV):
            U, V = UV
            uvv = U * V * V
            return (U + (Du * lap(U) - uvv + f * (1 - U)) * dt,
                    V + (Dv * lap(V) + uvv - (f + k) * V) * dt)

        @partial(jax.jit, static_argnums=2)
        def image(U, V, dsteps):
            U, V = jax.lax.fori_loop(0, dsteps, step, (U, V))
            return jnp.pad(U[1:-1, 1:-1], 1), jnp.pad(V[1:-1, 1:-1], 1)

        self._image = image

    def load(self, U, V):
        self.U, self.V = (self.jax.device_put(A, self.dev) for A in (U, V))

    def image(self, dsteps):
        self.U, self.V = self._image(self.U, self.V, dsteps)

    def sync(self):
        self.jax.block_until_ready((self.U, self.V))

    def fetch(self):
        return np.array(self.U), np.array(self.V)


# ------------------------------------------------------- 6. CuPy + CUDA kernel
_CUDA = """
extern "C" __global__ void gs(const float* __restrict__ U, const float* __restrict__ V,
                              float* __restrict__ Un, float* __restrict__ Vn, int n, int m,
                              float Du, float Dv, float f, float k, float dt) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= n || j >= m) return;
    int p = i * m + j;
    float u = U[p], v = V[p], lu = 0.f, lv = 0.f;
    if (i > 0 && i < n - 1 && j > 0 && j < m - 1) {
        lu = U[p-m-1] + U[p-m] + U[p-m+1] + U[p-1] + U[p+1] + U[p+m-1] + U[p+m] + U[p+m+1] - 8.f*u;
        lv = V[p-m-1] + V[p-m] + V[p-m+1] + V[p-1] + V[p+1] + V[p+m-1] + V[p+m] + V[p+m+1] - 8.f*v;
    }
    float uvv = u * v * v;
    Un[p] = u + (Du * lu - uvv + f * (1.f - u)) * dt;
    Vn[p] = v + (Dv * lv + uvv - (f + k) * v) * dt;
}
"""


class CupyKernel:
    """One hand-written CUDA kernel per step, so no temporaries on the GPU."""
    label = "CuPy (CUDA kernel)"
    BLOCK = (32, 8)

    def __init__(self):
        import cupy
        self.cp = cupy
        self.kernel = cupy.RawKernel(_CUDA, "gs")
        self.p = [np.float32(x) for x in PARAMS.values()]

    def load(self, U, V):
        self.U, self.V = self.cp.array(U), self.cp.array(V)
        self.Un, self.Vn = self.cp.empty_like(self.U), self.cp.empty_like(self.V)

    def image(self, dsteps):
        n, m = self.U.shape
        bx, by = self.BLOCK
        grid = ((m + bx - 1) // bx, (n + by - 1) // by)
        for _ in range(dsteps):
            self.kernel(grid, self.BLOCK, (self.U, self.V, self.Un, self.Vn,
                                           np.int32(n), np.int32(m), *self.p))
            self.U, self.Un, self.V, self.Vn = self.Un, self.U, self.Vn, self.V
        for A in (self.U, self.V):
            A[0] = 0
            A[-1] = 0
            A[:, 0] = 0
            A[:, -1] = 0

    def sync(self):
        self.cp.cuda.Device().synchronize()

    def fetch(self):
        return self.cp.asnumpy(self.U), self.cp.asnumpy(self.V)


# -------------------------------------------------------------------- registry
def _cupy():
    import cupy
    return ArrayCode(cupy, "CuPy")


def _cupynumeric():
    # Legate's automatic configuration reserves more memory than WSL2 can pin and crashes.
    os.environ.setdefault("LEGATE_CONFIG", "--gpus 1 --fbmem 4000 --sysmem 2000 --zcmem 128 --cpus 2 --utility 1")
    import cupynumeric
    return ArrayCode(cupynumeric, "cuPyNumeric")


BACKENDS = {
    "python": PurePython,
    "numpy": lambda: ArrayCode(np, "NumPy"),
    "numpy_opt": NumpyOpt,
    "numba": lambda: Numba(False),
    "numba_par": lambda: Numba(True),
    "numba_flush": lambda: Numba(True, flush=True),
    "jax_cpu": lambda: Jax("cpu"),
    "cupy": _cupy,
    "cupy_kernel": CupyKernel,
    "cupynumeric": _cupynumeric,
    "jax_gpu": lambda: Jax("gpu"),
}


def make(name):
    return BACKENDS[name]()


def available(name):
    """(True, "") if the backend can run here, otherwise (False, reason)."""
    try:
        b = make(name)
        b.load(*init_arrays(32, 32))
        b.image(1)
        b.sync()
        return True, ""
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}"


def simulate(name, nrow, ncol, nimages, dsteps):
    """Run a full simulation and return the V images, shape (nimages, nrow, ncol)."""
    b = make(name)
    b.load(*init_arrays(nrow, ncol))
    out = np.empty((nimages, nrow, ncol), np.float32)
    for i in range(nimages):
        b.image(dsteps)
        out[i] = b.fetch()[1][1:-1, 1:-1]
    return out
