# noinspection SpellCheckingInspection
from __future__ import annotations

import math
import time
from typing import Dict, List, Tuple

import numpy as np

try:
    from scipy.spatial import cKDTree
    HAS_SCIPY = True
except ImportError:
    cKDTree = None
    HAS_SCIPY = False


# ============================================================
# Model parameters (Task 8)
# ============================================================
Y = 10000.0          # photons / MeV
R_DET = 15.0         # detector radius, m
N_PMTS = 2000        # number of PMTs
PMT_RADIUS = 0.10    # PMT radius, m (10 cm)
A_PE = 0.5           # mean photoelectrons per hit photon
ENERGY = 1.0         # MeV


# ============================================================
# Uniform PMT placement: Fibonacci sphere
# ============================================================
def make_pmt_positions(n_pmts: int, radius: float) -> np.ndarray:
    golden_angle = math.pi * (3.0 - math.sqrt(5.0))
    positions = np.zeros((n_pmts, 3), dtype=float)

    for i in range(n_pmts):
        z = 1.0 - 2.0 * (i + 0.5) / n_pmts
        r_xy = math.sqrt(max(0.0, 1.0 - z * z))
        theta = golden_angle * i
        x = r_xy * math.cos(theta)
        y = r_xy * math.sin(theta)
        positions[i] = (radius * x, radius * y, radius * z)

    return positions


# ============================================================
# Source from Task 7
# ============================================================
class PhotonSource:
    def __init__(self, Y_val: float = Y, seed: int | None = None) -> None:
        self.Y = Y_val
        self.rng = np.random.default_rng(seed)

    def generate_directions(self, energy: float) -> np.ndarray:
        lam = self.Y * energy
        n = int(self.rng.poisson(lam)) if lam > 0.0 else 0

        if n == 0:
            return np.empty((0, 3), dtype=float)

        cos_theta = self.rng.uniform(-1.0, 1.0, size=n)
        sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta ** 2))
        phi = self.rng.uniform(0.0, 2.0 * math.pi, size=n)

        ux = sin_theta * np.cos(phi)
        uy = sin_theta * np.sin(phi)
        uz = cos_theta

        return np.column_stack((ux, uy, uz))


# ============================================================
# Large volume detector
# ============================================================
class LargeVolumeDetector:
    """
    Spherical detector with N PMTs uniformly distributed on surface.

    Optimized hit search uses:
    1) 3D spatial hash grid with cell size >= pmt_radius (O(1) average lookup)
    2) optional scipy.spatial.cKDTree if SciPy is installed
    """

    def __init__(
        self,
        radius: float = R_DET,
        n_pmts: int = N_PMTS,
        pmt_radius: float = PMT_RADIUS,
        a: float = A_PE,
        seed: int | None = None,
    ) -> None:
        self.R = float(radius)
        self.n_pmts = int(n_pmts)
        self.pmt_radius = float(pmt_radius)
        self.a = float(a)
        self.rng = np.random.default_rng(seed)

        self.pmt_positions = make_pmt_positions(self.n_pmts, self.R)

        # Threshold for dot product test:
        # |p - c|^2 <= r^2  <=>  p · c >= R^2 - r^2 / 2
        self.dot_threshold = self.R * self.R - 0.5 * self.pmt_radius ** 2

        # Build spatial indexes
        self._build_spatial_grid()
        self._build_kdtree()

    # --------------------------------------------------------
    # Spatial index: 3D uniform grid hash
    # --------------------------------------------------------
    def _build_spatial_grid(self) -> None:
        """
        Hash grid over [-R, R]^3 with cell size = pmt_radius.
        Any PMT within distance <= r from point p lies in one of
        3x3x3 neighboring cells.
        """
        self.cell_size = self.pmt_radius
        self.grid: Dict[Tuple[int, int, int], List[int]] = {}

        shifted = self.pmt_positions + self.R
        cells = np.floor(shifted / self.cell_size).astype(int)

        for idx, cell in enumerate(cells):
            key = (int(cell[0]), int(cell[1]), int(cell[2]))
            self.grid.setdefault(key, []).append(idx)

    def _build_kdtree(self) -> None:
        if HAS_SCIPY and cKDTree is not None:
            self._kdtree = cKDTree(self.pmt_positions)
        else:
            self._kdtree = None

    # --------------------------------------------------------
    # Naive search: iterate over all PMTs for each photon
    # --------------------------------------------------------
    def find_hits_naive(self, hit_points: np.ndarray) -> int:
        """
        Naive O(M * N_PMT) loop over all PMTs in Python.
        Used only for benchmark comparison.
        """
        if len(hit_points) == 0:
            return 0

        n_hit = 0
        r2 = self.pmt_radius * self.pmt_radius
        pmts = self.pmt_positions

        for p in hit_points:
            px, py, pz = p[0], p[1], p[2]
            for j in range(self.n_pmts):
                cx, cy, cz = pmts[j]
                dx = px - cx
                dy = py - cy
                dz = pz - cz
                if dx * dx + dy * dy + dz * dz <= r2:
                    n_hit += 1
                    break

        return n_hit

    # --------------------------------------------------------
    # Optimized search 1: 3D spatial hash grid (pure NumPy/Python)
    # --------------------------------------------------------
    def find_hits_grid(self, hit_points: np.ndarray) -> int:
        """
        Uses 3D spatial hash: checks only PMTs in 3x3x3 neighboring cells.
        Complexity ~ O(M) instead of O(M * N_PMT).
        """
        if len(hit_points) == 0:
            return 0

        r2 = self.pmt_radius * self.pmt_radius
        cell_size = self.cell_size
        pmts = self.pmt_positions
        grid = self.grid

        shifted = hit_points + self.R
        cells = np.floor(shifted / cell_size).astype(int)

        n_hit = 0

        # Precompute 27 neighbor offsets
        offsets = [
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
        ]

        for p, cell in zip(hit_points, cells):
            cx, cy, cz = int(cell[0]), int(cell[1]), int(cell[2])
            px, py, pz = p[0], p[1], p[2]

            hit = False
            for dx, dy, dz in offsets:
                key = (cx + dx, cy + dy, cz + dz)
                candidates = grid.get(key)
                if candidates is None:
                    continue

                for j in candidates:
                    qx, qy, qz = pmts[j]
                    ddx = px - qx
                    ddy = py - qy
                    ddz = pz - qz
                    if ddx * ddx + ddy * ddy + ddz * ddz <= r2:
                        hit = True
                        break
                if hit:
                    break

            if hit:
                n_hit += 1

        return n_hit

    # --------------------------------------------------------
    # Optimized search 2: cKDTree (if SciPy available)
    # --------------------------------------------------------
    def find_hits_kdtree(self, hit_points: np.ndarray) -> int:
        """
        Uses scipy.spatial.cKDTree.query_ball_point for all hit points.
        Complexity O(M log N_PMT) in C.
        """
        if len(hit_points) == 0 or self._kdtree is None:
            return 0

        # query_ball_point returns list of lists of PMT indices
        neighbors = self._kdtree.query_ball_point(
            hit_points, r=self.pmt_radius
        )
        # Count photons that hit at least one PMT
        return sum(1 for lst in neighbors if len(lst) > 0)

    # --------------------------------------------------------
    # Main event simulation
    # --------------------------------------------------------
    def simulate_event(
        self,
        energy: float,
        source: PhotonSource,
        origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
        method: str = "grid",
    ) -> int:
        """
        Simulate one event and return total collected charge (photoelectrons).
        method: 'grid', 'kdtree', or 'naive'
        """
        directions = source.generate_directions(energy)
        n = len(directions)

        if n == 0:
            return 0

        o = np.asarray(origin, dtype=float)

        # Ray-sphere intersection
        b = 2.0 * (directions @ o)
        c = float(o @ o) - self.R * self.R
        disc = b * b - 4.0 * c

        valid = disc >= 0.0
        if not np.any(valid):
            return 0

        sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
        t1 = (-b - sqrt_disc) / 2.0
        t2 = (-b + sqrt_disc) / 2.0

        t = np.where(t1 > 1e-12, t1, np.where(t2 > 1e-12, t2, np.nan))
        mask = valid & np.isfinite(t)

        if not np.any(mask):
            return 0

        hit_points = o + t[mask, None] * directions[mask]

        if method == "naive":
            n_hit = self.find_hits_naive(hit_points)
        elif method == "kdtree" and self._kdtree is not None:
            n_hit = self.find_hits_kdtree(hit_points)
        else:
            n_hit = self.find_hits_grid(hit_points)

        if n_hit == 0:
            return 0

        return int(self.rng.poisson(self.a * n_hit))


# ============================================================
# Benchmark & self-tests
# ============================================================
def run_self_tests() -> None:
    det = LargeVolumeDetector(seed=42)
    src = PhotonSource(seed=7)

    # PMT uniformity check: all on sphere R
    norms = np.linalg.norm(det.pmt_positions, axis=1)
    assert np.allclose(norms, det.R, atol=1e-9)

    # Check consistency of grid vs kdtree vs naive on small photon sample
    dirs = src.generate_directions(0.005)  # ~50 photons
    o = np.zeros(3)
    b = 2.0 * (dirs @ o)
    c = -det.R * det.R
    disc = b * b - 4.0 * c
    t = (-b + np.sqrt(np.maximum(disc, 0.0))) / 2.0
    hit_points = t[:, None] * dirs

    n_naive = det.find_hits_naive(hit_points)
    n_grid = det.find_hits_grid(hit_points)

    assert n_naive == n_grid, f"Mismatch: naive={n_naive}, grid={n_grid}"

    if HAS_SCIPY:
        n_kd = det.find_hits_kdtree(hit_points)
        assert n_naive == n_kd, f"Mismatch: naive={n_naive}, kdtree={n_kd}"

    print("Self-tests passed.")
    print(f"Small sample hits: naive={n_naive}, grid={n_grid}")
    print()


def run_benchmark(n_events: int = 20, energy: float = ENERGY) -> None:
    det = LargeVolumeDetector(seed=123)
    src_grid = PhotonSource(seed=42)
    src_kd = PhotonSource(seed=42)
    src_naive = PhotonSource(seed=42)

    # Warm-up
    det.simulate_event(energy, PhotonSource(seed=1), method="grid")

    # Grid method
    t0 = time.perf_counter()
    q_grid = [
        det.simulate_event(energy, src_grid, method="grid")
        for _ in range(n_events)
    ]
    t_grid = time.perf_counter() - t0

    # KDTree method (if available)
    if HAS_SCIPY:
        t0 = time.perf_counter()
        q_kd = [
            det.simulate_event(energy, src_kd, method="kdtree")
            for _ in range(n_events)
        ]
        t_kd = time.perf_counter() - t0
    else:
        q_kd = []
        t_kd = float("nan")

    # Naive method (use fewer events because it is slow)
    n_naive_events = min(5, n_events)
    src_naive = PhotonSource(seed=42)
    t0 = time.perf_counter()
    q_naive = [
        det.simulate_event(energy, src_naive, method="naive")
        for _ in range(n_naive_events)
    ]
    t_naive = time.perf_counter() - t0

    print("=== Task 8: Large Volume Detector Benchmark ===")
    print(f"R = {R_DET} m, N_PMT = {N_PMTS}, r = {PMT_RADIUS} m, a = {A_PE}")
    print(f"E = {energy} MeV, Y = {Y:.0f} photons/MeV")
    print()

    print(f"Grid method ({n_events} events):   {t_grid:.4f} s, "
          f"mean Q = {np.mean(q_grid):.2f}")
    if HAS_SCIPY:
        print(f"KDTree method ({n_events} events): {t_kd:.4f} s, "
              f"mean Q = {np.mean(q_kd):.2f}")
    print(f"Naive method ({n_naive_events} events):  {t_naive:.4f} s, "
          f"mean Q = {np.mean(q_naive):.2f}")

    # Estimate naive time for full n_events
    t_naive_est = t_naive * (n_events / n_naive_events)
    speedup_grid = t_naive_est / t_grid if t_grid > 0 else float("inf")

    print()
    print(f"Estimated naive time for {n_events} events: {t_naive_est:.3f} s")
    print(f"Speedup (grid vs naive):  {speedup_grid:.1f}x")
    if HAS_SCIPY and t_kd > 0:
        print(f"Speedup (kdtree vs naive): {t_naive_est / t_kd:.1f}x")


if __name__ == "__main__":
    run_self_tests()
    run_benchmark(n_events=20, energy=ENERGY)