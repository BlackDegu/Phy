# noinspection SpellCheckingInspection
from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


# ============================================================
# Model parameters
# ============================================================
Y = 10000.0          # photons / MeV
A_PE = 0.2           # mean photoelectrons per photon
N_PMTS = 100
R_DET = 2.0          # detector radius, m
PMT_RADIUS = 0.08    # PMT radius, m
L_ATT = 8.0          # attenuation length, m
ENERGY = 1.0         # MeV


# ============================================================
# PMT positions on sphere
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
# Vectorized implementation
# ============================================================
@dataclass
class VectorizedSource:
    Y: float = Y
    seed: int | None = None

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def generate(self, energy: float) -> Tuple[np.ndarray, int]:
        lam = self.Y * energy
        n = int(self.rng.poisson(lam)) if lam > 0 else 0

        if n == 0:
            return np.empty((0, 3), dtype=float), 0

        cos_theta = self.rng.uniform(-1.0, 1.0, size=n)
        sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta ** 2))
        phi = self.rng.uniform(0.0, 2.0 * math.pi, size=n)

        ux = sin_theta * np.cos(phi)
        uy = sin_theta * np.sin(phi)
        uz = cos_theta

        directions = np.column_stack((ux, uy, uz))
        return directions, n


class VectorizedDetector:
    def __init__(
        self,
        R: float = R_DET,
        n_pmts: int = N_PMTS,
        pmt_radius: float = PMT_RADIUS,
        a: float = A_PE,
        attenuation_length: float | None = L_ATT,
        seed: int | None = None,
    ) -> None:
        self.R = R
        self.n_pmts = n_pmts
        self.pmt_radius = pmt_radius
        self.a = a
        self.attenuation_length = attenuation_length
        self.rng = np.random.default_rng(seed)

        self.pmt_positions = make_pmt_positions(n_pmts, R)
        self.dot_threshold = R * R - 0.5 * pmt_radius * pmt_radius

    def simulate_event(
        self,
        energy: float,
        source: VectorizedSource,
        origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> int:
        directions, n = source.generate(energy)
        if n == 0:
            return 0

        o = np.asarray(origin, dtype=float)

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

        if self.attenuation_length is not None:
            idx = np.flatnonzero(mask)
            t_valid = t[idx]

            survival = np.exp(-t_valid / self.attenuation_length)
            survived = self.rng.random(len(idx)) < survival

            new_mask = np.zeros(n, dtype=bool)
            new_mask[idx[survived]] = True
            mask = new_mask

            if not np.any(mask):
                return 0

        hit_points = o + t[mask, None] * directions[mask]

        dots = hit_points @ self.pmt_positions.T
        hit_any = np.max(dots, axis=1) >= self.dot_threshold
        n_hit = int(np.sum(hit_any))

        if n_hit == 0:
            return 0

        return int(self.rng.poisson(self.a * n_hit))


# ============================================================
# Scalar implementation for benchmark comparison
# ============================================================
class ScalarSource:
    def __init__(self, Y: float = Y, seed: int | None = None) -> None:
        self.Y = Y
        self.rng = random.Random(seed)

    def sample_poisson(self, lam: float) -> int:
        if lam <= 0.0:
            return 0
        if lam > 30.0:
            val = self.rng.gauss(lam, math.sqrt(lam))
            return max(0, int(round(val)))

        L = math.exp(-lam)
        k = 0
        p = 1.0
        while p > L:
            k += 1
            p *= self.rng.random()
        return k - 1

    def generate(self, energy: float) -> List[Tuple[float, float, float]]:
        n = self.sample_poisson(self.Y * energy)
        directions = []

        for _ in range(n):
            cos_theta = self.rng.uniform(-1.0, 1.0)
            sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
            phi = self.rng.uniform(0.0, 2.0 * math.pi)
            directions.append((
                sin_theta * math.cos(phi),
                sin_theta * math.sin(phi),
                cos_theta,
            ))

        return directions


class ScalarDetector:
    def __init__(
        self,
        R: float = R_DET,
        n_pmts: int = N_PMTS,
        pmt_radius: float = PMT_RADIUS,
        a: float = A_PE,
        attenuation_length: float | None = L_ATT,
        seed: int | None = None,
    ) -> None:
        self.R = R
        self.n_pmts = n_pmts
        self.pmt_radius = pmt_radius
        self.a = a
        self.attenuation_length = attenuation_length
        self.rng = random.Random(seed)

        self.pmt_positions = [
            tuple(row) for row in make_pmt_positions(n_pmts, R)
        ]

    def _sample_poisson(self, lam: float) -> int:
        if lam <= 0.0:
            return 0
        if lam > 30.0:
            val = self.rng.gauss(lam, math.sqrt(lam))
            return max(0, int(round(val)))

        L = math.exp(-lam)
        k = 0
        p = 1.0
        while p > L:
            k += 1
            p *= self.rng.random()
        return k - 1

    def simulate_event(
        self,
        energy: float,
        source: ScalarSource,
        origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> int:
        directions = source.generate(energy)
        ox, oy, oz = origin
        radius = self.R
        r2 = self.pmt_radius ** 2
        o2 = ox * ox + oy * oy + oz * oz

        n_hit = 0

        for dx, dy, dz in directions:
            b = 2.0 * (ox * dx + oy * dy + oz * dz)
            c = o2 - radius * radius
            disc = b * b - 4.0 * c

            if disc < 0.0:
                continue

            sqrt_disc = math.sqrt(disc)
            t1 = (-b - sqrt_disc) / 2.0
            t2 = (-b + sqrt_disc) / 2.0

            t = t1 if t1 > 1e-12 else (t2 if t2 > 1e-12 else None)
            if t is None:
                continue

            if self.attenuation_length is not None:
                p_surv = math.exp(-t / self.attenuation_length)
                if self.rng.random() >= p_surv:
                    continue

            px = ox + t * dx
            py = oy + t * dy
            pz = oz + t * dz

            hit = False
            for cx, cy, cz in self.pmt_positions:
                ddx = px - cx
                ddy = py - cy
                ddz = pz - cz
                if ddx * ddx + ddy * ddy + ddz * ddz <= r2:
                    hit = True
                    break

            if hit:
                n_hit += 1

        if n_hit == 0:
            return 0

        return self._sample_poisson(self.a * n_hit)


# ============================================================
# Self-tests
# ============================================================
def run_self_tests() -> None:
    src = VectorizedSource(Y=Y, seed=1)
    directions, n = src.generate(0.01)

    lengths = np.linalg.norm(directions, axis=1)
    assert n > 0
    assert np.allclose(lengths, 1.0, atol=1e-9)

    det = VectorizedDetector(
        R=R_DET,
        n_pmts=N_PMTS,
        pmt_radius=PMT_RADIUS,
        a=A_PE,
        attenuation_length=L_ATT,
        seed=2,
    )

    charges = [
        det.simulate_event(1.0, src, (0.0, 0.0, 0.0))
        for _ in range(30)
    ]

    mean_charge = float(np.mean(charges))
    assert 20.0 < mean_charge < 120.0

    print("Self-tests passed.")
    print(f"Mean charge (30 events): {mean_charge:.2f}")
    print()


# ============================================================
# Benchmark
# ============================================================
def benchmark(n_events: int = 20, energy: float = ENERGY) -> None:
    vec_src = VectorizedSource(Y=Y, seed=42)
    vec_det = VectorizedDetector(
        R=R_DET,
        n_pmts=N_PMTS,
        pmt_radius=PMT_RADIUS,
        a=A_PE,
        attenuation_length=L_ATT,
        seed=123,
    )

    sca_src = ScalarSource(Y=Y, seed=42)
    sca_det = ScalarDetector(
        R=R_DET,
        n_pmts=N_PMTS,
        pmt_radius=PMT_RADIUS,
        a=A_PE,
        attenuation_length=L_ATT,
        seed=123,
    )

    vec_det.simulate_event(energy, vec_src)
    sca_det.simulate_event(energy, sca_src)

    vec_src = VectorizedSource(Y=Y, seed=42)
    t0 = time.perf_counter()
    vec_charges = [
        vec_det.simulate_event(energy, vec_src) for _ in range(n_events)
    ]
    t_vec = time.perf_counter() - t0

    sca_src = ScalarSource(Y=Y, seed=42)
    t0 = time.perf_counter()
    sca_charges = [
        sca_det.simulate_event(energy, sca_src) for _ in range(n_events)
    ]
    t_sca = time.perf_counter() - t0

    speedup = t_sca / t_vec if t_vec > 0 else float("inf")

    print("=== Benchmark: vectorized vs scalar ===")
    print(f"Events: {n_events}, E = {energy} MeV")
    print(f"Mean photons per event ~ {Y * energy:.0f}")
    print()
    print(f"Vectorized: {t_vec:.4f} s (mean Q = {np.mean(vec_charges):.1f})")
    print(f"Scalar:     {t_sca:.4f} s (mean Q = {np.mean(sca_charges):.1f})")
    print(f"Speedup:    {speedup:.1f}x")
    print()

    vec_src = VectorizedSource(Y=Y, seed=7)
    t0 = time.perf_counter()
    for _ in range(n_events):
        vec_src.generate(energy)
    t_gen_vec = time.perf_counter() - t0

    sca_src = ScalarSource(Y=Y, seed=7)
    t0 = time.perf_counter()
    for _ in range(n_events):
        sca_src.generate(energy)
    t_gen_sca = time.perf_counter() - t0

    print("=== Direction generation only ===")
    print(f"Vectorized: {t_gen_vec:.4f} s")
    print(f"Scalar:     {t_gen_sca:.4f} s")
    print(f"Speedup:    {t_gen_sca / t_gen_vec:.1f}x")


if __name__ == "__main__":
    run_self_tests()
    benchmark(n_events=20, energy=ENERGY)