# noinspection SpellCheckingInspection
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ============================================================
# Parameters matching Task 4
# ============================================================
Y_DEFAULT = 10000.0      # photons / MeV
R_DEFAULT = 2.0          # detector radius, m
N_PMTS_DEFAULT = 100     # number of PMTs
PMT_RADIUS_DEFAULT = 0.08  # PMT radius, m (8 cm)
A_PE_DEFAULT = 0.2       # mean photoelectrons per hit photon
ENERGY_DEFAULT = 1.0     # MeV
N_EVENTS_DEFAULT = 1000
L_ATT_DEFAULT = 8.0      # attenuation length from Task 6, m


# ============================================================
# PMT layout on sphere (Fibonacci spiral)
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
# Markov chain states for a photon ensemble
# ============================================================
@dataclass
class MarkovConfig:
    Y: float = Y_DEFAULT
    R: float = R_DEFAULT
    n_pmts: int = N_PMTS_DEFAULT
    pmt_radius: float = PMT_RADIUS_DEFAULT
    a: float = A_PE_DEFAULT
    attenuation_length: float | None = None
    poisson_source: bool = True
    seed: int | None = None


class MarkovPhotonDetector:
    """
    Analog Markov Chain Monte-Carlo model (Tasks 1-3 + optional Task 6).

    Photon state transitions:
      1. Emission: N ~ Poisson(Y*E) (or fixed Y*E)
      2. Isotropic direction sampling on unit sphere
      3. Ray-sphere intersection (free flight)
      4. Optional survival transition exp(-d / L_att)
      5. Boundary/PMT detection check (distance <= pmt_radius)
      6. Photoelectron multiplication: Poisson(a) per hitting photon
    """

    def __init__(self, cfg: MarkovConfig) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.pmt_positions = make_pmt_positions(cfg.n_pmts, cfg.R)

    def _emission_transition(self, energy: float) -> int:
        lam = self.cfg.Y * energy
        if lam <= 0.0:
            return 0
        if self.cfg.poisson_source:
            return int(self.rng.poisson(lam))
        return int(round(lam))

    def _direction_transition(self, n: int) -> np.ndarray:
        if n == 0:
            return np.empty((0, 3), dtype=float)

        cos_theta = self.rng.uniform(-1.0, 1.0, size=n)
        sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta ** 2))
        phi = self.rng.uniform(0.0, 2.0 * math.pi, size=n)

        ux = sin_theta * np.cos(phi)
        uy = sin_theta * np.sin(phi)
        uz = cos_theta
        return np.column_stack((ux, uy, uz))

    def simulate_event(
        self,
        energy: float,
        origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> int:
        # State 1: emission
        n = self._emission_transition(energy)
        if n == 0:
            return 0

        # State 2: isotropic directions
        dirs = self._direction_transition(n)
        o = np.asarray(origin, dtype=float)

        # State 3: free flight until sphere boundary |o + t*d| = R
        b = 2.0 * (dirs @ o)
        c = float(o @ o) - self.cfg.R * self.cfg.R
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

        # State 4: optional attenuation transition
        if self.cfg.attenuation_length is not None:
            idx = np.flatnonzero(mask)
            t_valid = t[idx]
            survival_prob = np.exp(-t_valid / self.cfg.attenuation_length)
            survived = self.rng.random(len(idx)) < survival_prob

            new_mask = np.zeros(n, dtype=bool)
            new_mask[idx[survived]] = True
            mask = new_mask
            if not np.any(mask):
                return 0

        # State 5: point of impact and PMT check
        hit_points = o + t[mask, None] * dirs[mask]

        # |p - c_j|^2 = 2R^2 - 2 p·c_j <= r^2  <=>  p·c_j >= R^2 - r^2/2
        dots = hit_points @ self.pmt_positions.T
        threshold = self.cfg.R * self.cfg.R - 0.5 * self.cfg.pmt_radius ** 2
        hit_any = np.max(dots, axis=1) >= threshold
        n_hit = int(np.sum(hit_any))

        if n_hit == 0:
            return 0

        # State 6: photoelectron multiplication (sum of independent Poissons)
        return int(self.rng.poisson(self.cfg.a * n_hit))


# ============================================================
# Statistics & comparison utilities
# ============================================================
def summarize(samples: List[int]) -> Tuple[float, float, float, float]:
    arr = np.asarray(samples, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    rel = std / mean if mean > 0 else float("nan")
    # Sample skewness
    skew = float(np.mean(((arr - mean) / std) ** 3)) if std > 0 else 0.0
    return mean, std, rel, skew


def compare_samples(a: List[int], b: List[int]) -> Tuple[float, float]:
    """
    Returns (max_abs_cdf_diff, abs_mean_diff).
    """
    a_arr = np.sort(np.asarray(a, dtype=float))
    b_arr = np.sort(np.asarray(b, dtype=float))

    grid = np.unique(np.concatenate([a_arr, b_arr]))
    cdf_a = np.searchsorted(a_arr, grid, side="right") / len(a_arr)
    cdf_b = np.searchsorted(b_arr, grid, side="right") / len(b_arr)

    ks_stat = float(np.max(np.abs(cdf_a - cdf_b)))
    mean_diff = abs(float(np.mean(a_arr) - np.mean(b_arr)))
    return ks_stat, mean_diff


# ============================================================
# Main Task 9 execution
# ============================================================
def run_task9() -> None:
    n_events = N_EVENTS_DEFAULT
    energy = ENERGY_DEFAULT

    print("=== Task 9: Markov Chain Monte-Carlo Detector Response ===")
    print(
        f"Parameters: R={R_DEFAULT} m, N_PMT={N_PMTS_DEFAULT}, "
        f"r={PMT_RADIUS_DEFAULT} m, a={A_PE_DEFAULT}, "
        f"Y={Y_DEFAULT:.0f}, E={energy} MeV"
    )
    print()

    # --------------------------------------------------------
    # 1. Task 9 model (MC, Poisson source, no attenuation)
    # --------------------------------------------------------
    cfg_no_att = MarkovConfig(
        Y=Y_DEFAULT,
        R=R_DEFAULT,
        n_pmts=N_PMTS_DEFAULT,
        pmt_radius=PMT_RADIUS_DEFAULT,
        a=A_PE_DEFAULT,
        attenuation_length=None,
        poisson_source=True,
        seed=42,
    )
    det_mc = MarkovPhotonDetector(cfg_no_att)

    t0 = time.perf_counter()
    q_mc = [
        det_mc.simulate_event(energy, origin=(0.0, 0.0, 0.0))
        for _ in range(n_events)
    ]
    t_mc = time.perf_counter() - t0

    mean_mc, std_mc, rel_mc, skew_mc = summarize(q_mc)

    # --------------------------------------------------------
    # 2. Reference Task 4 model (fixed N=Y*E, no attenuation)
    # --------------------------------------------------------
    cfg_task4 = MarkovConfig(
        Y=Y_DEFAULT,
        R=R_DEFAULT,
        n_pmts=N_PMTS_DEFAULT,
        pmt_radius=PMT_RADIUS_DEFAULT,
        a=A_PE_DEFAULT,
        attenuation_length=None,
        poisson_source=False,
        seed=43,
    )
    det_t4 = MarkovPhotonDetector(cfg_task4)

    q_task4 = [
        det_t4.simulate_event(energy, origin=(0.0, 0.0, 0.0))
        for _ in range(n_events)
    ]

    mean_4, std_4, rel_4, skew_4 = summarize(q_task4)

    ks_no_att, diff_no_att = compare_samples(q_mc, q_task4)

    print("--- No attenuation: Task 9 vs Task 4 reference ---")
    print(
        f"Task 9 (MC):      mean={mean_mc:7.2f}, std={std_mc:6.2f}, "
        f"rel={rel_mc:.4f}, skew={skew_mc:+.3f}"
    )
    print(
        f"Task 4 reference: mean={mean_4:7.2f}, std={std_4:6.2f}, "
        f"rel={rel_4:.4f}, skew={skew_4:+.3f}"
    )
    print(f"Max |CDF diff| (KS): {ks_no_att:.4f}")
    print(f"Abs mean difference: {diff_no_att:.3f} PE")
    print(f"Task 9 simulation time: {t_mc:.3f} s for {n_events} events")
    print()

    # Theoretical check
    p_hit = (
        N_PMTS_DEFAULT * PMT_RADIUS_DEFAULT ** 2
        / (4.0 * R_DEFAULT ** 2)
    )
    mu_theory = A_PE_DEFAULT * Y_DEFAULT * energy * p_hit
    print(
        f"Theory: P_hit={p_hit:.4f}, mean_Q ~ {mu_theory:.2f} PE"
    )
    print()

    # --------------------------------------------------------
    # 3. Optional Task 6 attenuation (L_att = 8 m)
    # --------------------------------------------------------
    cfg_att = MarkovConfig(
        Y=Y_DEFAULT,
        R=R_DEFAULT,
        n_pmts=N_PMTS_DEFAULT,
        pmt_radius=PMT_RADIUS_DEFAULT,
        a=A_PE_DEFAULT,
        attenuation_length=L_ATT_DEFAULT,
        poisson_source=True,
        seed=44,
    )
    det_att = MarkovPhotonDetector(cfg_att)

    q_att = [
        det_att.simulate_event(energy, origin=(0.0, 0.0, 0.0))
        for _ in range(n_events)
    ]

    mean_att, std_att, rel_att, skew_att = summarize(q_att)
    ks_att, diff_att = compare_samples(q_mc, q_att)

    att_factor_theory = math.exp(-R_DEFAULT / L_ATT_DEFAULT)

    print("--- With attenuation (Task 6, L_att = 8 m) ---")
    print(
        f"Attenuated MC:    mean={mean_att:7.2f}, std={std_att:6.2f}, "
        f"rel={rel_att:.4f}, skew={skew_att:+.3f}"
    )
    print(
        f"Theory survival exp(-R/L_att) = {att_factor_theory:.4f}"
    )
    print(
        f"Observed ratio mean_att / mean_mc = "
        f"{mean_att / mean_mc:.4f}"
    )
    print(f"KS diff vs no-attenuation: {ks_att:.4f}")
    print(f"Abs mean drop: {diff_att:.3f} PE")
    print()

    # --------------------------------------------------------
    # 4. Optional histograms
    # --------------------------------------------------------
    if HAS_MPL:
        bins = np.histogram_bin_edges(
            np.concatenate([q_task4, q_mc, q_att]), bins=40
        )

        plt.figure(figsize=(8, 5))
        plt.hist(q_task4, bins=bins, alpha=0.45, label="Task 4 (ref)")
        plt.hist(q_mc, bins=bins, alpha=0.45, label="Task 9 (MC, no att)")
        plt.hist(q_att, bins=bins, alpha=0.45, label="Task 9 + att (L=8 m)")
        plt.xlabel("Total charge Q, photoelectrons")
        plt.ylabel("Events")
        plt.title("Task 9: Detector response at E = 1 MeV (center)")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig("task9_mcmc_comparison.png", dpi=150)
        plt.close()

        # Separate comparison Task 9 vs Task 4
        plt.figure(figsize=(7, 4))
        plt.hist(q_task4, bins=bins, alpha=0.55, label="Task 4")
        plt.hist(q_mc, bins=bins, alpha=0.55, label="Task 9")
        plt.xlabel("Total charge Q, photoelectrons")
        plt.ylabel("Events")
        plt.title("Task 9 vs Task 4 (1 MeV, center)")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig("task9_vs_task4.png", dpi=150)
        plt.close()

        print("Saved plots: task9_mcmc_comparison.png, task9_vs_task4.png")


if __name__ == "__main__":
    run_task9()