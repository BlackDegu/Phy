# noinspection SpellCheckingInspection
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ============================================================
# Detector & physics parameters (consistent with Tasks 4-9)
# ============================================================
Y_DEFAULT = 10000.0        # photons / MeV
R_DET = 2.0                # detector radius, m
N_PMTS = 100               # number of PMTs
PMT_RADIUS = 0.08          # PMT radius, m
A_PE = 0.2                 # mean photoelectrons per incident photon
L_ATT = 8.0                # attenuation length, m
ENERGY_TRUE = 1.0          # MeV
POS_TRUE = np.array([0.5, -0.3, 0.2], dtype=float)  # m


# ============================================================
# PMT placement on sphere (Fibonacci spiral)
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
# Analytical mean response mu_j(E, r_s)
# ============================================================
def mean_response(
    energy: float,
    position: np.ndarray,
    pmt_positions: np.ndarray,
    Y: float = Y_DEFAULT,
    R: float = R_DET,
    pmt_radius: float = PMT_RADIUS,
    a: float = A_PE,
    L_att: float | None = L_ATT,
) -> np.ndarray:
    """
    Expected number of photoelectrons on each PMT for a point source
    at `position` with energy `energy`.

    mu_j = a * Y * E * (r^2 * cos(beta_j) / (4 * d_j^2)) * exp(-d_j / L_att)
    """
    if energy <= 0.0:
        return np.zeros(len(pmt_positions), dtype=float)

    d_vec = pmt_positions - position[None, :]       # (N, 3)
    d2 = np.sum(d_vec * d_vec, axis=1)              # (N,)
    d = np.sqrt(d2)                                 # (N,)

    # cos(beta_j) = (d_vec · p_j) / (d_j * R)
    cos_beta = np.sum(d_vec * pmt_positions, axis=1) / (d * R)

    # Visible only if cos_beta > 0 (for point inside sphere always true,
    # but keep check for safety)
    solid_fraction = np.maximum(cos_beta, 0.0) * (pmt_radius ** 2) / (4.0 * d2)

    mu = a * Y * energy * solid_fraction

    if L_att is not None:
        mu *= np.exp(-d / L_att)

    return mu


# ============================================================
# Forward simulation: generate observed counts per PMT
# ============================================================
def generate_observed_sample(
    energy_true: float,
    position_true: np.ndarray,
    pmt_positions: np.ndarray,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (mu_true, observed_counts).
    observed_counts[j] ~ Poisson(mu_true[j]).
    """
    rng = np.random.default_rng(seed)
    mu_true = mean_response(energy_true, position_true, pmt_positions)
    observed = rng.poisson(mu_true).astype(int)
    return mu_true, observed


# ============================================================
# Bayesian log-posterior
# ============================================================
def log_prior(theta: np.ndarray, R: float = R_DET) -> float:
    """
    theta = (E, x, y, z)
    Uniform prior in energy [0.05, 5.0] MeV and inside sphere |r| < R.
    """
    energy, x, y, z = theta
    if not (0.05 < energy < 5.0):
        return -np.inf
    r = math.sqrt(x * x + y * y + z * z)
    if r >= R:
        return -np.inf
    return 0.0


def log_likelihood(
    theta: np.ndarray,
    observed: np.ndarray,
    pmt_positions: np.ndarray,
) -> float:
    """
    Poisson log-likelihood (up to constant):
        sum_j [ n_j * log(mu_j) - mu_j ]
    """
    energy = theta[0]
    pos = theta[1:4]

    mu = mean_response(energy, pos, pmt_positions)

    # If mu_j == 0 and n_j > 0 -> -inf
    if np.any((mu <= 0.0) & (observed > 0)):
        return -np.inf

    # Avoid log(0) for n_j == 0
    term = np.where(observed > 0, observed * np.log(np.maximum(mu, 1e-300)), 0.0)
    return float(np.sum(term - mu))


def log_posterior(
    theta: np.ndarray,
    observed: np.ndarray,
    pmt_positions: np.ndarray,
) -> float:
    lp = log_prior(theta)
    if not np.isfinite(lp):
        return -np.inf
    ll = log_likelihood(theta, observed, pmt_positions)
    if not np.isfinite(ll):
        return -np.inf
    return lp + ll


# ============================================================
# Metropolis-Hastings MCMC
# ============================================================
@dataclass
class MCMCResult:
    chain: np.ndarray          # shape (n_samples, 4)
    acceptance_rate: float
    log_probs: np.ndarray


def run_mcmc(
    observed: np.ndarray,
    pmt_positions: np.ndarray,
    theta_init: np.ndarray,
    step_sizes: np.ndarray = np.array([0.05, 0.05, 0.05, 0.05]),
    n_burn: int = 1000,
    n_steps: int = 4000,
    seed: int = 123,
) -> MCMCResult:
    """
    Random-walk Metropolis-Hastings in 4D: (E, x, y, z).
    """
    rng = np.random.default_rng(seed)

    theta = np.array(theta_init, dtype=float)
    current_lp = log_posterior(theta, observed, pmt_positions)

    if not np.isfinite(current_lp):
        raise ValueError("Initial theta has -inf posterior. Choose better init.")

    n_total = n_burn + n_steps
    chain = np.zeros((n_steps, 4), dtype=float)
    log_probs = np.zeros(n_steps, dtype=float)

    accepted = 0
    total_proposals = n_total

    for i in range(n_total):
        proposal = theta + rng.normal(0.0, step_sizes)
        prop_lp = log_posterior(proposal, observed, pmt_positions)

        if np.isfinite(prop_lp):
            delta = prop_lp - current_lp
            if delta >= 0.0 or math.log(rng.random()) < delta:
                theta = proposal
                current_lp = prop_lp
                accepted += 1

        if i >= n_burn:
            idx = i - n_burn
            chain[idx] = theta
            log_probs[idx] = current_lp

    return MCMCResult(
        chain=chain,
        acceptance_rate=accepted / total_proposals,
        log_probs=log_probs,
    )


# ============================================================
# Main execution
# ============================================================
def run_task10() -> None:
    print("=== Task 10: Bayesian Reconstruction (MCMC) ===")
    print(
        f"Detector: R={R_DET} m, N_PMT={N_PMTS}, r={PMT_RADIUS} m, "
        f"a={A_PE}, Y={Y_DEFAULT:.0f}, L_att={L_ATT} m"
    )
    print(f"True event: E={ENERGY_TRUE} MeV, r={POS_TRUE} m")
    print()

    pmt_positions = make_pmt_positions(N_PMTS, R_DET)

    # 1. Generate observed sample (per-PMT photoelectron counts)
    mu_true, observed = generate_observed_sample(
        ENERGY_TRUE, POS_TRUE, pmt_positions, seed=42
    )

    print("--- Observed sample ---")
    print(f"Total observed PE: {int(np.sum(observed))}")
    print(f"Expected total PE: {float(np.sum(mu_true)):.2f}")
    print(f"PMTs with >0 hits: {int(np.sum(observed > 0))} / {N_PMTS}")
    print()

    # 2. Initial guess for MCMC: somewhere near center, E guess rough
    # (deliberately biased to show convergence)
    theta_init = np.array([0.8, 0.0, 0.0, 0.0], dtype=float)

    # Step sizes tuned for this event scale
    step_sizes = np.array([0.05, 0.08, 0.08, 0.08])

    mcmc = run_mcmc(
        observed=observed,
        pmt_positions=pmt_positions,
        theta_init=theta_init,
        step_sizes=step_sizes,
        n_burn=1000,
        n_steps=4000,
        seed=123,
    )

    chain = mcmc.chain
    mean_est = np.mean(chain, axis=0)
    std_est = np.std(chain, axis=0, ddof=1)
    median_est = np.median(chain, axis=0)

    # 95% credible intervals
    q16 = np.percentile(chain, 16, axis=0)
    q84 = np.percentile(chain, 84, axis=0)

    print("--- MCMC reconstruction ---")
    print(f"Acceptance rate: {mcmc.acceptance_rate:.3f}")
    print()
    print(f"{'Param':>10} {'True':>10} {'Mean':>10} {'Std':>10} "
          f"{'Median':>10} {'[16%, 84%]':>22}")
    print("-" * 80)

    names = ["E, MeV", "x, m", "y, m", "z, m"]
    true_vals = np.concatenate([[ENERGY_TRUE], POS_TRUE])

    for i, name in enumerate(names):
        print(
            f"{name:>10} {true_vals[i]:10.3f} {mean_est[i]:10.3f} "
            f"{std_est[i]:10.3f} {median_est[i]:10.3f} "
            f"[{q16[i]:+.3f}, {q84[i]:+.3f}]"
        )

    print()
    # Reconstruction errors
    energy_err = mean_est[0] - ENERGY_TRUE
    pos_err_vec = mean_est[1:4] - POS_TRUE
    pos_err_norm = float(np.linalg.norm(pos_err_vec))
    print(f"Energy bias: {energy_err:+.3f} MeV")
    print(f"Position error norm: {pos_err_norm:.3f} m")
    print(f"True radius |r_true| = {np.linalg.norm(POS_TRUE):.3f} m, "
          f"reconstructed |r| = {np.linalg.norm(mean_est[1:4]):.3f} m")

    # Optional plots
    if HAS_MPL:
        fig, axes = plt.subplots(2, 2, figsize=(10, 7))

        titles = ["E, MeV", "x, m", "y, m", "z, m"]
        for i, ax in enumerate(axes.flat):
            ax.hist(chain[:, i], bins=40, alpha=0.75, edgecolor="black")
            ax.axvline(true_vals[i], color="red", linestyle="--",
                       label="true")
            ax.axvline(mean_est[i], color="blue", linestyle="-",
                       label="posterior mean")
            ax.set_title(titles[i])
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)

        plt.suptitle("Task 10: Posterior distributions (MCMC)")
        plt.tight_layout()
        plt.savefig("task10_posteriors.png", dpi=150)
        plt.close()

        # 2D correlation: x vs y
        plt.figure(figsize=(6, 5))
        plt.scatter(chain[:, 1], chain[:, 2], s=4, alpha=0.3)
        plt.scatter(POS_TRUE[0], POS_TRUE[1], color="red", s=80,
                    marker="*", label="true")
        plt.scatter(mean_est[1], mean_est[2], color="blue", s=60,
                    marker="o", label="posterior mean")
        plt.xlabel("x, m")
        plt.ylabel("y, m")
        plt.title("Posterior samples: x vs y")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig("task10_xy_posterior.png", dpi=150)
        plt.close()

        print("\nSaved plots: task10_posteriors.png, task10_xy_posterior.png")


if __name__ == "__main__":
    run_task10()