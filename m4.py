from __future__ import annotations

import math
import random
from typing import List, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ============================================================
# Задача 2: Source
# ============================================================
class Source:
    """Изотропный источник фотонов с линейным выходом по энергии."""

    def __init__(self, Y: float = 10000.0, seed: int | None = None) -> None:
        self.Y = Y
        self._rng = random.Random(seed)
        self._np_rng = np.random.default_rng(seed)

    def n_photons(self, energy: float) -> int:
        return int(round(self.Y * energy))

    def sample_directions_numpy(self, energy: float) -> np.ndarray:
        """
        Возвращает массив направлений (N, 3) единичной длины,
        равномерно распределённых по сфере (изотропно).
        """
        n = self.n_photons(energy)
        cos_theta = self._np_rng.uniform(-1.0, 1.0, size=n)
        sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta**2))
        phi = self._np_rng.uniform(0.0, 2.0 * math.pi, size=n)

        ux = sin_theta * np.cos(phi)
        uy = sin_theta * np.sin(phi)
        uz = cos_theta
        return np.stack([ux, uy, uz], axis=1)


# ============================================================
# Задача 3: Photomultiplier и Detector
# ============================================================
def sample_poisson(lam: float, rng: random.Random) -> int:
    """Генератор пуассоновской случайной величины."""
    if lam <= 0.0:
        return 0
    if lam > 30.0:
        val = rng.gauss(lam, math.sqrt(lam))
        return max(0, int(round(val)))
    L = math.exp(-lam)
    k = 0
    p = 1.0
    while p > L:
        k += 1
        p *= rng.random()
    return k - 1


class Photomultiplier:
    """Фотоумножитель на поверхности детектора."""

    def __init__(
        self,
        position: Tuple[float, float, float],
        radius: float,
        a: float = 0.2,
        seed: int | None = None,
    ) -> None:
        self.position = position
        self.radius = radius
        self.a = a
        self._rng = random.Random(seed)

    def detect_photons(self, n_incident: int) -> int:
        """Пуассоновское число фотоэлектронов со средним a * n_incident."""
        if n_incident <= 0:
            return 0
        return sample_poisson(self.a * n_incident, self._rng)


class Detector:
    """Сферический детектор с ФЭУ на поверхности."""

    def __init__(
        self,
        R: float,
        n_pmts: int,
        pmt_radius: float,
        a: float = 0.2,
        seed: int | None = None,
    ) -> None:
        self.R = R
        self.n_pmts = n_pmts
        self.pmt_radius = pmt_radius
        self.a = a

        rng = random.Random(seed)
        self.pmts: List[Photomultiplier] = []
        positions = []

        golden_angle = math.pi * (3.0 - math.sqrt(5.0))
        for i in range(n_pmts):
            z = 1.0 - 2.0 * (i + 0.5) / n_pmts
            r_xy = math.sqrt(max(0.0, 1.0 - z * z))
            theta = golden_angle * i
            x = r_xy * math.cos(theta)
            y = r_xy * math.sin(theta)
            pos = (R * x, R * y, R * z)
            positions.append(pos)
            self.pmts.append(
                Photomultiplier(
                    position=pos,
                    radius=pmt_radius,
                    a=a,
                    seed=rng.randrange(0, 2**32),
                )
            )

        self.pmt_positions = np.array(positions, dtype=float)

    def simulate_event(
        self,
        energy_MeV: float,
        source: Source,
        origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> int:
        """
        Честная трассировка фотонов:
        1) Source генерирует N фотонов с изотропными направлениями;
        2) каждый луч пересекается со сферой радиуса R;
        3) проверяется попадание в кап ФЭУ радиуса pmt_radius;
        4) для каждого ФЭУ разыгрывается число фотоэлектронов по Пуассону.
        """
        dirs = source.sample_directions_numpy(energy_MeV)
        o = np.array(origin, dtype=float)

        # Пересечение луча o + t*d со сферой |x|^2 = R^2
        b = 2.0 * (dirs @ o)
        c = float(o @ o) - self.R**2
        disc = b**2 - 4.0 * c
        valid = disc >= 0.0

        t = np.full(len(dirs), np.nan)
        sqrt_disc = np.sqrt(np.maximum(disc, 0.0))

        t1 = (-b - sqrt_disc) / 2.0
        t2 = (-b + sqrt_disc) / 2.0

        # Берём положительный корень
        t_candidate = np.where(t1 > 1e-12, t1, np.where(t2 > 1e-12, t2, np.nan))
        t = np.where(valid, t_candidate, np.nan)

        mask_hit_sphere = ~np.isnan(t)
        if not np.any(mask_hit_sphere):
            return 0

        hit_points = o + t[mask_hit_sphere, None] * dirs[mask_hit_sphere]

        # Расстояния от точек попадания до центров ФЭУ
        # shape: (n_hits, n_pmts)
        diff = hit_points[:, None, :] - self.pmt_positions[None, :, :]
        dist2 = np.sum(diff**2, axis=2)

        inside_any_pmt = np.any(dist2 <= self.pmt_radius**2, axis=1)
        hit_points_in_pmt = hit_points[inside_any_pmt]

        if len(hit_points_in_pmt) == 0:
            return 0

        # Для каждого попавшего фотона ищем индекс ФЭУ
        diff2 = hit_points_in_pmt[:, None, :] - self.pmt_positions[None, :, :]
        dist2_pmt = np.sum(diff2**2, axis=2)
        pmt_indices = np.argmin(dist2_pmt, axis=1)

        total_pe = 0
        for j in range(self.n_pmts):
            n_inc = int(np.sum(pmt_indices == j))
            if n_inc > 0:
                total_pe += self.pmts[j].detect_photons(n_inc)

        return total_pe


# ============================================================
# Запуск Задачи 4
# ============================================================
def summarize(values: List[int]) -> Tuple[float, float, float]:
    arr = np.array(values, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    rel_width = std / mean if mean > 0 else float("nan")
    return mean, std, rel_width


def run_task4() -> None:
    # --- Параметры модели (можно подставить свои из Задачи 3) ---
    Y = 10000.0          # фотонов / МэВ
    a = 0.2              # среднее число фотоэлектронов на фотон
    n_pmts = 100         # число ФЭУ
    R = 2.0              # радиус детектора, м (чтобы z=1 м оставался внутри)
    pmt_radius = 0.08    # радиус ФЭУ, м
    n_events = 1000

    src = Source(Y=Y, seed=42)
    det = Detector(R=R, n_pmts=n_pmts, pmt_radius=pmt_radius, a=a, seed=12345)

    # --------------------------------------------------------
    # 1. 1000 событий при E = 1 МэВ в центре детектора
    # --------------------------------------------------------
    print("=== 1. 1000 событий, E = 1 МэВ, центр детектора ===")
    charges_1 = [
        det.simulate_event(1.0, src, origin=(0.0, 0.0, 0.0))
        for _ in range(n_events)
    ]
    mean1, std1, rw1 = summarize(charges_1)

    print(f"Среднее μ_Q = {mean1:.2f}")
    print(f"Стандартное отклонение σ_Q = {std1:.2f}")
    print(f"Относительная ширина σ/μ = {rw1:.4f}")

    # Ожидаемое по точной геометрии (сфера):
    Q_exact_geom = a * Y * 1.0 * (n_pmts * pmt_radius**2 / (4.0 * R**2))
    Q_formula_cond = a * Y * 1.0 * (n_pmts * pmt_radius**2 / (R**2))
    print(f"Ожидаемое (точная сферическая геометрия): {Q_exact_geom:.2f}")
    print(f"Формула из условия a*Y*(N*r^2/R^2):       {Q_formula_cond:.2f}")
    print()

    if HAS_MPL:
        plt.figure(figsize=(7, 4))
        plt.hist(charges_1, bins=30, alpha=0.75, edgecolor="black")
        plt.xlabel("Полный собранный заряд Q, ф.э.")
        plt.ylabel("Число событий")
        plt.title("Распределение Q для 1000 событий при E = 1 МэВ")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("task4_charge_1MeV.png", dpi=150)
        plt.close()

    # --------------------------------------------------------
    # 2. Зависимость относительной ширины от энергии
    # --------------------------------------------------------
    print("=== 2. Зависимость σ/μ от энергии ===")
    energies = [0.2, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0]
    table = []

    print(f"{'E, МэВ':>8} {'mean':>10} {'std':>10} {'σ/μ':>12}")
    for E in energies:
        charges_E = [
            det.simulate_event(E, src, origin=(0.0, 0.0, 0.0))
            for _ in range(n_events)
        ]
        mu_E, sigma_E, rw_E = summarize(charges_E)
        table.append((E, mu_E, sigma_E, rw_E))
        print(f"{E:8.1f} {mu_E:10.2f} {sigma_E:10.2f} {rw_E:12.4f}")

    # Оценка наклона log(σ/μ) от log(E)
    xs = np.log([row[0] for row in table])
    ys = np.log([row[3] for row in table])
    slope, _ = np.polyfit(xs, ys, 1)
    print(f"\nНаклон log(σ/μ) vs log(E): {slope:.3f} (ожидается ≈ -0.5)")
    print()

    if HAS_MPL:
        plt.figure(figsize=(7, 4))
        Es = [row[0] for row in table]
        RW = [row[3] for row in table]
        plt.plot(Es, RW, "o-", label="модель")
        C = rw1 * math.sqrt(1.0)
        plt.plot(Es, [C / math.sqrt(E) for E in Es], "--", label=r"$\propto 1/\sqrt{E}$")
        plt.xlabel("E, МэВ")
        plt.ylabel(r"$\sigma/\mu$")
        plt.title("Относительная ширина распределения")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig("task4_relative_width_vs_E.png", dpi=150)
        plt.close()

    # --------------------------------------------------------
    # 3. Сдвиг источника на 1 м по оси z
    # --------------------------------------------------------
    print("=== 3. Источник, смещённый на 1 м по оси z ===")
    z_shift = 1.0
    charges_shift = [
        det.simulate_event(1.0, src, origin=(0.0, 0.0, z_shift))
        for _ in range(n_events)
    ]
    mean_shift, std_shift, rw_shift = summarize(charges_shift)

    print(f"Среднее в центре (0,0,0):       {mean1:.2f}")
    print(f"Среднее при z = 1 м:            {mean_shift:.2f}")
    print(f"Относительное изменение:        {(mean_shift - mean1) / mean1 * 100:+.2f} %")
    print()

    # Проверка случая, когда источник оказывается снаружи сферы (R = 0.5 м)
    print("=== 3b. Случай R = 0.5 м (источник z = 1 м снаружи сферы) ===")
    det_small = Detector(R=0.5, n_pmts=n_pmts, pmt_radius=0.02, a=a, seed=54321)
    charges_center_small = [
        det_small.simulate_event(1.0, src, origin=(0.0, 0.0, 0.0))
        for _ in range(n_events)
    ]
    charges_out_small = [
        det_small.simulate_event(1.0, src, origin=(0.0, 0.0, 1.0))
        for _ in range(n_events)
    ]
    mu_c_small, _, _ = summarize(charges_center_small)
    mu_o_small, _, _ = summarize(charges_out_small)
    print(f"Среднее в центре:   {mu_c_small:.2f}")
    print(f"Среднее при z=1 м:  {mu_o_small:.2f}")
    print(f"Отношение:          {mu_o_small / mu_c_small:.4f}")
    print(f"Теор. доля телесного угла f(1 м) = {(1.0 - math.sqrt(1.0 - (0.5/1.0)**2)) / 2.0:.4f}")


if __name__ == "__main__":
    run_task4()