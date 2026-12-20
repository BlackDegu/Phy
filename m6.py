from __future__ import annotations

import math
from typing import List, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False


# ============================================================
# Источник из Задачи 5: пуассоновское число фотонов
# ============================================================
class Source:
    """Изотропный источник фотонов с пуассоновским числом фотонов."""

    def __init__(self, Y: float = 10000.0, seed: int | None = None) -> None:
        self.Y = float(Y)
        self.rng = np.random.default_rng(seed)

    def sample_directions_numpy(self, energy: float) -> np.ndarray:
        """
        Разыгрывает N ~ Poisson(Y * E) фотонов и возвращает
        массив единичных направлений формы (N, 3).
        """
        if energy < 0:
            raise ValueError("Энергия не может быть отрицательной")

        lam = self.Y * energy
        n = int(self.rng.poisson(lam)) if lam > 0 else 0

        if n == 0:
            return np.empty((0, 3), dtype=float)

        cos_theta = self.rng.uniform(-1.0, 1.0, size=n)
        sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta**2))
        phi = self.rng.uniform(0.0, 2.0 * math.pi, size=n)

        ux = sin_theta * np.cos(phi)
        uy = sin_theta * np.sin(phi)
        uz = cos_theta

        return np.column_stack([ux, uy, uz])


# ============================================================
# Детектор из Задачи 3–4 + затухание из Задачи 6
# ============================================================
class Detector:
    """
    Сферический детектор с ФЭУ на поверхности.

    attenuation_length:
        None  — без затухания;
        число — длина затухания в метрах (например, 8.0).
    """

    def __init__(
        self,
        R: float,
        n_pmts: int,
        pmt_radius: float,
        a: float = 0.2,
        attenuation_length: float | None = None,
        seed: int | None = None,
    ) -> None:
        self.R = float(R)
        self.n_pmts = int(n_pmts)
        self.pmt_radius = float(pmt_radius)
        self.a = float(a)
        self.attenuation_length = attenuation_length
        self.rng = np.random.default_rng(seed)

        positions = []
        golden_angle = math.pi * (3.0 - math.sqrt(5.0))

        for i in range(self.n_pmts):
            z = 1.0 - 2.0 * (i + 0.5) / self.n_pmts
            r_xy = math.sqrt(max(0.0, 1.0 - z * z))
            theta = golden_angle * i

            x = r_xy * math.cos(theta)
            y = r_xy * math.sin(theta)

            positions.append((self.R * x, self.R * y, self.R * z))

        self.pmt_positions = np.array(positions, dtype=float)

    def simulate_event(
        self,
        energy_MeV: float,
        source: Source,
        origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> int:
        """
        Моделирует одно событие и возвращает полный собранный заряд
        (число фотоэлектронов по всем ФЭУ).
        """
        dirs = source.sample_directions_numpy(energy_MeV)
        n_photons = len(dirs)

        if n_photons == 0:
            return 0

        o = np.array(origin, dtype=float)

        # Пересечение лучей со сферой |o + t*d|^2 = R^2
        b = 2.0 * (dirs @ o)
        c = float(o @ o) - self.R**2
        disc = b * b - 4.0 * c

        valid = disc >= 0.0
        sqrt_disc = np.sqrt(np.maximum(disc, 0.0))

        t1 = (-b - sqrt_disc) / 2.0
        t2 = (-b + sqrt_disc) / 2.0

        t = np.full(n_photons, np.nan, dtype=float)
        t = np.where(t1 > 1e-12, t1, np.where(t2 > 1e-12, t2, np.nan))

        mask = valid & np.isfinite(t)

        # Экспоненциальное затухание
        if self.attenuation_length is not None:
            idx = np.flatnonzero(mask)

            if len(idx) == 0:
                return 0

            path_lengths = t[idx]
            survival_prob = np.exp(-path_lengths / self.attenuation_length)

            survived = self.rng.random(len(idx)) < survival_prob

            new_mask = np.zeros(n_photons, dtype=bool)
            new_mask[idx[survived]] = True
            mask = new_mask

        if not np.any(mask):
            return 0

        hit_points = o + t[mask, None] * dirs[mask]

        # Проверка попадания в капы ФЭУ
        diff = hit_points[:, None, :] - self.pmt_positions[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)

        inside_any_pmt = np.any(dist2 <= self.pmt_radius**2, axis=1)
        n_hit = int(np.sum(inside_any_pmt))

        if n_hit == 0:
            return 0

        # Сумма независимых Poisson(a) по всем ФЭУ
        # снова Poisson(a * n_hit)
        return int(self.rng.poisson(self.a * n_hit))


# ============================================================
# Статистика и запуск Задачи 6
# ============================================================
def summarize(values: List[int]) -> Tuple[float, float, float]:
    arr = np.array(values, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1))
    rel_width = std / mean if mean > 0 else float("nan")
    return mean, std, rel_width


def run_task6() -> None:
    # Параметры модели (подставьте свои из Задач 3–4 при необходимости)
    Y = 10000.0          # фотонов / МэВ
    a = 0.2              # среднее число фотоэлектронов на фотон
    n_pmts = 100
    R = 2.0              # радиус детектора, м
    pmt_radius = 0.08    # радиус ФЭУ, м
    L_att = 8.0          # длина затухания, м

    E = 1.0              # энергия события, МэВ
    n_events = 1000

    # Точки вдоль вертикальной оси z (внутри сферы радиуса 2 м)
    z_positions = [-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5]

    det_no = Detector(
        R=R,
        n_pmts=n_pmts,
        pmt_radius=pmt_radius,
        a=a,
        attenuation_length=None,
        seed=100,
    )

    det_att = Detector(
        R=R,
        n_pmts=n_pmts,
        pmt_radius=pmt_radius,
        a=a,
        attenuation_length=L_att,
        seed=101,
    )

    results = {}

    print("=== Задача 6: энергетический отклик вдоль оси z ===")
    print(f"E = {E} МэВ, Y = {Y:.0f}, a = {a}, R = {R} м, L_att = {L_att} м")
    print()

    header = (
        f"{'z, м':>7} "
        f"{'mean_no':>10} {'std_no':>9} {'rel_no':>9} "
        f"{'mean_att':>10} {'std_att':>9} {'rel_att':>9} "
        f"{'att/no':>8}"
    )
    print(header)
    print("-" * len(header))

    for i, z in enumerate(z_positions):
        src_no = Source(Y=Y, seed=2000 + i)
        src_att = Source(Y=Y, seed=3000 + i)

        charges_no = [
            det_no.simulate_event(E, src_no, origin=(0.0, 0.0, z))
            for _ in range(n_events)
        ]

        charges_att = [
            det_att.simulate_event(E, src_att, origin=(0.0, 0.0, z))
            for _ in range(n_events)
        ]

        mean_no, std_no, rel_no = summarize(charges_no)
        mean_att, std_att, rel_att = summarize(charges_att)

        results[z] = {
            "no": charges_no,
            "att": charges_att,
            "mean_no": mean_no,
            "std_no": std_no,
            "rel_no": rel_no,
            "mean_att": mean_att,
            "std_att": std_att,
            "rel_att": rel_att,
        }

        ratio = mean_att / mean_no if mean_no > 0 else float("nan")

        print(
            f"{z:7.1f} "
            f"{mean_no:10.2f} {std_no:9.2f} {rel_no:9.4f} "
            f"{mean_att:10.2f} {std_att:9.2f} {rel_att:9.4f} "
            f"{ratio:8.3f}"
        )

    # --------------------------------------------------------
    # Графики распределений для центра и z = 1.5 м
    # --------------------------------------------------------
    if HAS_MPL:
        for z_plot in [0.0, 1.5]:
            data = results[z_plot]
            q_no = data["no"]
            q_att = data["att"]

            bins = np.histogram_bin_edges(
                np.concatenate([q_no, q_att]),
                bins=40,
            )

            plt.figure(figsize=(7, 4))
            plt.hist(
                q_no,
                bins=bins,
                alpha=0.55,
                label="без затухания",
                edgecolor="black",
            )
            plt.hist(
                q_att,
                bins=bins,
                alpha=0.55,
                label=f"L_att = {L_att} м",
                edgecolor="black",
            )
            plt.xlabel("Полный собранный заряд Q, фотоэлектроны")
            plt.ylabel("Число событий")
            plt.title(f"Распределение Q при E = {E} МэВ, z = {z_plot} м")
            plt.grid(alpha=0.3)
            plt.legend()
            plt.tight_layout()
            plt.savefig(f"task6_hist_z_{z_plot:+.1f}.png", dpi=150)
            plt.close()

        # Среднее vs z
        zs = z_positions
        means_no = [results[z]["mean_no"] for z in zs]
        means_att = [results[z]["mean_att"] for z in zs]

        plt.figure(figsize=(7, 4))
        plt.plot(zs, means_no, "o-", label="без затухания")
        plt.plot(zs, means_att, "s-", label=f"L_att = {L_att} м")
        plt.xlabel("z источника, м")
        plt.ylabel("Средний собранный заряд")
        plt.title("Средний отклик вдоль вертикальной оси")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.savefig("task6_mean_vs_z.png", dpi=150)
        plt.close()

    # --------------------------------------------------------
    # Быстрая проверка для центра:
    # ожидаемый фактор затухания exp(-R / L_att)
    # --------------------------------------------------------
    expected_center_factor = math.exp(-R / L_att)
    center_ratio = results[0.0]["mean_att"] / results[0.0]["mean_no"]

    print()
    print("=== Проверка для центра детектора ===")
    print(f"Ожидаемый фактор exp(-R/L_att) = {expected_center_factor:.4f}")
    print(f"Полученное отношение mean_att/mean_no = {center_ratio:.4f}")


if __name__ == "__main__":
    run_task6()