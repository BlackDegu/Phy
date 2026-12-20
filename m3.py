from __future__ import annotations

import math
import random
from typing import List, Tuple

import source as source_module  # Source из Задачи 2


class Photomultiplier:
    """
    Фотоумножитель (ФЭУ) на поверхности детектора.

    Параметры
    ---------
    position : (x, y, z)
        Координаты центра ФЭУ.
    radius : float
        Эффективный радиус фотокатода.
    a : float
        Среднее число фотоэлектронов на один упавший фотон.
    seed : int | None
        Seed для воспроизводимого разыгрывания.
    """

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

        self.n_hit_photons: int = 0
        self.n_photoelectrons: int = 0

    @staticmethod
    def _poisson(lam: float, rng: random.Random) -> int:
        """
        Разыгрывает пуассоновскую величину со средним lam.

        Для малых/умеренных lam используется алгоритм Кнута,
        для больших lam (> 30) — нормальная аппроксимация.
        """
        if lam <= 0.0:
            return 0

        if lam > 30.0:
            # Нормальная аппроксимация Пуассона
            val = rng.gauss(lam, math.sqrt(lam))
            return max(0, int(round(val)))

        # Алгоритм Кнута
        L = math.exp(-lam)
        k = 0
        p = 1.0
        while p > L:
            k += 1
            p *= rng.random()
        return k - 1

    def detect_photons(self, n_incident: int) -> int:
        """
        Для n_incident упавших на ФЭУ фотонов возвращает
        случайное число фотоэлектронов.

        Сумма независимых пуассоновских величин с параметрами
        a, a, ... снова пуассоновская с параметром a * n_incident.
        """
        if n_incident <= 0:
            return 0

        self.n_hit_photons += n_incident
        mean_pe = self.a * n_incident
        n_pe = self._poisson(mean_pe, self._rng)
        self.n_photoelectrons += n_pe
        return n_pe

    def reset(self) -> None:
        self.n_hit_photons = 0
        self.n_photoelectrons = 0


class Detector:
    """
    Сферический сцинтилляционный детектор с ФЭУ на поверхности.

    Предположения (упрощённая модель):
    - рассеянием и поглощением фотонов в сцинтилляторе пренебрегаем;
    - фотон поглощается при достижении границы детектора;
    - ФЭУ имеют форму пятен радиуса r на сфере радиуса R.
    """

    def __init__(
        self,
        R: float,
        n_pmts: int,
        pmt_radius: float,
        a: float = 0.2,
        seed: int | None = None,
    ) -> None:
        if R <= 0 or pmt_radius <= 0 or n_pmts <= 0:
            raise ValueError("R, pmt_radius и n_pmts должны быть положительными")

        self.R = R
        self.n_pmts = n_pmts
        self.pmt_radius = pmt_radius
        self.a = a

        rng = random.Random(seed)
        self.pmts: List[Photomultiplier] = []

        # Расположение ФЭУ на сфере методом золотого угла (спираль Фибоначчи)
        golden_angle = math.pi * (3.0 - math.sqrt(5.0))
        for i in range(n_pmts):
            z = 1.0 - 2.0 * (i + 0.5) / n_pmts
            r_xy = math.sqrt(max(0.0, 1.0 - z * z))
            theta = golden_angle * i
            x = r_xy * math.cos(theta)
            y = r_xy * math.sin(theta)
            pos = (R * x, R * y, R * z)

            pmt_seed = rng.randrange(0, 2**32)
            self.pmts.append(
                Photomultiplier(
                    position=pos,
                    radius=pmt_radius,
                    a=a,
                    seed=pmt_seed,
                )
            )

    def reset(self) -> None:
        for pmt in self.pmts:
            pmt.reset()

    def _ray_sphere_intersection(
        self,
        origin: Tuple[float, float, float],
        direction: Tuple[float, float, float],
    ) -> Tuple[float, float, float] | None:
        """
        Пересечение луча origin + t*direction (|direction|=1) со сферой радиуса R.

        Возвращает точку пересечения или None, если луч не достигает сферы.
        """
        ox, oy, oz = origin
        dx, dy, dz = direction

        b = 2.0 * (ox * dx + oy * dy + oz * dz)
        c = ox * ox + oy * oy + oz * oz - self.R * self.R

        disc = b * b - 4.0 * c
        if disc < 0.0:
            return None

        sqrt_disc = math.sqrt(disc)
        t1 = (-b - sqrt_disc) / 2.0
        t2 = (-b + sqrt_disc) / 2.0

        # Берем положительный корень (направление вперед)
        t = None
        for candidate in (t1, t2):
            if candidate > 1e-12:
                t = candidate
                break

        if t is None:
            return None

        return (ox + t * dx, oy + t * dy, oz + t * dz)

    def find_hit_pmt(
        self,
        hit_point: Tuple[float, float, float],
    ) -> int | None:
        """
        Определяет, в какой ФЭУ попал фотон в точке hit_point.
        Возвращает индекс ФЭУ или None, если фотон не попал в ФЭУ.
        """
        hx, hy, hz = hit_point
        for idx, pmt in enumerate(self.pmts):
            px, py, pz = pmt.position
            dist2 = (hx - px) ** 2 + (hy - py) ** 2 + (hz - pz) ** 2
            if dist2 <= pmt.radius * pmt.radius:
                return idx
        return None

    def simulate_event(
        self,
        energy_MeV: float,
        source: source_module.Source,
        origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> int:
        """
        Моделирует одно событие:
        - разыгрывает направления фотонов из source;
        - прослеживает каждый фотон до сферы;
        - проверяет попадание в ФЭУ;
        - разыгрывает число фотоэлектронов.

        Возвращает полный собранный заряд (сумму фотоэлектронов по всем ФЭУ).
        """
        self.reset()
        directions = source.sample_directions(energy_MeV)

        hit_counts = [0] * self.n_pmts

        for direction in directions:
            hit_point = self._ray_sphere_intersection(origin, direction)
            if hit_point is None:
                continue

            pmt_idx = self.find_hit_pmt(hit_point)
            if pmt_idx is not None:
                hit_counts[pmt_idx] += 1

        total_pe = 0
        for idx, n_inc in enumerate(hit_counts):
            if n_inc > 0:
                total_pe += self.pmts[idx].detect_photons(n_inc)

        return total_pe


if __name__ == "__main__":
    # Параметры из условия и задачи 2
    Y = 10000.0          # фотонов/МэВ
    energy_MeV = 1.0     # энергия события

    # Геометрия детектора
    R = 0.5              # радиус детектора, м (50 см)
    n_pmts = 100         # число ФЭУ
    pmt_radius = 0.02    # радиус ФЭУ, м (2 см)
    a = 0.2              # среднее число фотоэлектронов на 1 фотон

    # Воспроизводимость
    seed_source = 42
    seed_detector = 12345

    src = source_module.Source(Y=Y, seed=seed_source)
    det = Detector(R=R, n_pmts=n_pmts, pmt_radius=pmt_radius, a=a, seed=seed_detector)

    Q_sim = det.simulate_event(
        energy_MeV=energy_MeV,
        source=src,
        origin=(0.0, 0.0, 0.0),
    )

    # Ожидаемое по формуле из условия:
    # Q = a * Y * (N * r^2 / R^2)
    Q_formula = a * Y * (n_pmts * (pmt_radius ** 2) / (R ** 2))

    # Точная геометрическая оценка доли телесного угла для диска радиуса r:
    # Omega / 4pi = (1 - sqrt(1 - (r/R)^2)) / 2
    frac_exact_one = (1.0 - math.sqrt(1.0 - (pmt_radius / R) ** 2)) / 2.0
    Q_geom_exact = a * Y * n_pmts * frac_exact_one

    print("=== Моделирование события 1 МэВ в центре детектора ===")
    print(f"Y = {Y:.0f} фотонов/МэВ")
    print(f"Число фотонов: {src.n_photons(energy_MeV)}")
    print(f"R = {R} м, N_PMT = {n_pmts}, r = {pmt_radius} м, a = {a}")
    print()
    print(f"Смоделированный полный заряд Q_sim = {Q_sim}")
    print(f"Формула из условия Q = a*Y*(N*r^2/R^2) = {Q_formula:.2f}")
    print(f"Точная геометрическая оценка Q_geom = {Q_geom_exact:.2f}")
    print()

    # Относительное сравнение
    if Q_formula > 0:
        print(f"Отношение Q_sim / Q_formula = {Q_sim / Q_formula:.3f}")
    if Q_geom_exact > 0:
        print(f"Отношение Q_sim / Q_geom    = {Q_sim / Q_geom_exact:.3f}")

    # Статистическая погрешность Пуассона
    if Q_sim > 0:
        print(f"Статистическая погрешность ~ 1/sqrt(Q_sim) = {1.0 / math.sqrt(Q_sim):.3f}")