from __future__ import annotations

import math
import random
from typing import Iterator, List, Tuple

Direction = Tuple[float, float, float]
Batch = List[Direction]


def sample_poisson(lam: float, rng: random.Random) -> int:
    """
    Генератор пуассоновской случайной величины со средним lam.
    Для lam <= 30 — точный алгоритм Кнута,
    для lam > 30 — нормальная аппроксимация.
    """
    if lam <= 0.0:
        return 0

    if lam > 30.0:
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


class Source:
    """
    Более умный изотропный источник фотонов.

    Отличия от Задачи 2:
    - число фотонов для события с энергией E разыгрывается по Пуассону
      со средним lambda = Y * E;
    - генерация направлений реализована как генератор (yield);
    - генератор отдаёт батчи по 100 фотонов.
    """

    def __init__(
        self,
        Y: float = 10000.0,
        batch_size: int = 100,
        seed: int | None = None,
    ) -> None:
        if Y < 0:
            raise ValueError("Y должно быть неотрицательным")
        if batch_size <= 0:
            raise ValueError("batch_size должен быть положительным")

        self.Y = Y
        self.batch_size = batch_size
        self._rng = random.Random(seed)

    def mean_photons(self, energy: float) -> float:
        """Ожидаемое число фотонов: lambda = E * Y."""
        if energy < 0:
            raise ValueError("Энергия не может быть отрицательной")
        return self.Y * energy

    def n_photons(self, energy: float) -> int:
        """Случайное число фотонов ~ Poisson(E * Y)."""
        lam = self.mean_photons(energy)
        return sample_poisson(lam, self._rng)

    def _sample_one_direction(self) -> Direction:
        """Одно изотропное единичное направление."""
        cos_theta = self._rng.uniform(-1.0, 1.0)
        sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
        phi = self._rng.uniform(0.0, 2.0 * math.pi)

        ux = sin_theta * math.cos(phi)
        uy = sin_theta * math.sin(phi)
        uz = cos_theta
        return (ux, uy, uz)

    def generate_photons(self, energy: float) -> Iterator[Batch]:
        """
        Генератор фотонов для события с энергией energy (МэВ).

        Разыгрывает N ~ Poisson(Y * E), затем отдаёт направления
        батчами по batch_size (по умолчанию 100) фотонов.
        """
        n = self.n_photons(energy)
        remaining = n

        while remaining > 0:
            size = min(self.batch_size, remaining)
            batch: Batch = [self._sample_one_direction() for _ in range(size)]
            remaining -= size
            yield batch

    # ------------------------------------------------------------------
    # Совместимость с Задачами 3–4:
    # старый интерфейс, возвращающий плоский список направлений
    # ------------------------------------------------------------------
    def sample_directions(self, energy: float) -> List[Direction]:
        directions: List[Direction] = []
        for batch in self.generate_photons(energy):
            directions.extend(batch)
        return directions


# ============================================================
# Демонстрация и проверка свойств (Задача 5)
# ============================================================
if __name__ == "__main__":
    Y = 10000.0
    src = Source(Y=Y, batch_size=100, seed=42)

    # 1. Проверка батчей и генератора
    energy = 0.05  # МэВ -> lambda = 500
    batches = list(src.generate_photons(energy))

    sizes = [len(b) for b in batches]
    total = sum(sizes)

    print("=== Проверка генератора и батчей ===")
    print(f"Энергия E = {energy} МэВ, lambda = {src.mean_photons(energy):.1f}")
    print(f"Всего фотонов: {total}")
    print(f"Число батчей: {len(batches)}")
    print(f"Размеры батчей: первые={sizes[:3]}, последние={sizes[-3:]}")
    assert all(s == 100 for s in sizes[:-1]), "Все батчи кроме последнего должны быть по 100"
    assert sizes[-1] <= 100, "Последний батч не больше 100"

    # 2. Проверка статистики Пуассона
    n_events = 2000
    energy_test = 1.0  # lambda = 10000
    counts = [src.n_photons(energy_test) for _ in range(n_events)]

    mean_n = sum(counts) / n_events
    var_n = sum((x - mean_n) ** 2 for x in counts) / (n_events - 1)

    lam = src.mean_photons(energy_test)
    print("\n=== Проверка статистики Пуассона ===")
    print(f"lambda (E*Y) = {lam:.1f}")
    print(f"Выборочное среднее = {mean_n:.1f}")
    print(f"Выборочная дисперсия = {var_n:.1f}")
    print(f"Относительное отклонение среднего: {(mean_n - lam) / lam * 100:+.3f}%")
    print("Для Пуассона среднее ≈ дисперсия ≈ lambda.")

    # 3. Проверка изотропности (по малому числу фотонов для наглядности)
    small_batches = list(src.generate_photons(0.001))  # lambda = 10
    dirs = [d for b in small_batches for d in b]
    if dirs:
        mean_x = sum(d[0] for d in dirs) / len(dirs)
        mean_y = sum(d[1] for d in dirs) / len(dirs)
        mean_z = sum(d[2] for d in dirs) / len(dirs)
        mean_len = sum(math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2) for d in dirs) / len(dirs)
        print("\n=== Проверка изотропности (малая выборка) ===")
        print(f"Число фотонов: {len(dirs)}")
        print(f"Средний вектор: ({mean_x:+.3f}, {mean_y:+.3f}, {mean_z:+.3f}) (ожидается ~0)")
        print(f"Средняя длина: {mean_len:.6f} (ожидается 1)")