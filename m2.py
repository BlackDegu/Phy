import math
import random
from typing import List, Tuple


class Source:
    """Изотропный источник фотонов с линейным выходом по энергии."""

    def __init__(self, Y: float = 10000.0, seed: int | None = None) -> None:
        """
        Параметры:
        ----------
        Y : float
            Коэффициент выхода фотонов, фотонов/МэВ (по умолчанию 10000).
        seed : int | None
            Начальное значение для воспроизводимости генерации.
        """
        if Y < 0:
            raise ValueError("Y должно быть неотрицательным")
        self.Y = Y
        self._rng = random.Random(seed)

    def n_photons(self, energy: float) -> int:
        """Вычисляет число фотонов для события с энергией E (МэВ)."""
        if energy < 0:
            raise ValueError("Энергия не может быть отрицательной")
        # Линейный выход; для физической модели можно использовать пуассоновское распределение.
        # Здесь используем точное округление среднего:
        return int(round(self.Y * energy))
        # Альтернатива для учёта статистических флуктуаций:
        # return self._rng.poisson(self.Y * energy)

    def sample_directions(self, energy: float) -> List[Tuple[float, float, float]]:
        """
        Разыгрывает начальные направления фотонов для события с энергией E.

        Предположения:
        - свет излучается изотропно (равномерно по телесному углу);
        - выход фотонов линеен по энергии: N = Y * E.

        Возвращает:
        -----------
        list of (ux, uy, uz) — единичные векторы направлений.
        """
        n = self.n_photons(energy)
        directions: List[Tuple[float, float, float]] = []
        rng = self._rng

        for _ in range(n):
            # Равномерное распределение по сфере:
            # cos(theta) ~ U[-1, 1], phi ~ U[0, 2*pi)
            cos_theta = rng.uniform(-1.0, 1.0)
            sin_theta = math.sqrt(max(0.0, 1.0 - cos_theta * cos_theta))
            phi = rng.uniform(0.0, 2.0 * math.pi)

            ux = sin_theta * math.cos(phi)
            uy = sin_theta * math.sin(phi)
            uz = cos_theta
            directions.append((ux, uy, uz))

        return directions

    # Удобный псевдоним (если в задании ожидается другое имя метода)
    def generate_photons(self, energy: float) -> List[Tuple[float, float, float]]:
        return self.sample_directions(energy)


if __name__ == "__main__":
    source = Source(Y=10000.0, seed=42)

    E = 0.001  # МэВ = 1 кэВ -> 10 фотонов (чтобы демонстрация была быстрой)
    dirs = source.sample_directions(E)
    print(f"Энергия E = {E} МэВ, фотонов: {len(dirs)}")
    for i, d in enumerate(dirs, 1):
        print(f"  {i}: ({d[0]:+.4f}, {d[1]:+.4f}, {d[2]:+.4f})")

    # Проверка изотропности и линейности на выборке
    E_test = 0.001
    sample = source.sample_directions(E_test)
    if sample:
        mean_z = sum(d[2] for d in sample) / len(sample)
        mean_len = sum(math.sqrt(sum(c*c for c in d)) for d in sample) / len(sample)
        print(f"\nСреднее z: {mean_z:.4f} (должно быть ~0)")
        print(f"Средняя длина вектора: {mean_len:.6f} (должно быть 1)")