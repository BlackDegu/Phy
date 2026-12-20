import random
import time
from collections import defaultdict, deque

# Свойства частиц (масса в МэВ, время жизни в с)
particle_properties = {
    'pi+': {'mass': 139.57, 'lifetime': 2.6e-8},
    'K+': {'mass': 493.677, 'lifetime': 1.238e-8},
    'mu+': {'mass': 105.658, 'lifetime': 2.197e-6}
}

def make_random_generator(seed):
    rng = random.Random(seed)
    def random_generator():
        return rng.random()
    return random_generator

def timer(func):
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        print(f"{func.__name__}: {elapsed:.4f} c")
        return result
    return wrapper

@timer
def generate_neutrino_events(n, rng):
    events = []
    for _ in range(n):
        # Выбор родителя
        if rng() < 0.7:
            parent = 'pi+'
            parent_mass = particle_properties[parent]['mass']
            # pi+ -> mu+ + nu_mu (100%)
            neutrino_type = 'nu_mu'
        else:
            parent = 'K+'
            parent_mass = particle_properties[parent]['mass']
            # K+ -> mu+ + nu_mu (63%) или e+ + nu_e (5%) - упростим: 63% nu_mu, иначе nu_e
            if rng() < 0.63:
                neutrino_type = 'nu_mu'
            else:
                neutrino_type = 'nu_e'
        # Энергия родителя от 1 до 10 ГэВ -> МэВ
        parent_energy = rng() * 9000 + 1000  # МэВ
        # Упрощенная энергия нейтрино: доля от энергии родителя (например, 0.5)
        neutrino_energy = parent_energy * 0.5 * (0.8 + 0.4 * rng())  # случайная доля
        event = {
            'parent': parent,
            'parent_energy': parent_energy,
            'neutrino_type': neutrino_type,
            'neutrino_energy': neutrino_energy
        }
        events.append(event)
    return events

# Генерация
rng = make_random_generator(42)
events = generate_neutrino_events(1000, rng)

# Группировка по типу нейтрино
events_by_type = defaultdict(list)
for ev in events:
    events_by_type[ev['neutrino_type']].append(ev['neutrino_energy'])

# Уникальные родители
unique_parents = set(ev['parent'] for ev in events)

# Последние 5 событий
last_events = deque(maxlen=5)
for ev in events[-5:]:
    last_events.append(ev)

# Статистика
print(f"Всего событий: {len(events)}")
for ntype, energies in events_by_type.items():
    avg_energy = sum(energies) / len(energies)
    print(f"{ntype}: {len(energies)} событий, средняя энергия {avg_energy:.2f} МэВ")
print(f"Уникальные родительские частицы: {unique_parents}")
print("Последние 5 событий:")
for ev in last_events:
    print(ev)