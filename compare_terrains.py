"""
A* і Дейкстра (з Numba) на рівнині, пагорбах і горах.
Запуск з кореня репозиторію: python compare_terrains.py
"""

import time
import statistics
import algorithm_numba
from generation_and_tests.test_map_gen import generate_map

SIZE = 2000
MID = SIZE // 2
STEP = 100
SEED = 67
REPEATS = 3
TERRAINS = {
    "Рівнина": "plain",
    "Пагорби": "hills",
    "Гори": "mountains",
}
POINTS = {
    "Один рядок": ((MID, 0), (MID, SIZE - 1)),
    "Близькі точки": ((MID, MID), (MID + SIZE // 20, MID + SIZE // 20)),
}


def measure(start, finish, matrix, use_heuristic):
    """Медіанний час з REPEATS запусків."""
    times = []
    for _ in range(REPEATS):
        started = time.perf_counter()
        algorithm_numba.a_star(start, finish, matrix, STEP, use_heuristic)
        times.append(time.perf_counter() - started)
    return statistics.median(times)


def cells(start, finish, matrix, use_heuristic):
    """Оброблені клітинки: кількість і відсоток."""
    path, length, processed = algorithm_numba.a_star(
        start, finish, matrix, STEP, use_heuristic, return_processed=True
    )
    return f"{processed} ({100 * processed / SIZE ** 2:.1f}%)"


def main():
    algorithm_numba.a_star((0, 0), (1, 1), [[0, 0], [0, 0]], 1)  # компіляція Numba
    print(
        f"Карта {SIZE}x{SIZE}, step {STEP}, seed {SEED}, медіана з {REPEATS} запусків\n"
    )
    print(
        "| Рельєф | Точки | A*, с | Дейкстра, с | У скільки разів A* швидший | A* оброблено | Дейкстра оброблено |"
    )
    print("|---|---|---|---|---|---|---|")
    for terrain, preset in TERRAINS.items():
        matrix = generate_map(SIZE, SIZE, seed=SEED, terrain=preset)
        for points, (start, finish) in POINTS.items():
            a_star_time = measure(start, finish, matrix, True)
            dijkstra_time = measure(start, finish, matrix, False)
            speedup = dijkstra_time / a_star_time
            a_star_cells = cells(start, finish, matrix, True)
            dijkstra_cells = cells(start, finish, matrix, False)
            print(
                f"| {terrain} | {points} | {a_star_time:.3f} | {dijkstra_time:.3f} | {speedup:.1f} | {a_star_cells} | {dijkstra_cells} |"
            )


if __name__ == "__main__":
    main()
