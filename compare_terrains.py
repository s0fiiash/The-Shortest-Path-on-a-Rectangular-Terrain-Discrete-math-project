"""
A* і Дейкстра (з Numba) на рівнині, пагорбах і горах.
Запуск з кореня репозиторію: python compare_terrains.py
"""

import time
import statistics
from heapq import heappop, heappush
import numpy as np
from numba import njit
import algorithm_numba
from algorithm_numba import decode_to_linear, get_in, heuristic, ways, weight
from test_map_gen import generate_map

SIZE = 2000
MID = SIZE // 2
STEP = 100
SEED = 67
REPEATS = 3
TERRAINS = {
    "Рівнина": {"max_height": 50, "smooth": 30},
    "Пагорби": {"max_height": 1000, "smooth": 30},
    "Гори": {"max_height": 10000, "smooth": 6},
}
POINTS = {
    "З кута в кут": ((0, 0), (SIZE - 1, SIZE - 1)),
    "Один рядок": ((MID, 0), (MID, SIZE - 1)),
    "Близькі точки": ((MID, MID), (MID + SIZE // 20, MID + SIZE // 20)),
}


@njit(cache=True)
def count_processed(start, finish, matrix, step, use_heuristic):
    """
    Скільки клітинок алгоритм дістав з черги.

    >>> count_processed((0, 0), (2, 2), np.zeros((3, 3)), 1, True)
    9
    >>> count_processed((1, 0), (1, 2), np.zeros((3, 3)), 1, True)
    3
    >>> count_processed((1, 0), (1, 2), np.zeros((3, 3)), 1, False)
    6
    """
    n, m, linear_matrix = decode_to_linear(matrix)
    s = get_in(m, start[0], start[1])
    f = get_in(m, finish[0], finish[1])
    dist = np.full(n * m, 1e18)
    vis = np.zeros(n * m, dtype=np.bool_)
    dist[s] = 0.0
    heap = [(0.0, 0.0, s)]
    processed = 0
    while len(heap) > 0:
        _, g, x = heappop(heap)
        if vis[x]:
            continue
        vis[x] = True
        processed += 1
        if x == f:
            break
        for ver in ways(x, n, m):
            if vis[ver]:
                continue
            new_dist = g + weight(step, linear_matrix[x], linear_matrix[ver])
            if new_dist < dist[ver]:
                dist[ver] = new_dist
                h = 0.0
                if use_heuristic:
                    h = heuristic(m, step, linear_matrix, ver, f)
                heappush(heap, (new_dist + h, new_dist, ver))
    return processed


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
    count = count_processed(start, finish, matrix, STEP, use_heuristic)
    return f"{count} ({100 * count / SIZE ** 2:.1f}%)"


def main():
    algorithm_numba.a_star((0, 0), (1, 1), [[0, 0], [0, 0]], 1)  # компіляція Numba
    print(
        f"Карта {SIZE}x{SIZE}, step {STEP}, seed {SEED}, медіана з {REPEATS} запусків\n"
    )
    print(
        "| Рельєф | Точки | A*, с | Дейкстра, с | У скільки разів A* швидший | A* оброблено | Дейкстра оброблено |"
    )
    print("|---|---|---|---|---|---|---|")
    for terrain, parameters in TERRAINS.items():
        matrix = generate_map(SIZE, SIZE, seed=SEED, **parameters)
        for points, (start, finish) in POINTS.items():
            a_star_time = measure(start, finish, matrix, True)
            dijkstra_time = measure(start, finish, matrix, False)
            speedup = dijkstra_time / a_star_time
            a_star_cells = cells(start, finish, matrix, True)
            dijkstra_cells = cells(start, finish, matrix, False)
            print(
                f"| {terrain} | {points} | {a_star_time:.3f} | {dijkstra_time:.3f} | {speedup:.1f} | {a_star_cells} | {dijkstra_cells} |"
            )


__test__ = {"count_processed": count_processed.py_func}


if __name__ == "__main__":
    main()
