import math
import os
import statistics
import sys
import time

# algorithm.py лежить на рівень вище, у корені репозиторію
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from test_map_gen import generate_map  # noqa: E402
from algorithm import a_star  # noqa: E402


RUN_HEAVY = False

REPEATS = 6


def run(matrix, start, finish, step, heuristic=True):


    t0 = time.perf_counter()
    result = a_star(start, finish, matrix, step, use_heuristic=heuristic)
    t1 = time.perf_counter()

    processed = None
    if len(result) > 2:
        processed = result[2]

    return {
        "time": t1 - t0,
        "length": result[1],
        "cells": len(result[0]),
        "processed": processed,
    }


def processed_text(r, total):

    if r["processed"] is None:
        return "-"
    percent = r["processed"] / total * 100
    return f"{r['processed']} ({percent:.1f}%)"


def print_pair(label, a, b, total):
    print(label)
    print(f"  A*:       довжина {a['length']}, клітинок {a['cells']}, "
          f"оброблено {processed_text(a, total)}, {a['time']:.4f} с")
    print(f"  Дейкстра: довжина {b['length']}, клітинок {b['cells']}, "
          f"оброблено {processed_text(b, total)}, {b['time']:.4f} с")
    if math.isclose(a["length"], b["length"], rel_tol=1e-9):
        print("  довжини збіглись")
    else:
        print("  ДОВЖИНИ РІЗНІ, щось не так з евристикою!")


def compare(matrix, start, finish, step):
    """Запускає A* і дейкстру на одній карті, повертає обидва результати."""
    a = run(matrix, start, finish, step, True)
    b = run(matrix, start, finish, step, False)
    return a, b


def check_correctness():
    print("\n=== 1. Чи збігаються довжини (карта 50x50) ===")
    n = 50
    cases = [
        (100, (0, 0), (49, 49), 67),
        (1, (0, 0), (49, 49), 67),
        (10000, (0, 0), (49, 49), 67),
        (100, (0, 49), (49, 0), 67),
        (100, (0, 49), (0, 49), 67),
        (100, (27, 4), (43, 11), 67),
        (100, (0, 0), (49, 49), 1234),
        (100, (0, 0), (49, 49), 676),
        (100, (0, 0), (49, 49), 1),
    ]
    good = 0
    for step, start, finish, seed in cases:
        mat = generate_map(n, n, seed=seed)
        a, b = compare(mat, start, finish, step)
        label = f"step={step}, {start} -> {finish}, seed={seed}"
        print_pair(label, a, b, n * n)
        if math.isclose(a["length"], b["length"], rel_tol=1e-9):
            good += 1
    print(f"\nзбіглось {good} з {len(cases)}")



def time_generation():
    print("\n=== 2. Швидкість generate_map ===")
    sizes = [5, 100, 1000]
    if RUN_HEAVY:
        sizes.append(5000)
    for n in sizes:
        t0 = time.perf_counter()
        generate_map(n, n)
        t1 = time.perf_counter()
        print(f"{n}x{n}: {t1 - t0:.4f} с")



def time_a_star():
    print("\n=== 3. Швидкість a_star (step=100, кут у кут) ===")
    sizes = [100, 250, 500, 1000]
    if RUN_HEAVY:
        sizes += [2000, 5000]
    step = 100
    for n in sizes:
        mat = generate_map(n, n)
        a, b = compare(mat, (0, 0), (n - 1, n - 1), step)
        print_pair(f"N={n}", a, b, n * n)



def test_step():
    print("\n=== 4. Вплив step (500x500, кут у кут) ===")
    n = 500
    mat = generate_map(n, n)
    for step in [1, 100, 10000]:
        a, b = compare(mat, (0, 0), (n - 1, n - 1), step)
        print_pair(f"step={step}", a, b, n * n)



def test_points():
    print("\n=== 5. Вплив положення точок (500x500, step=100) ===")
    n = 500
    step = 100
    mat = generate_map(n, n)
    pairs = [
        ("кут у кут", (0, 0), (n - 1, n - 1)),
        ("один рядок", (n // 2, 0), (n // 2, n - 1)),
        ("близькі точки", (0, 0), (50, 50)),
    ]
    for name, start, finish in pairs:
        a, b = compare(mat, start, finish, step)
        print_pair(f"{name}: {start} -> {finish}", a, b, n * n)



def test_numpy_vs_list():
    print("\n=== 6. numpy-масив проти списку (500x500, step=100) ===")
    n = 500
    step = 100
    mat_np = generate_map(n, n)
    if not hasattr(mat_np, "tolist"):
        print("generate_map вже повертає список, порівнювати нема з чим.")
        print("Верни в generate_map 'return M * max_height' (без .tolist()).")
        return
    mat_list = mat_np.tolist()

    times_np = []
    times_list = []
    for i in range(REPEATS):
        r1 = run(mat_np, (0, 0), (n - 1, n - 1), step)
        r2 = run(mat_list, (0, 0), (n - 1, n - 1), step)
        times_np.append(r1["time"])
        times_list.append(r2["time"])
        print(f"  спроба {i + 1}: numpy {r1['time']:.4f} с, список {r2['time']:.4f} с")

    print(f"numpy:  мін {min(times_np):.4f}, медіана {statistics.median(times_np):.4f}, "
          f"макс {max(times_np):.4f}")
    print(f"список: мін {min(times_list):.4f}, медіана {statistics.median(times_list):.4f}, "
          f"макс {max(times_list):.4f}")


def main():
    try:
        check_correctness()
        time_generation()
        time_a_star()
        test_step()
        test_points()
        test_numpy_vs_list()
    except KeyboardInterrupt:
        print("\nзупинено через Ctrl+C")


if __name__ == "__main__":
    main()
