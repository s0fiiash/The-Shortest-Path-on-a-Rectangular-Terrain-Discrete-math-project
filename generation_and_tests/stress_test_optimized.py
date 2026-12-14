"""
Стрес-тест швидкої версії алгоритму (algorithm_numba.py, Numba).

Те саме, що stress_test_first.py, і ще:
  - перший виклик (Numba компілює) проти другого;
  - три типи рельєфу і два режими: найкоротший і найшвидший шлях;
  - карта 5000x5000: генерація + пошук мають вкластися в 15 с.

Запуск з кореня репозиторію:
    python3 generation_and_tests/stress_test_optimized.py
"""

import math
import os
import statistics
import sys
import time

# algorithm.py і algorithm_numba.py лежать на рівень вище, у корені репозиторію
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import algorithm  # noqa: E402  (чистий Python, для перевірки)
from algorithm_numba import a_star  # noqa: E402
from test_map_gen import generate_map  # noqa: E402


RUN_HEAVY = True   # False - без карт 2000 і 5000, щоб тест пройшов швидко
REPEATS = 3        # скільки разів міряємо, потім беремо медіану
LIMIT = 15         # ліміт на 5000x5000, секунд
TERRAINS = [None, "plain", "hills", "mountains"]   # None - стара генерація


def run(matrix, start, finish, step, heuristic=True, fastest=False):
    """Один запуск a_star: час, довжина, клітинок у шляху, скільки оброблено."""
    t0 = time.perf_counter()
    path, length, processed = a_star(start, finish, matrix, step,
                                     use_heuristic=heuristic,
                                     find_fastest=fastest,
                                     return_processed=True)
    t1 = time.perf_counter()
    return {
        "time": t1 - t0,
        "length": length,
        "cells": len(path),
        "processed": processed,
    }


def compare(matrix, start, finish, step, fastest=False, repeats=REPEATS):
    """A* і Дейкстра на одній карті; час - медіана з repeats запусків."""
    a_times = []
    b_times = []
    for _ in range(repeats):
        a = run(matrix, start, finish, step, True, fastest)    # A*
        b = run(matrix, start, finish, step, False, fastest)   # Дейкстра
        a_times.append(a["time"])
        b_times.append(b["time"])
    a["time"] = statistics.median(a_times)
    b["time"] = statistics.median(b_times)
    return a, b


def processed_text(r, total):
    percent = r["processed"] / total * 100
    return f"{r['processed']} ({percent:.1f}%)"


def print_pair(label, a, b, total):
    """Друкує результат A* і Дейкстри; повертає True, якщо довжини збіглись."""
    print(label)
    print(f"  A*:       довжина {a['length']}, клітинок {a['cells']}, "
          f"оброблено {processed_text(a, total)}, {a['time']:.4f} с")
    print(f"  Дейкстра: довжина {b['length']}, клітинок {b['cells']}, "
          f"оброблено {processed_text(b, total)}, {b['time']:.4f} с")
    same = math.isclose(a["length"], b["length"], rel_tol=1e-9)
    if same:
        print("  довжини збіглись")
    else:
        print("  ДОВЖИНИ РІЗНІ, щось не так з евристикою!")
    return same


def first_call():
    print("\n=== 0. Перший виклик проти другого ===")
    # при першому виклику Numba перекладає код у машинний (або бере його з кешу)
    t0 = time.perf_counter()
    a_star((0, 0), (1, 1), [[0, 0], [0, 0]], 1)
    t1 = time.perf_counter()
    a_star((0, 0), (1, 1), [[0, 0], [0, 0]], 1)
    t2 = time.perf_counter()
    print(f"перший виклик: {t1 - t0:.4f} с")
    print(f"другий виклик: {(t2 - t1) * 1000000:.0f} мкс")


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
    total = 0
    for step, start, finish, seed in cases:
        mat = generate_map(n, n, seed=seed)
        for fastest in [False, True]:
            mode = "найшвидший" if fastest else "найкоротший"
            a, b = compare(mat, start, finish, step, fastest, repeats=1)
            same = print_pair(f"{mode}: step={step}, {start} -> {finish}, seed={seed}",
                              a, b, n * n)
            # та сама задача на чистому Python (algorithm.py)
            py_length = algorithm.a_star(start, finish, mat.tolist(), step,
                                         find_fastest=fastest)[1]
            same_py = math.isclose(a["length"], py_length, rel_tol=1e-9)
            if same_py:
                print(f"  algorithm.py: {py_length} - збіглось")
            else:
                print(f"  algorithm.py: {py_length} - НЕ ЗБІГЛОСЬ")
            total += 1
            if same and same_py:
                good += 1
    print(f"\nзбіглось {good} з {total}")


def time_generation():
    print("\n=== 2. Швидкість generate_map ===")
    sizes = [5, 100, 1000]
    if RUN_HEAVY:
        sizes += [2000, 5000]
    for terrain in TERRAINS:
        for n in sizes:
            t0 = time.perf_counter()
            generate_map(n, n, terrain=terrain)
            t1 = time.perf_counter()
            print(f"terrain={terrain}, {n}x{n}: {t1 - t0:.4f} с")


def time_a_star():
    print("\n=== 3. Швидкість a_star (step=100, кут у кут) ===")
    sizes = [50, 100, 250, 500, 1000]
    if RUN_HEAVY:
        sizes += [2000, 5000]
    for n in sizes:
        mat = generate_map(n, n)
        repeats = 1 if n == 5000 else REPEATS
        a, b = compare(mat, (0, 0), (n - 1, n - 1), 100, repeats=repeats)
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
    mat = generate_map(n, n)
    pairs = [
        ("кут у кут", (0, 0), (n - 1, n - 1)),
        ("один рядок", (n // 2, 0), (n // 2, n - 1)),
        ("близькі точки", (0, 0), (50, 50)),
    ]
    for name, start, finish in pairs:
        a, b = compare(mat, start, finish, 100)
        print_pair(f"{name}: {start} -> {finish}", a, b, n * n)


def test_numpy_vs_list():
    print("\n=== 6. numpy-масив проти списку (500x500, step=100) ===")
    n = 500
    mat_np = generate_map(n, n)
    mat_list = mat_np.tolist()
    times_np = []
    times_list = []
    for i in range(REPEATS):
        r1 = run(mat_np, (0, 0), (n - 1, n - 1), 100)
        r2 = run(mat_list, (0, 0), (n - 1, n - 1), 100)
        times_np.append(r1["time"])
        times_list.append(r2["time"])
        print(f"  спроба {i + 1}: numpy {r1['time']:.4f} с, список {r2['time']:.4f} с")
    print(f"numpy:  медіана {statistics.median(times_np):.4f} с")
    print(f"список: медіана {statistics.median(times_list):.4f} с")


def test_terrains():
    print("\n=== 7. Рельєфи і режими (кут у кут, step=100) ===")
    sizes = [1000]
    if RUN_HEAVY:
        sizes += [2000, 5000]
    for n in sizes:
        for terrain in TERRAINS[1:]:          # без старої генерації
            mat = generate_map(n, n, terrain=terrain)
            for fastest in [False, True]:
                mode = "найшвидший" if fastest else "найкоротший"
                repeats = 1 if n == 5000 else REPEATS
                a, b = compare(mat, (0, 0), (n - 1, n - 1), 100, fastest, repeats)
                print_pair(f"N={n}, {terrain}, {mode}", a, b, n * n)


def test_5000():
    print(f"\n=== 8. 5000x5000: генерація + пошук, ліміт {LIMIT} с ===")
    for terrain in TERRAINS:
        for fastest in [False, True]:
            mode = "найшвидший" if fastest else "найкоротший"
            t0 = time.perf_counter()
            mat = generate_map(5000, 5000, terrain=terrain)
            t1 = time.perf_counter()
            a_star((0, 0), (4999, 4999), mat, 100, find_fastest=fastest)
            t2 = time.perf_counter()
            total = t2 - t0
            result = "OK" if total <= LIMIT else "ПОНАД ЛІМІТ"
            print(f"terrain={terrain}, {mode}: генерація {t1 - t0:.2f} с, "
                  f"пошук {t2 - t1:.2f} с, разом {total:.2f} с -> {result}")


def main():
    started = time.perf_counter()
    try:
        first_call()
        check_correctness()
        time_generation()
        time_a_star()
        test_step()
        test_points()
        test_numpy_vs_list()
        test_terrains()
        if RUN_HEAVY:
            test_5000()
    except KeyboardInterrupt:
        print("\nзупинено через Ctrl+C")
    print(f"\nусього {time.perf_counter() - started:.1f} с")


if __name__ == "__main__":
    main()
