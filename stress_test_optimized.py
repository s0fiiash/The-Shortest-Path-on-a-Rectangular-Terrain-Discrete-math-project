"""
Стрес-тест оптимізованої версії (algorithm_numba.py, Numba JIT).

Повторює всі сценарії stress_test_first.py (ті самі розміри, step, точки, seed),
а також:
  - час JIT-компіляції (холодний старт) проти теплого запуску;
  - генерацію карти для plain / hills / mountains;
  - рельєфи на великих картах і обидва режими пошуку (найкоротший і найшвидший);
  - повний прогін 5000x5000 (генерація + пошук) з лімітом 15 с.

Запуск з кореня репозиторію:
    python stress_test_optimized.py           # усе, разом з 2000 і 5000
    python stress_test_optimized.py --light   # без 2000 і 5000 (швидко)

Результати друкуються і зберігаються в stress_results_optimized.json.
"""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

T_IMPORT = time.perf_counter()
import numpy as np  # noqa: E402

import algorithm_numba  # noqa: E402
from algorithm_numba import a_star  # noqa: E402
from test_map_gen import generate_map  # noqa: E402

IMPORT_TIME = time.perf_counter() - T_IMPORT

RUN_HEAVY = True
REPEATS = 3          # скільки разів міряємо a_star (беремо медіану)
REPEATS_LIST = 6     # як у першому тесті для numpy проти списку
LIMIT_5000 = 15.0    # с, ліміт на повний прогін 5000x5000
TERRAINS = ("plain", "hills", "mountains")

RESULTS = {}


def run(matrix, start, finish, step, heuristic=True, fastest=False):
    t0 = time.perf_counter()
    path, value, processed = a_star(start, finish, matrix, step,
                                    use_heuristic=heuristic, find_fastest=fastest,
                                    return_processed=True)
    t1 = time.perf_counter()
    return {
        "time": t1 - t0,
        "length": float(value),
        "cells": len(path),
        "processed": int(processed),
    }


def run_median(matrix, start, finish, step, heuristic=True, fastest=False, repeats=REPEATS):
    """Кілька запусків, час = медіана, решта з першого запуску."""
    rs = [run(matrix, start, finish, step, heuristic, fastest) for _ in range(repeats)]
    r = dict(rs[0])
    r["times"] = [x["time"] for x in rs]
    r["time"] = statistics.median(r["times"])
    return r


def processed_text(r, total):
    percent = r["processed"] / total * 100
    return f"{r['processed']} ({percent:.1f}%)"


def print_pair(label, a, b, total):
    print(label)
    print(f"  A*:       довжина {a['length']}, клітинок {a['cells']}, "
          f"оброблено {processed_text(a, total)}, {a['time']:.4f} с")
    print(f"  Дейкстра: довжина {b['length']}, клітинок {b['cells']}, "
          f"оброблено {processed_text(b, total)}, {b['time']:.4f} с")
    same = math.isclose(a["length"], b["length"], rel_tol=1e-9)
    print("  довжини збіглись" if same else "  ДОВЖИНИ РІЗНІ, щось не так з евристикою!")
    return same


def compare(matrix, start, finish, step, fastest=False, repeats=REPEATS):
    a = run_median(matrix, start, finish, step, True, fastest, repeats)
    b = run_median(matrix, start, finish, step, False, fastest, repeats)
    return a, b


# ---------------------------------------------------------------- 0. JIT
COLD_SNIPPET = r"""
import sys, time, json
t0 = time.perf_counter()
sys.path.insert(0, {here!r})
from algorithm_numba import a_star
t1 = time.perf_counter()
a_star((0, 0), (1, 1), [[0, 0], [0, 0]], 1)
t2 = time.perf_counter()
a_star((0, 0), (1, 1), [[0, 0], [0, 0]], 1)
t3 = time.perf_counter()
print(json.dumps({{"import": t1 - t0, "first": t2 - t1, "second": t3 - t2}}))
"""


def jit_subprocess(cache_dir):
    env = dict(os.environ, NUMBA_CACHE_DIR=cache_dir)
    out = subprocess.run([sys.executable, "-c", COLD_SNIPPET.format(here=HERE)],
                         env=env, capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def time_jit():
    print("\n=== 0. JIT: холодний старт проти теплого запуску ===")
    with tempfile.TemporaryDirectory() as cache:
        cold = jit_subprocess(cache)      # порожній кеш: справжня компіляція
        cached = jit_subprocess(cache)    # кеш на диску вже є (cache=True)
    print(f"порожній кеш Numba:  імпорт {cold['import']:.3f} с, перший виклик "
          f"(компіляція) {cold['first']:.3f} с, другий виклик {cold['second'] * 1e6:.0f} мкс")
    print(f"кеш на диску:        імпорт {cached['import']:.3f} с, перший виклик "
          f"(завантаження з кешу) {cached['first']:.3f} с, другий виклик {cached['second'] * 1e6:.0f} мкс")

    # перший виклик у цьому процесі (кеш у __pycache__ або компіляція)
    t0 = time.perf_counter()
    a_star((0, 0), (1, 1), [[0, 0], [0, 0]], 1)
    first_here = time.perf_counter() - t0

    # перший і другий запуск на 1000x1000 у свіжому процесі з порожнім кешем
    snippet = (
        "import sys,time,json;sys.path.insert(0,%r);"
        "from algorithm_numba import a_star;from test_map_gen import generate_map;"
        "M=generate_map(1000,1000);r=[]\n"
        "for _ in range(3):\n"
        " t=time.perf_counter();a_star((0,0),(999,999),M,100);r.append(time.perf_counter()-t)\n"
        "print(json.dumps(r))" % HERE
    )
    with tempfile.TemporaryDirectory() as cache:
        env = dict(os.environ, NUMBA_CACHE_DIR=cache)
        out = subprocess.run([sys.executable, "-c", snippet], env=env,
                             capture_output=True, text=True, check=True)
    runs_1000 = json.loads(out.stdout.strip().splitlines()[-1])
    print(f"1000x1000, порожній кеш: 1-й запуск {runs_1000[0]:.4f} с (з компіляцією), "
          f"2-й {runs_1000[1]:.4f} с, 3-й {runs_1000[2]:.4f} с")
    RESULTS["jit"] = {"cold": cold, "cached": cached, "first_call_here": first_here,
                      "import_here": IMPORT_TIME, "runs_1000_cold_process": runs_1000}


# ---------------------------------------------------------------- 1. коректність
def check_correctness():
    print("\n=== 1. Чи збігаються довжини (карта 50x50) ===")
    import algorithm  # чистий Python, з ним теж порівнюємо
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
    rows = []
    good = 0
    total = 0
    for step, start, finish, seed in cases:
        mat = generate_map(n, n, seed=seed)
        row = {"step": step, "start": start, "finish": finish, "seed": seed}
        for mode in (False, True):
            a, b = compare(mat, start, finish, step, fastest=mode, repeats=1)
            py = algorithm.a_star(start, finish, mat.tolist(), step, find_fastest=mode)[1]
            tag = "fastest" if mode else "shortest"
            label = f"{tag}: step={step}, {start} -> {finish}, seed={seed}"
            same = print_pair(label, a, b, n * n)
            same_py = math.isclose(a["length"], float(py), rel_tol=1e-9)
            print(f"  чистий Python (algorithm.py): {py} -> "
                  f"{'збіглось' if same_py else 'НЕ ЗБІГЛОСЬ'}")
            total += 1
            good += same and same_py
            row[tag] = {"astar": a["length"], "dijkstra": b["length"], "python": float(py),
                        "cells": a["cells"], "same": bool(same and same_py)}
        rows.append(row)
    print(f"\nзбіглось {good} з {total}")
    RESULTS["correctness"] = {"rows": rows, "good": int(good), "total": total}


# ---------------------------------------------------------------- 2. генерація
def time_generation():
    print("\n=== 2. Швидкість generate_map ===")
    sizes = [5, 100, 1000]
    if RUN_HEAVY:
        sizes += [2000, 5000]
    out = {}
    for terrain in (None,) + TERRAINS:
        out[str(terrain)] = {}
        for n in sizes:
            reps = 1 if n >= 2000 else 3
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                M = generate_map(n, n, terrain=terrain)
                ts.append(time.perf_counter() - t0)
            out[str(terrain)][n] = {"time": statistics.median(ts), "times": ts,
                                    "range": float(M.max() - M.min())}
            print(f"terrain={terrain}, {n}x{n}: {statistics.median(ts):.4f} с "
                  f"(заміри: {', '.join(f'{t:.4f}' for t in ts)})")
    RESULTS["generation"] = out


# ---------------------------------------------------------------- 3. a_star
def time_a_star():
    print("\n=== 3. Швидкість a_star (step=100, кут у кут) ===")
    sizes = [50, 100, 250, 500, 1000]
    if RUN_HEAVY:
        sizes += [2000, 5000]
    step = 100
    out = {}
    for n in sizes:
        mat = generate_map(n, n)
        reps = 1 if n == 5000 else REPEATS
        a, b = compare(mat, (0, 0), (n - 1, n - 1), step, repeats=reps)
        same = print_pair(f"N={n}", a, b, n * n)
        out[n] = {"astar": a, "dijkstra": b, "same": same}
    RESULTS["a_star"] = out


# ---------------------------------------------------------------- 4. step
def test_step():
    print("\n=== 4. Вплив step (500x500, кут у кут) ===")
    n = 500
    mat = generate_map(n, n)
    out = {}
    for step in [1, 100, 10000]:
        a, b = compare(mat, (0, 0), (n - 1, n - 1), step)
        same = print_pair(f"step={step}", a, b, n * n)
        out[step] = {"astar": a, "dijkstra": b, "same": same}
    RESULTS["step"] = out


# ---------------------------------------------------------------- 5. точки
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
    out = {}
    for name, start, finish in pairs:
        a, b = compare(mat, start, finish, step)
        same = print_pair(f"{name}: {start} -> {finish}", a, b, n * n)
        out[name] = {"start": start, "finish": finish, "astar": a, "dijkstra": b, "same": same}
    RESULTS["points"] = out


# ---------------------------------------------------------------- 6. numpy/список
def test_numpy_vs_list():
    print("\n=== 6. numpy-масив проти списку (500x500, step=100) ===")
    n = 500
    step = 100
    mat_np = generate_map(n, n)
    mat_list = mat_np.tolist()

    times_np = []
    times_list = []
    for i in range(REPEATS_LIST):
        r1 = run(mat_np, (0, 0), (n - 1, n - 1), step)
        r2 = run(mat_list, (0, 0), (n - 1, n - 1), step)
        times_np.append(r1["time"])
        times_list.append(r2["time"])
        print(f"  спроба {i + 1}: numpy {r1['time']:.4f} с, список {r2['time']:.4f} с")

    print(f"numpy:  мін {min(times_np):.4f}, медіана {statistics.median(times_np):.4f}, "
          f"макс {max(times_np):.4f}")
    print(f"список: мін {min(times_list):.4f}, медіана {statistics.median(times_list):.4f}, "
          f"макс {max(times_list):.4f}")
    t0 = time.perf_counter()
    np.ascontiguousarray(mat_list, dtype=np.float64)
    conv = time.perf_counter() - t0
    print(f"перетворення списку 500x500 у масив: {conv:.4f} с")
    RESULTS["numpy_vs_list"] = {"numpy": times_np, "list": times_list,
                                "length": r1["length"], "processed": r1["processed"],
                                "conversion": conv}


# ---------------------------------------------------------------- 7. рельєфи і режими
def test_terrains():
    print("\n=== 7. Рельєфи і режими пошуку (кут у кут, step=100) ===")
    sizes = [1000]
    if RUN_HEAVY:
        sizes += [2000, 5000]
    step = 100
    out = {}
    for n in sizes:
        out[n] = {}
        for terrain in TERRAINS:
            t0 = time.perf_counter()
            mat = generate_map(n, n, terrain=terrain)
            gen = time.perf_counter() - t0
            out[n][terrain] = {"gen": gen}
            for fastest in (False, True):
                reps = 1 if n == 5000 else REPEATS
                a, b = compare(mat, (0, 0), (n - 1, n - 1), step, fastest, reps)
                tag = "fastest" if fastest else "shortest"
                same = print_pair(f"N={n}, {terrain}, {tag} (генерація {gen:.3f} с)",
                                  a, b, n * n)
                out[n][terrain][tag] = {"astar": a, "dijkstra": b, "same": same}
    RESULTS["terrains"] = out


# ---------------------------------------------------------------- 8. 5000x5000 повністю
FULL_SNIPPET = r"""
import sys, time, json
T0 = time.perf_counter()
sys.path.insert(0, {here!r})
from algorithm_numba import a_star
from test_map_gen import generate_map
t1 = time.perf_counter()
M = generate_map(5000, 5000, terrain={terrain!r})
t2 = time.perf_counter()
path, value = a_star((0, 0), (4999, 4999), M, 100, find_fastest={fastest!r})
t3 = time.perf_counter()
print(json.dumps({{"import": t1 - T0, "gen": t2 - t1, "search": t3 - t2,
                  "total": t3 - T0, "value": value, "cells": len(path)}}))
"""


def full_run_5000():
    print(f"\n=== 8. Повний прогін 5000x5000 в окремому процесі (ліміт {LIMIT_5000:.0f} с) ===")
    out = []
    with tempfile.TemporaryDirectory() as cache:
        for terrain in (None,) + TERRAINS:
            for fastest in (False, True):
                env = dict(os.environ, NUMBA_CACHE_DIR=cache)
                cold = not out  # перший процес компілює з нуля, далі кеш на диску
                t0 = time.perf_counter()
                res = subprocess.run(
                    [sys.executable, "-c",
                     FULL_SNIPPET.format(here=HERE, terrain=terrain, fastest=fastest)],
                    env=env, capture_output=True, text=True, check=True)
                wall = time.perf_counter() - t0
                r = json.loads(res.stdout.strip().splitlines()[-1])
                r.update({"terrain": str(terrain), "fastest": fastest, "wall": wall,
                          "cold_cache": cold, "ok": wall <= LIMIT_5000})
                out.append(r)
                print(f"terrain={terrain}, {'fastest' if fastest else 'shortest'}"
                      f"{' (порожній кеш Numba)' if cold else ''}: імпорт {r['import']:.2f} с, "
                      f"генерація {r['gen']:.2f} с, пошук {r['search']:.2f} с, "
                      f"усього процес {wall:.2f} с -> {'OK' if r['ok'] else 'ПОНАД ЛІМІТ'}")
    RESULTS["full_5000"] = out
    if not all(r["ok"] for r in out):
        print("УВАГА: не всі прогони 5000x5000 вклалися в ліміт")


def main():
    global RUN_HEAVY
    p = argparse.ArgumentParser(description="Стрес-тест algorithm_numba.py")
    p.add_argument("--light", action="store_true", help="без карт 2000 і 5000")
    p.add_argument("--json", default=os.path.join(HERE, "stress_results_optimized.json"))
    args = p.parse_args()
    RUN_HEAVY = not args.light

    import numba
    import platform
    RESULTS["env"] = {"python": sys.version.split()[0], "numpy": np.__version__,
                      "numba": numba.__version__, "machine": platform.machine(),
                      "platform": platform.platform(),
                      "date": time.strftime("%Y-%m-%d %H:%M")}
    print("середовище:", RESULTS["env"])
    started = time.perf_counter()
    try:
        time_jit()
        check_correctness()
        time_generation()
        time_a_star()
        test_step()
        test_points()
        test_numpy_vs_list()
        test_terrains()
        if RUN_HEAVY:
            full_run_5000()
    except KeyboardInterrupt:
        print("\nзупинено через Ctrl+C")
    RESULTS["total_time"] = time.perf_counter() - started
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, ensure_ascii=False, indent=1, default=str)
    print(f"\nусього {RESULTS['total_time']:.1f} с, результати: {args.json}")


if __name__ == "__main__":
    main()
