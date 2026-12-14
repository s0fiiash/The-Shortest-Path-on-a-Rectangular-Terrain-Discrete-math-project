"""
Запуск візуалізації:
    python main.py
    python main.py --port 8600
"""

import argparse
import os
import subprocess
import sys
import time

def point(text):
    try:
        i, j = text.split(",")
        return int(i), int(j)
    except ValueError:
        raise argparse.ArgumentTypeError("очікується формат ROW,COL, наприклад 0,0")

def parse_args():
    p = argparse.ArgumentParser(
        description="Візуалізація найкоротшого шляху на карті висот (Streamlit)"
    )
    p.add_argument(
        "--port", type=int, default=6767, help="порт, на якому запуститься сторінка"
    )
    p.add_argument("--cli", action="store_true", help="без візуалізації")
    p.add_argument("--size", type=int, default=67)
    p.add_argument("--seed", type=int, default=67)
    p.add_argument("--smooth", type=int, default=67)
    p.add_argument("--algo", choices=["astar", "dijkstra", "both"], default="astar")
    p.add_argument("--no-jit", action="store_true")
    p.add_argument("--terrain", choices=["plain", "hills", "mountains"], default="plain")
    p.add_argument("--start", type=point, default=None, help="ROW,COL (за замовчуванням 0,0)")
    p.add_argument("--finish", type=point, default=None, help="ROW,COL (за замовчуванням правий нижній кут)")
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--save-path", help="зберегти знайдений шлях у файл")

    return p.parse_args()

def save_path(path, filename):
    with open(filename, "w", encoding="utf-8") as f:
        for i, j in path:
            f.write(f"{i},{j}\n")

def run_cli(args):
    import numpy as np
    from generation_and_tests.test_map_gen import generate_map

    n = args.size
    M = generate_map(n, n, args.seed, smooth=args.smooth, terrain=args.terrain)
    start = args.start or (0, 0)
    finish = args.finish or (n - 1, n - 1)
    for name, (i, j) in (("start", start), ("finish", finish)):
        if not (0 <= i < n and 0 <= j < n):
            sys.exit(f"{name} {(i, j)} поза картою {n}x{n}")

    if args.no_jit:
        from algorithm import a_star

        data = M.tolist()
    else:
        from alg_new_func import a_star

        data = M
        a_star((0, 0), (2, 2), np.zeros((3, 3)), 1.0)

    runs = {
        "astar": [("A*", True)],
        "dijkstra": [("Дейкстра", False)],
        "both": [("A*", True), ("Дейкстра", False)],
    }[args.algo]

    for name, use_h in runs:
        t = time.perf_counter()
        path, total = a_star(start, finish, data, args.step, use_heuristic=use_h)
        print(f"[{name}] відстань: {total:.2f} | час: {time.perf_counter() - t:.3f} с")

        if args.save_path:
            fname = args.save_path
            if len(runs) > 1:
                base, ext = os.path.splitext(fname)
                fname = f"{base}_{'astar' if use_h else 'dijkstra'}{ext}"
            save_path(path, fname)
            print(f"Шлях збережено в {fname}")


def main():
    args = parse_args()

    if args.cli:
        run_cli(args)
        return

    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        "visualization.py",
        "--server.port",
        str(args.port),
    ]
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
