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
    p.add_argument("--start", type=tuple)
    p.add_argument("--finish", type=tuple)

    return p.parse_args()


def run_cli(args):
    import numpy as np
    from test_map_gen import generate_map

    n = args.size
    M = generate_map(n, n, args.seed, smooth=args.smooth)
    start, finish = (0, 0), (n - 1, n - 1)

    if args.no_jit:
        from algorithm import a_star

        data = M.tolist()
    else:
        from algorithm_numba import a_star

        data = M
        a_star((0, 0), (2, 2), np.zeros((3, 3)), 1.0)

    runs = {
        "astar": [("A*", True)],
        "dijkstra": [("Дейкстра", False)],
        "both": [("A*", True), ("Дейкстра", False)],
    }[args.algo]

    for name, use_h in runs:
        t = time.perf_counter()
        path, total = a_star(start, finish, data, 1.0, use_heuristic=use_h)
        print(f"[{name}] відстань: {total:.2f} | час: {time.perf_counter() - t:.3f} с")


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
