"""
Запуск візуалізації:
    python main.py
    python main.py --port 8600
"""

import argparse
import os
import subprocess
import sys


def parse_args():
    p = argparse.ArgumentParser(
        description="Візуалізація найкоротшого шляху на карті висот (Streamlit)"
    )
    p.add_argument("--port", type=int, default=8501,
                   help="порт, на якому запуститься сторінка (за замовчуванням 8501)")
    return p.parse_args()


def main():
    args = parse_args()

    script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "visualization.py")
    cmd = [
        sys.executable, "-m", "streamlit", "run", script,
        "--server.port", str(args.port),
    ]
    try:
        subprocess.run(cmd, check=True)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
