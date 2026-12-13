"""
Картинки рельєфу для звіту: рівнина, пагорби, гори.

Запуск з кореня репозиторію:
    python terrain_samples.py            # карта 500x500 на картинках
    python terrain_samples.py --size 300

Для кожного типу рельєфу зберігає terrain_samples/<тип>.png
(зліва 2D-карта висот з ізолініями, справа 3D-поверхня зі спільною
шкалою висот 0-10000 м, щоб було видно різницю перепадів), друкує
і записує в terrain_samples/generation_times.md час генерації.
"""

import argparse
import os
import statistics
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from test_map_gen import TERRAINS, generate_map

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "terrain_samples")
NAMES = {"plain": "Рівнина", "hills": "Пагорби", "mountains": "Гори"}
SEED = 67
STEP = 100  # м між сусідніми точками, тільки для підрахунку ухилу
REPEATS = 5
Z_MAX = 10000


def gen_time(n, terrain, repeats=REPEATS):
    """Медіанний час generate_map(n, n, terrain=...) з repeats запусків."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        generate_map(n, n, seed=SEED, terrain=terrain)
        times.append(time.perf_counter() - t0)
    return statistics.median(times)


def stats(M):
    """Перепад висот, середня висота, стандартне відхилення, ухил (середній і макс.)."""
    gy, gx = np.gradient(M, STEP)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    return {
        "min": float(M.min()),
        "max": float(M.max()),
        "mean": float(M.mean()),
        "std": float(M.std()),
        "slope_mean": float(slope.mean()),
        "slope_max": float(slope.max()),
    }


def draw(M, terrain, path):
    n = M.shape[0]
    fig = plt.figure(figsize=(13, 5.5))
    fig.suptitle(f"{NAMES[terrain]} ({terrain}), {n}×{n}, seed {SEED}", fontsize=14)

    ax = fig.add_subplot(1, 2, 1)
    im = ax.imshow(M, cmap="terrain", origin="lower")
    levels = np.linspace(M.min(), M.max(), 12)
    ax.contour(M, levels=levels, colors="k", linewidths=0.4, alpha=0.6)
    ax.set_title("Карта висот (власна шкала) та ізолінії")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    fig.colorbar(im, ax=ax, label="висота, м")

    ax3 = fig.add_subplot(1, 2, 2, projection="3d")
    k = max(1, n // 150)
    sub = M[::k, ::k]
    yy, xx = np.mgrid[0:n:k, 0:n:k]
    ax3.plot_surface(xx, yy, sub, cmap="terrain", vmin=0, vmax=Z_MAX,
                     linewidth=0, antialiased=False, rstride=1, cstride=1)
    ax3.set_zlim(0, Z_MAX)
    ax3.set_title(f"3D, спільна шкала 0–{Z_MAX} м")
    ax3.set_xlabel("X")
    ax3.set_ylabel("Y")
    ax3.set_zlabel("м")
    ax3.view_init(elev=35, azim=-60)

    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Картинки рівнини, пагорбів і гір")
    p.add_argument("--size", type=int, default=500, help="розмір карти на картинці")
    args = p.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    generate_map(5, 5, terrain="plain")  # розігрів numpy

    rows = []
    for terrain in TERRAINS:
        t0 = time.perf_counter()
        M = generate_map(args.size, args.size, seed=SEED, terrain=terrain)
        first = time.perf_counter() - t0
        times = {n: gen_time(n, terrain, 1 if n == 5000 else REPEATS)
                 for n in (args.size, 1000, 5000)}
        s = stats(M)
        png = os.path.join(OUT_DIR, f"{terrain}.png")
        draw(M, terrain, png)
        rows.append((terrain, first, times, s))
        print(f"{terrain:9s} {args.size}x{args.size}: {first:.4f} с (перший виклик), "
              f"медіана {times[args.size]:.4f} с; 1000x1000: {times[1000]:.4f} с; "
              f"5000x5000: {times[5000]:.3f} с; перепад {s['max'] - s['min']:.0f} м, "
              f"ухил сер. {s['slope_mean']:.2f}°, макс. {s['slope_max']:.2f}° -> {png}")

    md = os.path.join(OUT_DIR, "generation_times.md")
    with open(md, "w", encoding="utf-8") as f:
        f.write(f"# Час генерації рельєфу (seed {SEED}, step {STEP} м для ухилу)\n\n")
        f.write(f"| рельєф | {args.size}×{args.size}, с | 1000×1000, с | 5000×5000, с "
                f"| перепад, м | середня висота, м | std, м | ухил сер., ° | ухил макс., ° | картинка |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|\n")
        for terrain, first, times, s in rows:
            f.write(f"| {terrain} | {times[args.size]:.4f} | {times[1000]:.4f} | {times[5000]:.3f} "
                    f"| {s['max'] - s['min']:.0f} | {s['mean']:.0f} | {s['std']:.0f} "
                    f"| {s['slope_mean']:.2f} | {s['slope_max']:.2f} | [{terrain}.png]({terrain}.png) |\n")
    print(f"таблиця: {md}")


if __name__ == "__main__":
    main()
