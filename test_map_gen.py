"""
Generates test map just for visualization
"""

import numpy as np


# Пресети рельєфу для generate_map(..., terrain=...).
#   cell     - розмір найбільшої "плями" шуму в клітинках (чим більше, тим плавніше)
#   octaves  - скільки шарів дрібніших деталей додаємо зверху
#   persist  - у скільки разів слабшає кожен наступний шар
#   ridged   - хребти (1 - |шум|): гострі гребені замість круглих горбів
#   power    - >1 витягує піки і розширює долини
#   max_height - перепад висот, м
TERRAINS = {
    "plain": {"cell": 400, "octaves": 2, "persist": 0.35,
              "ridged": False, "power": 1.0, "max_height": 60},
    "hills": {"cell": 120, "octaves": 4, "persist": 0.5,
              "ridged": False, "power": 1.0, "max_height": 1200},
    "mountains": {"cell": 160, "octaves": 6, "persist": 0.55,
                  "ridged": True, "power": 2.0, "max_height": 10000},
}


def _fade(t):
    """
    Згладжування інтерполяції (smoothstep 5-го степеня).

    >>> _fade(np.array([0.0, 0.5, 1.0])).tolist()
    [0.0, 0.5, 1.0]
    """
    return t * t * t * (t * (t * 6 - 15) + 10)


def _lerp_axis(grid, size, cell, axis):
    """
    Розтягує грубу сітку вздовж осі axis до size точок
    (одна клітинка грубої сітки = cell точок).
    """
    pos = np.arange(size) / cell
    i0 = pos.astype(np.int64)
    t = _fade(pos - i0)
    if axis == 0:
        t = t[:, None]
        return grid[i0] * (1 - t) + grid[i0 + 1] * t
    return grid[:, i0] * (1 - t) + grid[:, i0 + 1] * t


def _value_noise(rng, rows, cols, cell):
    """
    Один шар value noise зі значеннями в [-1, 1].
    Інтерполяція окремо по рядках і по стовпцях, тому швидко і на 5000x5000.

    >>> a = _value_noise(np.random.default_rng(0), 50, 70, 10)
    >>> a.shape, bool(a.min() >= -1), bool(a.max() <= 1)
    ((50, 70), True, True)
    """
    cell = max(1.0, float(cell))
    gr = int(rows / cell) + 2
    gc = int(cols / cell) + 2
    grid = rng.random((gr, gc)) * 2 - 1
    grid = _lerp_axis(grid, cols, cell, axis=1)
    return _lerp_axis(grid, rows, cell, axis=0)


def _terrain_map(rows, cols, seed, preset):
    """
    Рельєф за пресетом: сума октав шуму, нормалізація до [0, max_height].
    """
    p = TERRAINS[preset]
    rng = np.random.default_rng(seed)
    M = np.zeros((rows, cols))
    cell = p["cell"]
    amp = 1.0
    for _ in range(p["octaves"]):
        layer = _value_noise(rng, rows, cols, cell)
        if p["ridged"]:
            layer = 1.0 - np.abs(layer)
            layer *= layer
        M += amp * layer
        amp *= p["persist"]
        cell /= 2

    M -= M.min()
    peak = M.max()
    if peak > 0:
        M /= peak
    if p["power"] != 1.0:
        M **= p["power"]
    M *= p["max_height"]
    return M


def generate_map(rows, cols, seed=67, max_height=10000, smooth=30,
                 terrain: str | None = None):
    """
    Height map generation

    terrain=None - стара поведінка (шум + згладжування np.roll), не змінена.
    terrain="plain" / "hills" / "mountains" - пресет рельєфу з TERRAINS
    (max_height і smooth тоді не використовуються, перепад висот задає пресет).

    >>> generate_map(3, 3, terrain="desert")
    Traceback (most recent call last):
    ...
    ValueError: terrain має бути одним з: plain, hills, mountains або None
    >>> M = generate_map(40, 60, terrain="hills")
    >>> M.shape, float(M.min()), float(M.max())
    ((40, 60), 0.0, 1200.0)
    >>> bool((generate_map(30, 30, terrain="plain") == generate_map(30, 30, terrain="plain")).all())
    True
    """
    if terrain is not None:
        if terrain not in TERRAINS:
            raise ValueError(
                "terrain має бути одним з: " + ", ".join(TERRAINS) + " або None"
            )
        return _terrain_map(rows, cols, seed, terrain)

    rng = np.random.default_rng(seed)
    M = rng.random((rows, cols))

    for _ in range(smooth):
        M = (
            M
            + np.roll(M, 1, axis=0)
            + np.roll(M, -1, axis=0)
            + np.roll(M, 1, axis=1)
            + np.roll(M, -1, axis=1)
        ) / 5

    M = (M - M.min()) / (M.max() - M.min())
    return M * max_height
