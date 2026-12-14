"""
Генератор карт висот для тестів.
"""

import numpy as np


# Типи рельєфу для generate_map(..., terrain=...)
#   cell       - через скільки клітинок стоять опорні точки (більше = ширші горби)
#   layers     - скільки шарів накладаємо (більше = більше дрібних деталей)
#   max_height - найбільша висота, м
TERRAINS = {
    "plain":     {"cell": 400, "layers": 2, "max_height": 60},
    "hills":     {"cell": 120, "layers": 4, "max_height": 1200},
    "mountains": {"cell": 160, "layers": 6, "max_height": 10000},
}


def smooth_layer(rng, rows, cols, cell):
    """
    Один шар плавного шуму.
    Випадкові висоти ставимо лише в опорні точки (через кожні cell клітинок),
    а все між ними заповнюємо плавним переходом (np.interp).

    >>> layer = smooth_layer(np.random.default_rng(0), 50, 70, 10)
    >>> layer.shape, bool(layer.min() >= 0), bool(layer.max() <= 1)
    ((50, 70), True, True)
    """
    # маленька таблиця випадкових чисел - висоти в опорних точках
    small = rng.random((rows // cell + 2, cols // cell + 2))

    # де стоять опорні точки на великій карті: 0, cell, 2*cell, ...
    points_r = np.arange(small.shape[0]) * cell
    points_c = np.arange(small.shape[1]) * cell

    # 1) розтягуємо кожен рядок маленької таблиці до cols клітинок
    wide = np.zeros((small.shape[0], cols))
    for i in range(small.shape[0]):
        wide[i] = np.interp(np.arange(cols), points_c, small[i])

    # 2) розтягуємо кожен стовпчик до rows клітинок
    layer = np.zeros((rows, cols))
    for j in range(cols):
        layer[:, j] = np.interp(np.arange(rows), points_r, wide[:, j])

    return layer


def generate_map(rows, cols, seed=67, max_height=10000, smooth=30,
                 terrain=None):
    """
    Генерує карту висот rows x cols.

    terrain=None - стара генерація (шум + згладжування), як і раніше.
    terrain="plain" / "hills" / "mountains" - рельєф з TERRAINS
    (тоді max_height і smooth не використовуються).

    >>> generate_map(3, 3, terrain="desert")
    Traceback (most recent call last):
    ...
    ValueError: terrain має бути plain, hills, mountains або None
    >>> M = generate_map(40, 60, terrain="hills")
    >>> M.shape, float(M.min()), float(M.max())
    ((40, 60), 0.0, 1200.0)
    >>> bool((generate_map(30, 30, terrain="plain") == generate_map(30, 30, terrain="plain")).all())
    True
    """
    if terrain is not None:
        if terrain not in TERRAINS:
            raise ValueError("terrain має бути plain, hills, mountains або None")
        settings = TERRAINS[terrain]

        rng = np.random.default_rng(seed)
        M = np.zeros((rows, cols))
        cell = settings["cell"]
        strength = 1.0

        # кожен наступний шар: удвічі дрібніші горби і удвічі слабший
        for _ in range(settings["layers"]):
            M += strength * smooth_layer(rng, rows, cols, cell)
            strength /= 2
            cell = max(1, cell // 2)

        # переводимо висоти в діапазон [0, 1]
        M = M - M.min()
        if M.max() > 0:
            M = M / M.max()

        # у горах підносимо до квадрата: долини ширші, вершини гостріші
        if terrain == "mountains":
            M = M ** 2

        return M * settings["max_height"]

    # стара генерація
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
