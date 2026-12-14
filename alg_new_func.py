import heapq
import math

import numpy as np
from numba import njit


@njit(cache=True)
def decode_to_linear(matrix):
    """
    Перетворює 2D numpy-масив на (n, m, плоский масив).

    >>> n, m, a = decode_to_linear(np.array([[1, 2], [3, 4]], dtype=np.float64))
    >>> n, m, a.tolist()
    (2, 2, [1.0, 2.0, 3.0, 4.0])
    >>> n, m, a = decode_to_linear(np.array([[5]], dtype=np.float64))
    >>> n, m, a.tolist()
    (1, 1, [5.0])
    >>> n, m, a = decode_to_linear(np.array([[-1, 2.5], [3, -4]], dtype=np.float64))
    >>> n, m, a.tolist()
    (2, 2, [-1.0, 2.5, 3.0, -4.0])
    """
    n = matrix.shape[0]
    m = matrix.shape[1]
    return n, m, matrix.flatten()


@njit(cache=True)
def get_in(m, i, j):
    """
    Індекс клітинки (i, j) у плоскому списку для матриці з m стовпцями.

    >>> get_in(3, 0, 0)
    0
    >>> get_in(3, 1, 2)
    5
    """
    return i * m + j


@njit(cache=True)
def weight(step, h1, h2):
    """
    Довжина ребра між сусідніми клітинками з урахуванням різниці висот.

    >>> weight(0, 2, 5)
    3.0
    >>> weight(0, 0, 0)
    0.0
    >>> weight(4, 3, 0)
    5.0
    >>> weight(3, -2, 2)
    5.0
    >>> round(weight(1, 0, 1), 4)
    1.4142
    """
    return math.sqrt(float(step) ** 2 + (h1 - h2) ** 2)


@njit(cache=True)
def heuristic(m, step, linear_matrix, ver, finish):
    """
    Евристика: манхеттенська відстань * крок разом з різницею висот.

    >>> heuristic(3, 1, np.zeros(9), 0, 8)
    4.0
    >>> heuristic(3, 1, np.zeros(9), 5, 5)
    0.0
    >>> heuristic(3, 1.5, np.array([0, 0, 4, 0, 0, 0, 0, 0, 0], dtype=np.float64), 0, 2)
    5.0
    >>> heuristic(2, 2, np.ones(6), 0, 4)
    4.0
    >>> heuristic(2, 0, np.array([0, 0, 0, 7], dtype=np.float64), 0, 3)
    7.0
    >>> heuristic(3, 3, np.array([0, 4, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64), 0, 1)
    5.0
    """
    i1, j1 = ver // m, ver % m
    i2, j2 = finish // m, finish % m
    d = abs(i1 - i2) + abs(j1 - j2)
    dh = linear_matrix[ver] - linear_matrix[finish]
    return math.sqrt((d * step) ** 2 + dh ** 2)


@njit(cache=True)
def ways(x, n, m):
    """
    Сусіди клітинки x у порядку: вгору, вниз, вліво, вправо.

    >>> ways(4, 3, 3)
    [1, 7, 3, 5]
    >>> ways(0, 3, 3)
    [3, 1]
    >>> ways(5, 3, 3)
    [2, 8, 4]
    """
    i, j = x // m, x % m
    ret = [0]  # задає тип списку для Numba
    ret.pop()
    if i > 0:
        ret.append(x - m)
    if i < n - 1:
        ret.append(x + m)
    if j > 0:
        ret.append(x - 1)
    if j < m - 1:
        ret.append(x + 1)
    return ret


@njit(cache=True)
def _a_star_jit(start, finish, matrix, step, use_heuristic):
    n, m, linear_matrix = decode_to_linear(matrix)
    s = get_in(m, start[0], start[1])
    f = get_in(m, finish[0], finish[1])

    size = n * m
    dist = np.full(size, 1e18)
    parent = np.full(size, -1, dtype=np.int64)
    vis = np.zeros(size, dtype=np.bool_)
    dist[s] = 0.0

    heap = [(0.0, 0.0, s)]

    while len(heap) > 0:
        _, g, x = heapq.heappop(heap)
        if vis[x]:
            continue
        vis[x] = True
        if x == f:
            break
        for ver in ways(x, n, m):
            if vis[ver]:
                continue
            new_dist = g + weight(step, linear_matrix[x], linear_matrix[ver])
            if new_dist < dist[ver]:
                dist[ver] = new_dist
                parent[ver] = x
                h = 0.0
                if use_heuristic:
                    h = heuristic(m, step, linear_matrix, ver, f)
                heapq.heappush(heap, (new_dist + h, new_dist, ver))

    path = [(f // m, f % m)]
    x = parent[f]
    while x != -1:
        path.append((x // m, x % m))
        x = parent[x]
    path.reverse()
    return path, dist[f]


def a_star(start, finish, matrix, step, use_heuristic=True):
    """
    Пошук найкоротшого шляху; повертає (шлях, довжина).
    Обгортка: готує дані для JIT-функції (звичайні списки теж підходять).

    Старт збігається з фінішем:
    >>> a_star((0, 0), (0, 0), [[0]], 1)
    ([(0, 0)], 0.0)

    Плоский рядок 1x3:
    >>> a_star((0, 0), (0, 2), [[0, 0, 0]], 1)
    ([(0, 0), (0, 1), (0, 2)], 2.0)

    Плоска матриця 3x3 по діагоналі, з евристикою:
    >>> path, d = a_star((0, 0), (2, 2), [[0] * 3] * 3, 1)
    >>> len(path), path[0], path[-1], d
    (5, (0, 0), (2, 2), 4.0)

    Єдиний шлях з різницею висот:
    >>> path, d = a_star((0, 0), (0, 2), [[0, 10, 0]], 1)
    >>> path, round(d, 4)
    ([(0, 0), (0, 1), (0, 2)], 20.0998)

    Обхід високої «стіни»:
    >>> wall = [[0, 100, 0], [0, 100, 0], [0, 0, 0]]
    >>> a_star((0, 0), (0, 2), wall, 1)
    ([(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2)], 6.0)

    Масштабування довжини кроку:
    >>> a_star((0, 0), (0, 1), [[0, 0]], 5)
    ([(0, 0), (0, 1)], 5.0)
    """
    arr = np.ascontiguousarray(matrix, dtype=np.float64)
    path, d = _a_star_jit(
        (int(start[0]), int(start[1])),
        (int(finish[0]), int(finish[1])),
        arr,
        float(step),
        bool(use_heuristic),
    )
    return path, d

def compare_finishes(start, finishes, matrix, step, use_heuristic=True):
    """
    Шукає найкоротший шлях від start до кожної з кінцевих точок.
    Повертає список (фініш, шлях, довжина), відсортований від найкоротшого.

    Дві кінцеві точки за «стіною»: та, що з цього боку, ближча:
    >>> wall = [[0, 100, 0], [0, 100, 0], [0, 0, 0]]
    >>> res = compare_finishes((0, 0), [(0, 2), (2, 0)], wall, 1)
    >>> [(f, d) for f, _, d in res]
    [((2, 0), 2.0), ((0, 2), 6.0)]

    Шляхи повертаються повністю:
    >>> res[0][1]
    [(0, 0), (1, 0), (2, 0)]

    Порожній список фінішів:
    >>> compare_finishes((0, 0), [], [[0]], 1)
    []
    """
    res = []
    for f in finishes:
        path, d = a_star(start, f, matrix, step, use_heuristic)
        res.append(((int(f[0]), int(f[1])), path, d))
    res.sort(key=lambda r: r[2])
    return res


def read_map(filename):
    """
    Читає карту висот з файлу: один рядок файлу = один рядок карти,
    числа розділені пробілами або комами.

    >>> import os, tempfile
    >>> fd, name = tempfile.mkstemp(text=True)
    >>> with os.fdopen(fd, "w") as f:
    ...     _ = f.write("0 1 2\n3,4,5\n6, 7 8\n")
    >>> read_map(name)
    [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]]
    >>> os.remove(name)
    """
    matrix = []
    with open(filename, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                matrix.append([float(x) for x in line.replace(",", " ").split()])
    return matrix


# doctest не бачить docstring у jit-функцій, тому тестуємо їхні py_func
__test__ = {
    name: globals()[name].py_func
    for name in ("decode_to_linear", "get_in", "weight", "heuristic", "ways")
}


if __name__ == '__main__':
    import doctest
    print(doctest.testmod())
