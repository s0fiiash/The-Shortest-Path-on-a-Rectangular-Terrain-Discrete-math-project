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
def weight_time(step, h1, h2, speed, coef_up, coef_down):
    """
    Час проходу ребра (як weight з speed > 0 в algorithm.py):
    довжина / (швидкість * коефіцієнт підйому або спуску).

    >>> weight_time(3, 0, 4, 1.0, 0.8, 1.1)
    6.25
    >>> round(weight_time(3, 4, 0, 1.0, 0.8, 1.1), 4)
    4.5455
    >>> weight_time(4, 1, 1, 2.0, 0.8, 1.1)
    2.0
    """
    length = math.sqrt(float(step) ** 2 + (h1 - h2) ** 2)
    if h2 > h1:
        return length / (speed * coef_up)
    if h2 < h1:
        return length / (speed * coef_down)
    return length / speed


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
def _a_star_jit(start, finish, matrix, step, use_heuristic,
                speed=0.0, coef_up=0.8, coef_down=1.1):
    """
    speed > 0 - шукаємо найшвидший шлях (вага ребра = час, weight_time),
    speed = 0 - найкоротший (вага ребра = довжина, weight).
    Повертає (шлях, вартість, скільки клітинок дістали з черги).
    """
    n, m, linear_matrix = decode_to_linear(matrix)
    s = get_in(m, start[0], start[1])
    f = get_in(m, finish[0], finish[1])

    fastest = speed > 0
    # у режимі часу евристика = відстань / найбільша можлива швидкість
    h_div = 1.0
    if fastest:
        h_div = speed * max(1.0, coef_up, coef_down)

    size = n * m
    dist = np.full(size, 1e18)
    parent = np.full(size, -1, dtype=np.int64)
    vis = np.zeros(size, dtype=np.bool_)
    dist[s] = 0.0
    processed = 0

    heap = [(0.0, 0.0, s)]

    while len(heap) > 0:
        _, g, x = heapq.heappop(heap)
        if vis[x]:
            continue
        vis[x] = True
        processed += 1
        if x == f:
            break
        for ver in ways(x, n, m):
            if vis[ver]:
                continue
            if fastest:
                w = weight_time(step, linear_matrix[x], linear_matrix[ver],
                                speed, coef_up, coef_down)
            else:
                w = weight(step, linear_matrix[x], linear_matrix[ver])
            new_dist = g + w
            if new_dist < dist[ver]:
                dist[ver] = new_dist
                parent[ver] = x
                h = 0.0
                if use_heuristic:
                    h = heuristic(m, step, linear_matrix, ver, f) / h_div
                heapq.heappush(heap, (new_dist + h, new_dist, ver))

    path = [(f // m, f % m)]
    x = parent[f]
    while x != -1:
        path.append((x // m, x % m))
        x = parent[x]
    path.reverse()
    return path, dist[f], processed


def a_star(start, finish, matrix, step, use_heuristic=True, find_fastest=False,
           avg_speed=3, coef_up=0.8, coef_down=1.1, return_processed=False):
    """
    Пошук найкоротшого шляху; повертає (шлях, довжина).
    Обгортка: готує дані для JIT-функції (звичайні списки теж підходять).

    find_fastest=True - найшвидший шлях, як в algorithm.py: avg_speed у км/год,
    на підйомі швидкість * coef_up, на спуску * coef_down; повертає (шлях, час у с).
    return_processed=True - третім значенням ще й кількість оброблених клітинок.

    Найшвидший шлях: на рівному 2 кроки по 3 м при 3.6 км/год (1 м/с) = 6 с:
    >>> a_star((0, 0), (0, 2), [[0, 0, 0]], 3, find_fastest=True, avg_speed=3.6)
    ([(0, 0), (0, 1), (0, 2)], 6.0)

    Кількість оброблених клітинок:
    >>> a_star((1, 0), (1, 2), [[0] * 3] * 3, 1, return_processed=True)
    ([(1, 0), (1, 1), (1, 2)], 2.0, 3)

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
    speed = avg_speed / 3.6 if find_fastest else 0.0
    path, d, processed = _a_star_jit(
        (int(start[0]), int(start[1])),
        (int(finish[0]), int(finish[1])),
        arr,
        float(step),
        bool(use_heuristic),
        float(speed),
        float(coef_up),
        float(coef_down),
    )
    if return_processed:
        return path, d, processed
    return path, d


# doctest не бачить docstring у jit-функцій, тому тестуємо їхні py_func
__test__ = {
    name: globals()[name].py_func
    for name in ("decode_to_linear", "get_in", "weight", "weight_time", "heuristic", "ways")
}


if __name__ == '__main__':
    import doctest
    print(doctest.testmod())
