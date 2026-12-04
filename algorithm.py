#REWRITE
import heapq

def decode_to_linear(matrix):
    """
    Перетворює матрицю на (n, m, плоский список).

    >>> decode_to_linear([[1, 2], [3, 4]])
    (2, 2, [1, 2, 3, 4])
    >>> decode_to_linear([[5]])
    (1, 1, [5])
    >>> decode_to_linear([[1, 2, 3]])
    (1, 3, [1, 2, 3])
    >>> decode_to_linear([[1, 2, 3], [4, 5, 6]])
    (2, 3, [1, 2, 3, 4, 5, 6])
    >>> decode_to_linear([[0, 0], [0, 0]])
    (2, 2, [0, 0, 0, 0])
    >>> decode_to_linear([[-1, 2.5], [3, -4]])
    (2, 2, [-1, 2.5, 3, -4])
    """
    n = len(matrix)
    m = len(matrix[0])
    a = []
    # it didn't want to unpack it, so i rewrote this part
    for i in matrix:
        for j in i:
            a.append(j)
    return (n, m, a)


def get_in(m, i, j):
    """
    Індекс клітинки (i, j) у плоскому списку для матриці з m стовпцями.

    >>> get_in(3, 0, 0)
    0
    >>> get_in(3, 1, 2)
    5
    """
    return i * m + j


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
    return (step ** 2 + (h1 - h2) ** 2)**0.5


def heuristic(m, step, linear_matrix, ver, finish):
    """
    Евристика: манхеттенська відстань * крок разом з різницею висот.

    >>> heuristic(3, 1, [0] * 9, 0, 8)
    4.0
    >>> heuristic(3, 1, [0] * 9, 5, 5)
    0.0
    >>> heuristic(3, 1.5, [0, 0, 4, 0, 0, 0, 0, 0, 0], 0, 2)
    5.0
    >>> heuristic(2, 2, [1] * 6, 0, 4)
    4.0
    >>> heuristic(2, 0, [0, 0, 0, 7], 0, 3)
    7.0
    >>> heuristic(3, 3, [0, 4, 0, 0, 0, 0, 0, 0, 0], 0, 1)
    5.0
    """
    i1, j1 = ver // m, ver % m
    i2, j2 = finish // m, finish % m
    d = abs(i1 - i2) + abs(j1 - j2)
    dh = linear_matrix[ver] - linear_matrix[finish]
    return ((d * step) ** 2 + dh ** 2)**0.5


def ways(x, n, m):
    """
    Сусіди клітинки x у порядку: вгору, вниз, вліво, вправо.

    >>> ways(4, 3, 3)
    [1, 7, 3, 5]
    >>> ways(0, 3, 3)
    [3, 1]
    >>> ways(0, 1, 1)
    []
    >>> ways(5, 3, 3)
    [2, 8, 4]
    """
    i, j = x // m, x % m
    ret = []
    if i > 0:
        ret.append(x - m)
    if i < n - 1:
        ret.append(x + m)
    if j > 0:
        ret.append(x - 1)
    if j < m - 1:
        ret.append(x + 1)
    return ret


def a_star(start, finish, matrix, step, use_heuristic=True):
    """
    Пошук найкоротшого шляху; повертає (шлях, довжина).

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

    Обхід високої «стіни» (обхід дешевший за прямий шлях):
    >>> wall = [[0, 100, 0], [0, 100, 0], [0, 0, 0]]
    >>> a_star((0, 0), (0, 2), wall, 1)
    ([(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (1, 2), (0, 2)], 6.0)

    Масштабування довжини кроку:
    >>> a_star((0, 0), (0, 1), [[0, 0]], 5)
    ([(0, 0), (0, 1)], 5.0)
    """
    heap = []
    n, m, linear_matrix = decode_to_linear(matrix)
    start = get_in(m, start[0], start[1])
    finish = get_in(m, finish[0], finish[1])

    dist = [10 ** 18] * (n * m)
    parent = [-1] * (n * m)
    vis = set()
    dist[start] = 0.0

    heapq.heappush(heap, (0.0, 0.0, start))

    while len(heap):
        f, g, x = heapq.heappop(heap)
        if x in vis:
            continue
        vis.add(x)
        if x == finish:
            break
        for ver in ways(x, n, m):
            if ver in vis:
                continue
            new_dist = g + weight(step, linear_matrix[x], linear_matrix[ver])
            if new_dist < dist[ver]:
                dist[ver] = new_dist
                parent[ver] = x
                if use_heuristic:
                    h = heuristic(m, step, linear_matrix, ver, finish)
                else:
                    h=0.0
                heapq.heappush(heap, (new_dist + h, new_dist, ver))

    path = []
    x = finish
    while x != -1:
        path.append((x // m, x % m))
        x = parent[x]
    path.reverse()
    return path, dist[finish]


if __name__ == '__main__':
    import doctest
    print(doctest.testmod())
test.testmod())
