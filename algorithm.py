#REWRITE
import heapq

def decode_to_linear(matrix):
    n = len(matrix)
    m = len(matrix[0])
    a = []
    # it didn't want to unpack it, so i rewrote this part
    for i in matrix:
        for j in i:
            a.append(j)
    return (n, m, a)


def get_in(m, i, j):
    return i * m + j


def weight(step, h1, h2):
    return (step ** 2 + (h1 - h2) ** 2)**0.5


def heuristic(m, step, linear_matrix, ver, finish):
    i1, j1 = ver // m, ver % m
    i2, j2 = finish // m, finish % m
    d = abs(i1 - i2) + abs(j1 - j2)
    dh = linear_matrix[ver] - linear_matrix[finish]
    return ((d * step) ** 2 + dh ** 2)**0.5


def ways(x, n, m):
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
