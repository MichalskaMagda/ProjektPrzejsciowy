# Priority-Flood (Barnes i in. 2014) + erozja FastScape (Braun i Willett 2013); kopia funkcji z ostatniej komorki demo.ipynb
import heapq

import numpy as np

NEIGHBORS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def drainage(z, seed=0):
    n = z.shape[0]
    rng = np.random.default_rng(seed)
    receiver, filled, order = np.full(z.size, -1), z.ravel().copy(), []
    done = np.ones(z.shape, bool)
    done[1:-1, 1:-1] = False
    heap = [(z[i, j], rng.random(), i, j) for i, j in zip(*np.nonzero(done))]
    heapq.heapify(heap)
    while heap:
        level, _, i, j = heapq.heappop(heap)
        order.append(i * n + j)
        for di, dj in NEIGHBORS:
            a, b = i + di, j + dj
            if 0 <= a < n and 0 <= b < n and not done[a, b]:
                done[a, b] = True
                receiver[a * n + b] = i * n + j
                filled[a * n + b] = max(z[a, b], level)
                heapq.heappush(heap, (filled[a * n + b], rng.random(), a, b))
    order = np.array(order)
    dist = np.where((order // n != receiver[order] // n) & (order % n != receiver[order] % n), np.sqrt(2), 1.0)
    step = np.ones(z.size)
    step[order] = dist
    area, length = np.ones(z.size), np.zeros(z.size)
    for k in order[::-1]:
        r = receiver[k]
        if r >= 0:
            area[r] += area[k]
            length[r] = max(length[r], length[k] + step[k])
    return receiver, order, step, area, length, filled.reshape(z.shape)


def erode(z, spacing, steps=30, K=0.02, m=0.5):
    z = z.ravel().copy()
    n = int(np.sqrt(z.size))
    for _ in range(steps):
        receiver, order, step, area, _, _ = drainage(z.reshape(n, n))
        f = K * (area * spacing ** 2) ** m / (step * spacing)
        for k in order:
            if receiver[k] >= 0:
                z[k] = (z[k] + f[k] * z[receiver[k]]) / (1 + f[k])
    return z.reshape(n, n)
