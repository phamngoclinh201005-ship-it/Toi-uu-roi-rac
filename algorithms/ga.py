import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
import random
import statistics
from data_loader import load_distance_matrix

# Tham số theo slide 18 của đề tài gốc
N, G_MAX, PC, PM, K, ELITE = 100, 750, 0.9, 0.15, 5, 2


def tour_cost(c, tour):
    """Chi phí chu trình kín (có cạnh quay về đỉnh đầu)."""
    return sum(c[tour[k]][tour[(k + 1) % len(tour)]] for k in range(len(tour)))


def tournament(pop, costs, k, rng):
    """Chọn lọc giải đấu: lấy ngẫu nhiên k cá thể, trả về cá thể tốt nhất."""
    idx = rng.sample(range(len(pop)), k)
    best = min(idx, key=lambda i: costs[i])
    return pop[best]


def order_crossover(p1, p2, rng):
    """Order Crossover (OX): giữ một đoạn của p1, phần còn lại điền theo thứ tự của p2."""
    n = len(p1)
    a, b = sorted(rng.sample(range(n), 2))
    child = [None] * n
    child[a:b + 1] = p1[a:b + 1]
    used = set(child[a:b + 1])
    fill = [g for g in p2 if g not in used]
    pos = 0
    for i in range(n):
        if child[i] is None:
            child[i] = fill[pos]
            pos += 1
    return child


def swap_mutation(tour, rng):
    """Đột biến: hoán đổi hai vị trí ngẫu nhiên."""
    i, j = rng.sample(range(len(tour)), 2)
    tour[i], tour[j] = tour[j], tour[i]


def genetic_algorithm(c, seed=None):
    rng = random.Random(seed)
    n = len(c)
    pop = []
    for _ in range(N):
        p = list(range(n))
        rng.shuffle(p)
        pop.append(p)
    costs = [tour_cost(c, p) for p in pop]

    for _ in range(G_MAX):
        order = sorted(range(N), key=lambda i: costs[i])
        new_pop = [pop[i][:] for i in order[:ELITE]]          # giữ E cá thể tốt nhất
        while len(new_pop) < N:
            p1 = tournament(pop, costs, K, rng)
            p2 = tournament(pop, costs, K, rng)
            child = order_crossover(p1, p2, rng) if rng.random() < PC else p1[:]
            if rng.random() < PM:
                swap_mutation(child, rng)
            new_pop.append(child)
        pop = new_pop
        costs = [tour_cost(c, p) for p in pop]

    b = min(range(N), key=lambda i: costs[i])
    tour = pop[b]
    k = tour.index(0)
    return tour[k:] + tour[:k], costs[b]


if __name__ == "__main__":
    names, c = load_distance_matrix()
    OPT, RUNS = 49.89, 30
    res, times = [], []
    for r in range(RUNS):
        t0 = time.time()
        tour, cost = genetic_algorithm(c, seed=r)
        times.append(time.time() - t0)
        res.append(cost)
        print(f"{r+1:02d}/{RUNS} | Distance: {cost:.4f} | Time: {times[-1]:.4f}s | Gap: {100*(cost-OPT)/OPT:.4f}%")
    hit = sum(1 for x in res if abs(x - OPT) < 1e-6)
    print("\n--- Tổng hợp GA ---")
    print(f"Best / Worst : {min(res):.2f} / {max(res):.2f} km")
    print(f"Mean ± Std   : {statistics.mean(res):.2f} ± {statistics.stdev(res):.2f} km")
    print(f"Gap TB       : {100*(statistics.mean(res)-OPT)/OPT:.2f}%")
    print(f"Chạm tối ưu  : {hit}/{RUNS}")
    print(f"Thời gian TB : {statistics.mean(times):.2f} s")
