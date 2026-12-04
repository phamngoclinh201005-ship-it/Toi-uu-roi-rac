import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
import random
import statistics
from data_loader import load_distance_matrix

# Tham số theo slide 14 của đề tài gốc
M, ITERS = 11, 500
ALPHA, BETA, RHO, Q, TAU0, ELITE_W = 1.0, 5.0, 0.5, 100.0, 1.0, 2.0


def tour_cost(c, tour):
    return sum(c[tour[k]][tour[(k + 1) % len(tour)]] for k in range(len(tour)))


def ant_colony(c, seed=None):
    rng = random.Random(seed)
    n = len(c)
    tau = [[TAU0] * n for _ in range(n)]                     # pheromone trên cung (i -> j)
    eta = [[(1.0 / c[i][j]) if i != j else 0.0 for j in range(n)] for i in range(n)]
    best_tour, best_cost = None, float("inf")

    for _ in range(ITERS):
        tours = []
        for _ant in range(M):
            tour = [0]                                       # mỗi kiến xuất phát từ bảo tàng 1
            unvisited = list(range(1, n))
            while unvisited:
                i = tour[-1]
                weights = [(tau[i][j] ** ALPHA) * (eta[i][j] ** BETA) for j in unvisited]
                nxt = rng.choices(unvisited, weights=weights, k=1)[0]
                tour.append(nxt)
                unvisited.remove(nxt)
            L = tour_cost(c, tour)
            tours.append((tour, L))
            if L < best_cost:
                best_tour, best_cost = tour[:], L

        # Bay hơi
        for i in range(n):
            for j in range(n):
                tau[i][j] *= (1 - RHO)
        # Mỗi kiến bồi đắp pheromone: Q / L_k
        for tour, L in tours:
            for k in range(n):
                a, b = tour[k], tour[(k + 1) % n]
                tau[a][b] += Q / L
        # Tăng cường cho hành trình tốt nhất (elite)
        for k in range(n):
            a, b = best_tour[k], best_tour[(k + 1) % n]
            tau[a][b] += ELITE_W * Q / best_cost

    return best_tour, best_cost


if __name__ == "__main__":
    names, c = load_distance_matrix()
    OPT, RUNS = 49.89, 30
    res, times = [], []
    for r in range(RUNS):
        t0 = time.time()
        tour, cost = ant_colony(c, seed=r)
        times.append(time.time() - t0)
        res.append(cost)
        print(f"{r+1:02d}/{RUNS} | Distance: {cost:.4f} | Time: {times[-1]:.4f}s | Gap: {100*(cost-OPT)/OPT:.4f}%")
    hit = sum(1 for x in res if abs(x - OPT) < 1e-6)
    print("\n--- Tổng hợp ACO ---")
    print(f"Best / Worst : {min(res):.2f} / {max(res):.2f} km")
    print(f"Mean ± Std   : {statistics.mean(res):.2f} ± {statistics.stdev(res):.2f} km")
    print(f"Gap TB       : {100*(statistics.mean(res)-OPT)/OPT:.2f}%")
    print(f"Chạm tối ưu  : {hit}/{RUNS}")
    print(f"Thời gian TB : {statistics.mean(times):.2f} s")
