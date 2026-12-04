import time
import pulp
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_loader import load_distance_matrix


def solve_atsp_mtz(c, time_limit=300, verbose=False):
    n = len(c)
    V = range(n)
    prob = pulp.LpProblem("ATSP_MTZ", pulp.LpMinimize)

    # Biến x[i][j] = 1 nếu đi thẳng từ i sang j
    x = pulp.LpVariable.dicts("x", [(i, j) for i in V for j in V if i != j], cat="Binary")
    # Biến thứ tự thăm u[i], i = 1..n-1 (đỉnh 0 là điểm xuất phát)
    u = pulp.LpVariable.dicts("u", [i for i in V if i != 0], lowBound=1, upBound=n - 1)

    # Hàm mục tiêu
    prob += pulp.lpSum(c[i][j] * x[(i, j)] for i in V for j in V if i != j)

    # Rời mỗi đỉnh đúng 1 lần, đến mỗi đỉnh đúng 1 lần
    for i in V:
        prob += pulp.lpSum(x[(i, j)] for j in V if j != i) == 1
    for j in V:
        prob += pulp.lpSum(x[(i, j)] for i in V if i != j) == 1

    # Khử chu trình con (MTZ)
    for i in V:
        for j in V:
            if i != j and i != 0 and j != 0:
                prob += u[i] - u[j] + (n - 1) * x[(i, j)] <= n - 2

    t0 = time.time()
    prob.solve(pulp.PULP_CBC_CMD(msg=verbose, timeLimit=time_limit))
    elapsed = time.time() - t0

    # Truy vết hành trình từ các cạnh có x = 1
    nxt = {i: j for i in V for j in V if i != j and x[(i, j)].value() > 0.5}
    tour, cur = [0], nxt[0]
    while cur != 0:
        tour.append(cur)
        cur = nxt[cur]
    tour.append(0)
    cost = sum(c[a][b] for a, b in zip(tour, tour[1:]))
    return tour, cost, pulp.LpStatus[prob.status], elapsed


if __name__ == "__main__":
    names, c = load_distance_matrix()
    tour, cost, status, t = solve_atsp_mtz(c)
    print("Trạng thái:", status)
    print("Hành trình:", " -> ".join(names[i] for i in tour))
    print(f"Tổng quãng đường: {cost:.4f} km")
    print(f"Thời gian giải: {t:.2f} s")