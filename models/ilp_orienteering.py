import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
import pulp
from data_loader import load_time_matrix, load_museums


def solve_orienteering(t, visit, score, T, depot=0, time_limit=300, verbose=False):
    """Chọn tập bảo tàng và thứ tự thăm để TỐI ĐA tổng điểm,
    với tổng (thời gian di chuyển + thời gian tham quan) <= T phút.
    Hành trình xuất phát và quay về `depot`."""
    n = len(t)
    V = range(n)
    prob = pulp.LpProblem("Orienteering", pulp.LpMaximize)

    x = pulp.LpVariable.dicts("x", [(i, j) for i in V for j in V if i != j], cat="Binary")
    y = pulp.LpVariable.dicts("y", list(V), cat="Binary")          # y_i = 1: có thăm bảo tàng i
    u = pulp.LpVariable.dicts("u", [i for i in V if i != depot], lowBound=1, upBound=n - 1)

    # Mục tiêu: tối đa tổng điểm
    prob += pulp.lpSum(score[i] * y[i] for i in V)

    # Điểm xuất phát bắt buộc thăm
    prob += y[depot] == 1

    # Nếu thăm i thì vào đúng 1 lần, ra đúng 1 lần; nếu không thăm thì 0
    for i in V:
        prob += pulp.lpSum(x[(i, j)] for j in V if j != i) == y[i]
        prob += pulp.lpSum(x[(j, i)] for j in V if j != i) == y[i]

    # Ngân sách thời gian
    prob += (pulp.lpSum(t[i][j] * x[(i, j)] for i in V for j in V if i != j)
             + pulp.lpSum(visit[i] * y[i] for i in V)) <= T

    # Khử chu trình con (MTZ)
    for i in V:
        for j in V:
            if i != j and i != depot and j != depot:
                prob += u[i] - u[j] + (n - 1) * x[(i, j)] <= n - 2

    t0 = time.time()
    prob.solve(pulp.PULP_CBC_CMD(msg=verbose, timeLimit=time_limit))
    elapsed = time.time() - t0

    nxt = {i: j for i in V for j in V if i != j and x[(i, j)].value() > 0.5}
    tour, cur = [depot], nxt[depot]
    while cur != depot:
        tour.append(cur)
        cur = nxt[cur]
    tour.append(depot)
    travel = sum(t[a][b] for a, b in zip(tour, tour[1:]))
    stay = sum(visit[i] for i in tour[:-1])
    total_score = sum(score[i] for i in tour[:-1])
    return dict(tour=tour, score=total_score, travel=travel, stay=stay,
                total=travel + stay, status=pulp.LpStatus[prob.status], time=elapsed)


if __name__ == "__main__":
    names, t = load_time_matrix()
    m = load_museums()
    visit, score = m["visit_min"].tolist(), m["score"].tolist()
    print(f"Tổng điểm tối đa nếu thăm hết: {sum(score)}")
    print(f"{'T (phút)':>8} {'Số BT':>6} {'Điểm':>5} {'Đi lại':>7} {'Tham quan':>9} {'Tổng':>6} {'Giải (s)':>8}  Trạng thái")
    for T in (240, 360, 480, 600, 720):
        r = solve_orienteering(t, visit, score, T)
        print(f"{T:>8} {len(r['tour'])-1:>6} {r['score']:>5} {r['travel']:>7.1f} {r['stay']:>9} "
              f"{r['total']:>6.1f} {r['time']:>8.2f}  {r['status']}")
        print("          ", " -> ".join(names[i] for i in r["tour"]))
