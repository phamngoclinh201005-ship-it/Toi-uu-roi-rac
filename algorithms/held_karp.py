import time
import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_loader import load_distance_matrix


def held_karp(c):
    """Quy hoạch động Held-Karp cho ATSP. Xuất phát từ đỉnh 0.
    dp[S][j] = chi phí nhỏ nhất: xuất phát từ 0, đi qua đúng các đỉnh trong S, kết thúc tại j.
    S là bitmask trên các đỉnh 1..n-1 (đỉnh 0 không nằm trong mask).
    """
    n = len(c)
    m = n - 1                       # số đỉnh cần mã hóa trong mask
    FULL = (1 << m) - 1
    INF = float("inf")
    dp = np.full((1 << m, m), INF)  # dp[mask][k]: k là chỉ số đỉnh (k+1)
    parent = np.full((1 << m, m), -1, dtype=np.int32)

    # Khởi tạo: tập có đúng 1 đỉnh j
    for k in range(m):
        dp[1 << k][k] = c[0][k + 1]

    # Duyệt mask tăng dần (mask con luôn nhỏ hơn mask cha)
    for mask in range(1, FULL + 1):
        for j in range(m):
            if not (mask >> j) & 1:
                continue
            prev = mask ^ (1 << j)
            if prev == 0:
                continue
            best, arg = INF, -1
            for i in range(m):
                if (prev >> i) & 1:
                    v = dp[prev][i] + c[i + 1][j + 1]
                    if v < best:
                        best, arg = v, i
            dp[mask][j] = best
            parent[mask][j] = arg

    # Đóng chu trình: quay về đỉnh 0
    best, last = INF, -1
    for j in range(m):
        v = dp[FULL][j] + c[j + 1][0]
        if v < best:
            best, last = v, j

    # Truy vết
    tour, mask, j = [], FULL, last
    while j != -1:
        tour.append(j + 1)
        pj = parent[mask][j]
        mask ^= (1 << j)
        j = pj
    tour.append(0)
    tour.reverse()
    tour.append(0)
    return tour, best


if __name__ == "__main__":
    names, c = load_distance_matrix()
    t0 = time.time()
    tour, cost = held_karp(c)
    print("Hành trình:", " -> ".join(names[i] for i in tour))
    print(f"Tổng quãng đường: {cost:.4f} km")
    print(f"Thời gian: {time.time() - t0:.2f} s")