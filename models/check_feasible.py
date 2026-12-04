"""Cầu nối giữa MÔ HÌNH ILP và THUẬT TOÁN.
Đổi một hành trình (hoán vị) thành nghiệm x_ij của mô hình ILP-MTZ,
rồi kiểm tra nó có thỏa MỌI ràng buộc của ILP hay không và hàm mục tiêu có khớp không."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data_loader import load_distance_matrix
from algorithms.held_karp import held_karp
from algorithms.ga import genetic_algorithm
from algorithms.aco import ant_colony
from models.ilp_atsp import solve_atsp_mtz


def normalize(tour):
    """Bỏ đỉnh lặp lại ở cuối (nếu có) và xoay để xuất phát từ đỉnh 0."""
    if len(tour) > 1 and tour[0] == tour[-1]:
        tour = tour[:-1]
    k = tour.index(0)
    return tour[k:] + tour[:k]


def tour_to_x(tour):
    """x_ij = 1 nếu j đứng ngay sau i trong hành trình (kể cả cạnh quay về)."""
    n = len(tour)
    x = {(i, j): 0 for i in range(n) for j in range(n) if i != j}
    for k in range(n):
        x[(tour[k], tour[(k + 1) % n])] = 1
    return x


def check_ilp_feasible(c, tour):
    """Trả về (khả thi?, danh sách lỗi, giá trị mục tiêu theo ILP)."""
    tour = normalize(tour)
    n = len(c)
    errors = []
    if sorted(tour) != list(range(n)):
        errors.append("hành trình không đi qua mỗi bảo tàng đúng một lần")
        return False, errors, None
    x = tour_to_x(tour)

    # Ràng buộc 1, 2: rời đúng 1 lần, đến đúng 1 lần
    for i in range(n):
        if sum(x[(i, j)] for j in range(n) if j != i) != 1:
            errors.append(f"vi phạm ràng buộc 'ra' tại đỉnh {i}")
        if sum(x[(j, i)] for j in range(n) if j != i) != 1:
            errors.append(f"vi phạm ràng buộc 'vào' tại đỉnh {i}")

    # Ràng buộc 3: MTZ, với u_i = thứ tự thăm của i (đỉnh 0 là điểm xuất phát)
    u = {tour[k]: k for k in range(1, n)}
    for i in range(1, n):
        for j in range(1, n):
            if i != j and u[i] - u[j] + (n - 1) * x[(i, j)] > n - 2:
                errors.append(f"vi phạm MTZ tại cặp ({i},{j})")
    if any(not (1 <= u[i] <= n - 1) for i in u):
        errors.append("biến u nằm ngoài [1, n-1]")

    objective = sum(c[i][j] * x[(i, j)] for (i, j) in x)
    return len(errors) == 0, errors, objective


def report(label, c, tour, claimed_cost=None):
    ok, errs, obj = check_ilp_feasible(c, tour)
    if ok:
        extra = ""
        if claimed_cost is not None:
            extra = f" | cost thuật toán = {claimed_cost:.2f}, cost theo ILP = {obj:.2f}, khớp: {abs(obj-claimed_cost)<1e-6}"
        print(f"[KHẢ THI] {label:<22} mục tiêu ILP = {obj:.2f} km{extra}")
    else:
        print(f"[VI PHẠM] {label:<22} {errs[:2]}")


if __name__ == "__main__":
    names, c = load_distance_matrix()
    n = len(c)

    hk_tour, hk_cost = held_karp(c)
    report("Held-Karp", c, hk_tour, hk_cost)

    ilp_tour, ilp_cost, _, _ = solve_atsp_mtz(c)
    report("ILP-MTZ (solver)", c, ilp_tour, ilp_cost)

    for s in range(3):
        t, cost = genetic_algorithm(c, seed=s)
        report(f"GA (seed={s})", c, t, cost)
    for s in range(3):
        t, cost = ant_colony(c, seed=s)
        report(f"ACO (seed={s})", c, t, cost)

    # Đối chứng: 4 bảo tàng đầu tạo hai vòng rời nhau 0->1->0 và 2->3->2
    # (thỏa ràng buộc vào/ra nhưng KHÔNG phải một hành trình)
    print("\nĐối chứng: nghiệm gồm 2 chu trình con (chỉ có ràng buộc vào/ra)")
    x = {(i, j): 0 for i in range(4) for j in range(4) if i != j}
    for a, b in [(0, 1), (1, 0), (2, 3), (3, 2)]:
        x[(a, b)] = 1
    in_out_ok = all(sum(x[(i, j)] for j in range(4) if j != i) == 1 and
                    sum(x[(j, i)] for j in range(4) if j != i) == 1 for i in range(4))
    u = {1: 1, 2: 2, 3: 3}          # thử mọi cách gán u cho đỉnh 1,2,3 trong [1,3]
    viol = []
    import itertools
    any_ok = False
    for vals in itertools.product(range(1, 4), repeat=3):
        u = dict(zip((1, 2, 3), vals))
        if all(u[i] - u[j] + 3 * x[(i, j)] <= 2 for i in (1, 2, 3) for j in (1, 2, 3) if i != j):
            any_ok = True
    print(f"  Thỏa ràng buộc vào/ra: {in_out_ok}")
    print(f"  Tồn tại u thỏa MTZ:   {any_ok}   (False nghĩa là MTZ loại được nghiệm này)")
