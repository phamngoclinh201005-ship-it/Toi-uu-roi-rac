"""Bước 6: thực nghiệm tổng hợp cho bài toán nền (ATSP).
Chạy:  python experiments\run_all.py
Kết quả lưu ở thư mục results/ (CSV + biểu đồ PNG)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
import statistics
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data_loader import load_distance_matrix
from algorithms.held_karp import held_karp
from algorithms.ga import genetic_algorithm
from algorithms.aco import ant_colony
from models.ilp_atsp import solve_atsp_mtz

RUNS_MAIN = 30                      # số lần chạy độc lập cho GA, ACO (n = 19)
RUNS_SCALE = 10                     # số lần chạy cho thí nghiệm tăng n
SIZES = [8, 10, 12, 14, 16, 19]     # các cỡ bài toán (lấy n bảo tàng đầu tiên)
os.makedirs("results", exist_ok=True)


def timed(f, *a, **k):
    t0 = time.time()
    out = f(*a, **k)
    return out, time.time() - t0


def run_stochastic(fn, c, runs):
    costs, times = [], []
    for r in range(runs):
        (tour, cost), t = timed(fn, c, seed=r)
        costs.append(cost)
        times.append(t)
    return costs, times


# ---------------------------------------------------------------- Bảng 1: n = 19
names, c = load_distance_matrix()
print("== Bảng 1: n = 19 ==")
(hk_tour, hk_cost), hk_t = timed(held_karp, c)
OPT = hk_cost
ilp_tour, ilp_cost, ilp_status, ilp_t = solve_atsp_mtz(c)
ga_costs, ga_times = run_stochastic(genetic_algorithm, c, RUNS_MAIN)
aco_costs, aco_times = run_stochastic(ant_colony, c, RUNS_MAIN)


def row(name, costs, times, runs):
    mean = statistics.mean(costs)
    return {
        "Thuật toán": name, "Số lần chạy": runs,
        "Best (km)": round(min(costs), 2), "Mean (km)": round(mean, 2),
        "Std (km)": round(statistics.stdev(costs), 2) if len(costs) > 1 else 0.0,
        "Worst (km)": round(max(costs), 2),
        "Gap TB (%)": round(100 * (mean - OPT) / OPT, 2),
        "Chạm tối ưu": f"{sum(abs(x - OPT) < 1e-6 for x in costs)}/{runs}",
        "Thời gian TB (s)": round(statistics.mean(times), 2),
    }


table1 = pd.DataFrame([
    row("Held-Karp", [hk_cost], [hk_t], 1),
    row("ILP-MTZ (CBC)", [ilp_cost], [ilp_t], 1),
    row("GA", ga_costs, ga_times, RUNS_MAIN),
    row("ACO", aco_costs, aco_times, RUNS_MAIN),
])
print(table1.to_string(index=False))
table1.to_csv("results/bang1_n19.csv", index=False, encoding="utf-8-sig")

# Biểu đồ hộp: phân bố 30 lần chạy GA và ACO
fig, ax = plt.subplots(figsize=(5.5, 4))
ax.boxplot([ga_costs, aco_costs], tick_labels=["GA", "ACO"])
ax.axhline(OPT, color="tab:green", ls="--", label=f"Tối ưu = {OPT:.2f} km")
ax.set_ylabel("Tổng quãng đường (km)")
ax.set_title(f"Phân bố kết quả {RUNS_MAIN} lần chạy (n = 19)")
ax.legend()
fig.tight_layout()
fig.savefig("results/hop_ga_aco.png", dpi=200)

# ---------------------------------------------------------------- Bảng 2: tăng n
print("\n== Bảng 2: tăng n ==")
rows = []
for n in SIZES:
    cn = c[:n, :n]
    (hk_tour, hk_c), t_hk = timed(held_karp, cn)
    _, ilp_c, _, t_ilp = solve_atsp_mtz(cn)
    ga_c, ga_t = run_stochastic(genetic_algorithm, cn, RUNS_SCALE)
    aco_c, aco_t = run_stochastic(ant_colony, cn, RUNS_SCALE)
    rows.append({
        "n": n, "Tối ưu (km)": round(hk_c, 2),
        "Held-Karp (s)": round(t_hk, 3), "ILP (s)": round(t_ilp, 3),
        "GA gap TB (%)": round(100 * (statistics.mean(ga_c) - hk_c) / hk_c, 2),
        "GA chạm tối ưu": f"{sum(abs(x - hk_c) < 1e-6 for x in ga_c)}/{RUNS_SCALE}",
        "GA (s)": round(statistics.mean(ga_t), 2),
        "ACO gap TB (%)": round(100 * (statistics.mean(aco_c) - hk_c) / hk_c, 2),
        "ACO chạm tối ưu": f"{sum(abs(x - hk_c) < 1e-6 for x in aco_c)}/{RUNS_SCALE}",
        "ACO (s)": round(statistics.mean(aco_t), 2),
    })
    print(rows[-1])
table2 = pd.DataFrame(rows)
table2.to_csv("results/bang2_tang_n.csv", index=False, encoding="utf-8-sig")

fig, axs = plt.subplots(1, 2, figsize=(10, 4))
axs[0].plot(table2["n"], table2["Held-Karp (s)"], "o-", label="Held-Karp")
axs[0].plot(table2["n"], table2["ILP (s)"], "s-", label="ILP-MTZ")
axs[0].plot(table2["n"], table2["GA (s)"], "^-", label="GA")
axs[0].plot(table2["n"], table2["ACO (s)"], "d-", label="ACO")
axs[0].set_yscale("log")
axs[0].set_xlabel("n (số bảo tàng)")
axs[0].set_ylabel("Thời gian (giây, thang log)")
axs[0].set_title("Thời gian chạy theo n")
axs[0].legend()
axs[1].plot(table2["n"], table2["GA gap TB (%)"], "^-", label="GA")
axs[1].plot(table2["n"], table2["ACO gap TB (%)"], "d-", label="ACO")
axs[1].set_xlabel("n (số bảo tàng)")
axs[1].set_ylabel("Gap trung bình so với tối ưu (%)")
axs[1].set_title("Chất lượng nghiệm theo n")
axs[1].legend()
fig.tight_layout()
fig.savefig("results/tang_n.png", dpi=200)
print("\nĐã lưu kết quả vào thư mục results/")