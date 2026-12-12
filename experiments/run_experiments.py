"""Експериментальне дослідження системи ZT Transport.

Запуск:  python -m experiments.run_experiments           (повний, ≈ 4–6 хв)
         python -m experiments.run_experiments --quick   (скорочений, ≈ 1 хв)
Результати (CSV, PNG, results.md) — у каталозі experiments/results/.

E1. Очищення GPS: 5 методів × 3 запуски; чутливість до рівня шуму GPS.
E2. Прогноз часу прибуття: 4 методи × 3 запуски; похибка за горизонтом; важливість ознак.
E3. Виявлення заторів: 4 методи × 3 запуски; чутливість до порогу z-оцінки.
E4. Пошук маршруту: Дейкстра vs A* на графі міста й ґратках до 40 000 вузлів.
E5. Оцінювання тривалості поїздок таксі: 3 джерела швидкостей.
E6. Продуктивність етапів збору та обробки.
"""
from __future__ import annotations

import argparse
import statistics as st
import sys
import time
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.city import CITY  # noqa: E402
from app.cleaning import METHODS as CLEAN_METHODS, clean_track  # noqa: E402
from app.congestion import METHODS as JAM_METHODS, CongestionDetector, event_metrics, label_bins, to_events  # noqa: E402
from app.eta import METHODS as ETA_METHODS, NUM_FEATURES, ETAPredictor, build_samples, eta_metrics, sensor_ratio_table  # noqa: E402
from app.evaluation import cleaning_quality, prf  # noqa: E402
from app.geo import to_xy  # noqa: E402
from app.processing import process_trips  # noqa: E402
from app.routing import astar, city_graph, city_heuristic, dijkstra, grid_graph  # noqa: E402
from app.simulate import START_DATE, Simulator, set_calendar  # noqa: E402
from app.storage import Storage  # noqa: E402
from app.collect.ingest import ingest  # noqa: E402
from app.taxi import METHODS as TAXI_METHODS, TravelTimeEstimator, live_speed_table  # noqa: E402

OUT = ROOT / "experiments" / "results"
REPORT: list[str] = []
NAMES = {"raw": "Без обробки", "speed": "Фільтр швидкості", "median": "Швидкість + медіанний", "kalman": "Калман (gating)",
         "hybrid": "Гібридний (Калман + медіанний)", "schedule": "За розкладом", "historical": "Історичне середнє",
         "ridge": "Лінійна регресія (Ridge)", "gboost": "Градієнтний бустинг", "rule": "Порогове правило",
         "zscore": "Робастна z-оцінка", "iforest": "Isolation Forest", "combined": "Комбінований (z + швидкість)",
         "free": "Вільний рух", "profile": "Історичний профіль", "realtime": "Поточні швидкості"}
COL = ["#8a93a6", "#d98a00", "#7aa2ff", "#2f5fd0", "#2f7d4f"]
plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def md(header, rows):
    f = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)  # noqa: E731
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] +
                     ["| " + " | ".join(f(v) for v in r) + " |" for r in rows])


def section(title, header, rows, csv_name, note=""):
    pd.DataFrame(rows, columns=header).to_csv(OUT / csv_name, index=False, encoding="utf-8-sig")  # BOM — щоб Excel у Windows коректно показав кирилицю
    REPORT.append(f"\n## {title}\n")
    if note:
        REPORT.append(note + "\n")
    REPORT.append(md(header, rows))
    print(f"\n=== {title} ===\n" + md(header, rows))


def pm(v):
    return f"{st.mean(v):.3f} ± {st.pstdev(v):.3f}" if len(v) > 1 else f"{v[0]:.3f}"


def run_world(seed, days):
    sim = Simulator(seed=seed).run(days=days)
    clean, track, arr = process_trips(sim.gps, sim.stop_times, sim.trips, "kalman")
    return sim, track, arr


# ---------------------------------------------------------------------------------
def e1_cleaning(worlds):
    agg = defaultdict(lambda: defaultdict(list))
    for sim, _, _ in worlds:
        d = sim.days - 1
        tr = sim.trips[sim.trips.day == d]
        q = cleaning_quality(sim.gps[sim.gps.trip_id.isin(tr.trip_id)], sim.stop_times[sim.stop_times.trip_id.isin(tr.trip_id)], tr)
        for m, v in q.items():
            for k, x in v.items():
                agg[m][k].append(x)
    rows = [[NAMES[m], pm(v["pos_rmse"]), pm(v["speed_rmse"]), pm(v["outlier_precision"]), pm(v["outlier_recall"]),
             pm(v["arr_mae"])] for m, v in agg.items()]
    section("E1. Очищення GPS-треків (тестовий день, 3 запуски; середнє ± σ)",
            ["Метод", "RMSE положення, м", "RMSE швидкості, м/с", "Викиди: Precision", "Викиди: Recall", "MAE прибуття, с"],
            rows, "e1_cleaning.csv", "Шум GPS σ = 10 м, викиди 1,5 % (250–900 м), пропуски 3 %, період 20 с.")
    # чутливість до шуму
    noise_levels = [5, 10, 20, 30]
    res = defaultdict(list)
    for sigma in noise_levels:
        sim = Simulator(seed=11, gps_noise=sigma).run(days=1, taxi_per_day=10)
        trips = sim.trips.head(250)
        g = sim.gps[sim.gps.trip_id.isin(trips.trip_id)]
        for m in CLEAN_METHODS:
            se, n = 0.0, 0
            for _, gg in g.groupby("trip_id"):
                gg = gg.sort_values("t")
                x, y = to_xy(gg.lat.values, gg.lon.values)
                tx, ty = to_xy(gg.true_lat.values, gg.true_lon.values)
                tc, xc, yc, _ = clean_track(gg.t.values, x, y, m)
                ex, ey = np.interp(gg.t.values, tc, xc), np.interp(gg.t.values, tc, yc)
                se += float(np.sum((ex - tx) ** 2 + (ey - ty) ** 2))
                n += len(gg)
            res[m].append(np.sqrt(se / n))
    section("E1a. RMSE положення (м) залежно від шуму GPS", ["Метод"] + [f"σ = {s} м" for s in noise_levels],
            [[NAMES[m]] + [round(v, 1) for v in res[m]] for m in CLEAN_METHODS], "e1_noise.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    ms = list(agg)
    ax[0].bar([NAMES[m].replace(" (", "\n(") for m in ms], [st.mean(agg[m]["pos_rmse"]) for m in ms], color=COL)
    ax[0].set_ylabel("RMSE положення, м")
    ax[0].set_title("Похибка положення після очищення")
    ax[0].tick_params(axis="x", labelsize=7)
    for i, m in enumerate(CLEAN_METHODS):
        ax[1].plot(noise_levels, res[m], marker="o", color=COL[i], label=NAMES[m])
    ax[1].set_xlabel("СКВ шуму GPS, м")
    ax[1].set_ylabel("RMSE, м")
    ax[1].set_title("Чутливість до рівня шуму")
    ax[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "e1_cleaning.png")
    plt.close(fig)


def e2_eta(worlds):
    agg = defaultdict(lambda: defaultdict(list))
    horizon = defaultdict(lambda: defaultdict(list))
    imp_rows = None
    for k, (sim, track, arr) in enumerate(worlds):
        D = sim.days - 1
        ratio = sensor_ratio_table(sim.sensors)
        S = build_samples(track, arr, sim.trips, ratio)
        tr, te = S[S.day < D], S[S.day == D]
        P = ETAPredictor().fit(tr, arr[arr.trip_id.isin(sim.trips[sim.trips.day < D].trip_id)], sim.trips)
        for m in ETA_METHODS:
            p = P.predict(te, m)
            for key, v in eta_metrics(te.y_true.values, p).items():
                agg[m][key].append(v)
            err = np.abs(p - te.y_true.values)
            for h in range(1, 9):
                mask = te.n_stops.values == h
                if mask.any():
                    horizon[m][h].append(float(err[mask].mean()))
        if k == 0:
            from sklearn.inspection import permutation_importance
            sub = te.sample(n=min(4000, len(te)), random_state=0)
            pi = permutation_importance(P.models["gboost"], sub[NUM_FEATURES + ["route_id"]], sub.y_true, n_repeats=3,
                                        random_state=0, scoring="neg_mean_absolute_error")
            imp_rows = sorted(zip(NUM_FEATURES + ["route_id"], pi.importances_mean), key=lambda x: -x[1])
            n_train, n_test = len(tr), len(te)
    sp = lambda v: f"{v:,}".replace(",", " ")  # noqa: E731
    section(f"E2. Прогноз часу прибуття (навчання — 4 дні, тест — 5-й день; ≈{sp(n_train)} / {sp(n_test)} прикладів)",
            ["Метод", "MAE, с", "RMSE, с", "MAPE, %", "У межах ±60 с, %"],
            [[NAMES[m], pm(v["mae"]), pm(v["rmse"]), pm(v["mape"]), pm(v["within60"])] for m, v in agg.items()], "e2_eta.csv")
    section("E2a. MAE (с) залежно від кількості зупинок до цілі", ["Метод"] + [str(h) for h in range(1, 9)],
            [[NAMES[m]] + [round(st.mean(horizon[m][h]), 1) for h in range(1, 9)] for m in ETA_METHODS], "e2_horizon.csv")
    names = {"rem_dist": "відстань до зупинки", "n_stops": "кількість зупинок", "hour_sin": "година (sin)",
             "hour_cos": "година (cos)", "weekend": "вихідний", "cur_delay": "поточна затримка", "veh_speed": "швидкість ТЗ (5 хв)",
             "sched_rem": "час за розкладом", "net_ratio": "швидкість потоку (детектори)", "route_id": "маршрут"}
    section("E2b. Важливість ознак градієнтного бустингу (зростання MAE при перемішуванні ознаки, с)", ["Ознака", "ΔMAE, с"],
            [[names[f], round(float(v), 1)] for f, v in imp_rows], "e2_importance.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for i, m in enumerate(ETA_METHODS):
        ax[0].plot(range(1, 9), [st.mean(horizon[m][h]) for h in range(1, 9)], marker="o", color=COL[i], label=NAMES[m])
    ax[0].set_xlabel("Зупинок до цілі")
    ax[0].set_ylabel("MAE, с")
    ax[0].set_title("Похибка прогнозу за горизонтом")
    ax[0].legend(fontsize=7)
    f, v = zip(*imp_rows[::-1])
    ax[1].barh([names[x] for x in f], v, color="#2f7d4f")
    ax[1].set_xlabel("ΔMAE, с")
    ax[1].set_title("Важливість ознак (бустинг)")
    fig.tight_layout()
    fig.savefig(OUT / "e2_eta.png")
    plt.close(fig)


def e3_congestion(worlds):
    agg = defaultdict(lambda: defaultdict(list))
    zgrid = [-2.0, -2.5, -3.0, -3.5, -4.0]
    zres = defaultdict(list)
    for sim, _, _ in worlds:
        D = sim.days - 1
        det = CongestionDetector().fit(sim.sensors[sim.sensors.day < D])
        y = label_bins(sim.sensors, sim.jams)
        te = (sim.sensors.day == D).values
        sub = sim.sensors[te].reset_index(drop=True)
        for m in JAM_METHODS:
            p = det.predict(sub, m)
            r = prf(y[te], p)
            ev = event_metrics(sim.jams[sim.jams.day == D], to_events(sub, p))
            for k, v in {**r, **ev}.items():
                agg[m][k].append(v)
        for z in zgrid:
            det.z_thr = z
            zres[z].append(prf(y[te], det.predict(sub, "zscore"))["f1"])
            det.z_thr = -3.0
    section("E3. Виявлення заторів (тестовий день, 3 запуски)",
            ["Метод", "Precision", "Recall", "F1", "Повнота подій", "Хибних подій за день"],
            [[NAMES[m], pm(v["precision"]), pm(v["recall"]), pm(v["f1"]), pm(v["event_recall"]),
              f"{st.mean(v['false_events']):.1f}"] for m, v in agg.items()], "e3_congestion.csv",
            "Еталон — випадкові затори (ДТП, ремонти), що накладаються на регулярні ранкові та вечірні піки.")
    section("E3a. F1 робастної z-оцінки залежно від порогу", ["Поріг z"] + [str(z) for z in zgrid],
            [["F1"] + [round(st.mean(zres[z]), 3) for z in zgrid]], "e3_threshold.csv")
    fig, ax = plt.subplots(figsize=(6, 3.2))
    x = np.arange(len(JAM_METHODS))
    for i, k in enumerate(("precision", "recall", "f1")):
        ax.bar(x + (i - 1) * 0.25, [st.mean(agg[m][k]) for m in JAM_METHODS], 0.25, label=k.capitalize() if k != "f1" else "F1",
               color=["#7aa2ff", "#f2b84b", "#2f7d4f"][i])
    ax.set_xticks(x, [NAMES[m].replace(" (", "\n(") for m in JAM_METHODS], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.set_title("Якість виявлення заторів")
    fig.tight_layout()
    fig.savefig(OUT / "e3_congestion.png")
    plt.close(fig)


def e4_routing(quick):
    rng = np.random.default_rng(5)
    rows, curves = [], defaultdict(list)
    adj = city_graph(CITY)
    vmax = max(e.vff for e in CITY.edges) * 1.05
    nodes = list(CITY.nodes)
    stats = defaultdict(list)
    for _ in range(300):
        a, b = rng.choice(nodes, 2, replace=False)
        for name, fn in (("dijkstra", lambda: dijkstra(adj, a, b)), ("astar", lambda: astar(adj, a, b, city_heuristic(CITY, b, vmax)))):
            t0 = time.perf_counter(); r = fn(); dt = (time.perf_counter() - t0) * 1e3
            stats[name].append((r.expanded, dt, r.cost))
    same = np.mean([abs(x[2] - y[2]) < 1e-6 for x, y in zip(stats["dijkstra"], stats["astar"])])
    rows.append(["Граф Житомира", len(CITY.nodes), round(np.mean([s[0] for s in stats["dijkstra"]]), 1),
                 round(np.mean([s[0] for s in stats["astar"]]), 1), round(np.mean([s[1] for s in stats["dijkstra"]]), 3),
                 round(np.mean([s[1] for s in stats["astar"]]), 3), f"{same * 100:.0f} %"])
    sizes = [10, 30, 60, 100] if quick else [10, 30, 60, 100, 150, 200]
    for n in sizes:
        g, heur = grid_graph(n, rng)
        q = 30 if n >= 150 else 60
        s = defaultdict(list)
        for _ in range(q):
            a = (int(rng.integers(n)), int(rng.integers(n)))
            b = (int(rng.integers(n)), int(rng.integers(n)))
            if a == b:
                continue
            t0 = time.perf_counter(); rd = dijkstra(g, a, b); td = time.perf_counter() - t0
            t0 = time.perf_counter(); ra = astar(g, a, b, heur(b)); ta = time.perf_counter() - t0
            s["de"].append(rd.expanded); s["ae"].append(ra.expanded); s["dt"].append(td * 1e3); s["at"].append(ta * 1e3)
            s["same"].append(abs(rd.cost - ra.cost) < 1e-6)
        rows.append([f"Ґратка {n}×{n}", n * n, round(np.mean(s["de"]), 1), round(np.mean(s["ae"]), 1), round(np.mean(s["dt"]), 3),
                     round(np.mean(s["at"]), 3), f"{np.mean(s['same']) * 100:.0f} %"])
        for k in ("de", "ae", "dt", "at"):
            curves[k].append(np.mean(s[k]))
    section("E4. Пошук найшвидшого маршруту: алгоритм Дейкстри vs A*",
            ["Граф", "Вузлів", "Розкрито: Дейкстра", "Розкрито: A*", "Час Дейкстри, мс", "Час A*, мс", "Однакова вартість"],
            rows, "e4_routing.csv", "Ґратки з випадковими вагами (час проїзду ланки ≥ довжина / v_max); евристика A* — відстань по прямій / v_max.")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.3))
    nn = [n * n for n in sizes]
    ax[0].plot(nn, curves["de"], marker="o", label="Дейкстра", color="#8a93a6"); ax[0].plot(nn, curves["ae"], marker="o", label="A*", color="#2f5fd0")
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("Кількість вузлів"); ax[0].set_ylabel("Розкрито вузлів"); ax[0].legend()
    ax[1].plot(nn, curves["dt"], marker="o", label="Дейкстра", color="#8a93a6"); ax[1].plot(nn, curves["at"], marker="o", label="A*", color="#2f5fd0")
    ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("Кількість вузлів"); ax[1].set_ylabel("Час запиту, мс"); ax[1].legend()
    fig.suptitle("Масштабованість алгоритмів пошуку маршруту")
    fig.tight_layout()
    fig.savefig(OUT / "e4_routing.png")
    plt.close(fig)


def e5_taxi(worlds):
    agg = defaultdict(lambda: defaultdict(list))
    for sim, _, _ in worlds:
        D = sim.days - 1
        tte = TravelTimeEstimator().fit(sim.sensors[sim.sensors.day < D])
        live = live_speed_table(sim.sensors)
        tx = sim.taxi[sim.taxi.day == D].sample(n=400, random_state=2)
        actual = (tx.t_end - tx.t_start).values
        for m in TAXI_METHODS:
            pred = np.array([tte.estimate(r.origin, r.dest, m, r.day, r.t_start, live)[0] for r in tx.itertuples()])
            err = pred - actual
            agg[m]["mae"].append(float(np.abs(err).mean()))
            agg[m]["mape"].append(float((np.abs(err) / actual).mean() * 100))
            agg[m]["bias"].append(float(err.mean()))
    section("E5. Оцінювання тривалості поїздки таксі за маршрутом A* (400 поїздок тестового дня × 3 запуски)",
            ["Швидкості ланок", "MAE, с", "MAPE, %", "Зміщення, с"],
            [[NAMES[m], pm(v["mae"]), pm(v["mape"]), pm(v["bias"])] for m, v in agg.items()], "e5_taxi.csv")


def e6_performance(quick):
    rows = []
    for days in ([2, 4] if quick else [2, 4, 6, 8]):
        t0 = time.perf_counter(); sim = Simulator(seed=3).run(days=days, taxi_per_day=500); t_sim = time.perf_counter() - t0
        store = Storage(":memory:")
        t0 = time.perf_counter(); ingest(store, "gps", sim.gps, "exp"); t_ing = time.perf_counter() - t0
        times = {}
        for m in ("speed", "kalman", "hybrid"):
            t0 = time.perf_counter()
            for _, g in sim.gps.groupby("trip_id", sort=False):
                x, y = to_xy(g.lat.values, g.lon.values)
                clean_track(g.t.values, x, y, m)
            times[m] = time.perf_counter() - t0
        t0 = time.perf_counter(); process_trips(sim.gps, sim.stop_times, sim.trips, "kalman"); t_proc = time.perf_counter() - t0
        n = len(sim.gps)
        rows.append([days, n, round(t_sim, 1), f"{n / t_ing:,.0f}".replace(",", " "), f"{n / times['speed']:,.0f}".replace(",", " "),
                     f"{n / times['kalman']:,.0f}".replace(",", " "), f"{n / times['hybrid']:,.0f}".replace(",", " "), round(t_proc, 1)])
    section("E6. Продуктивність (одне ядро CPU)", ["Днів", "GPS-точок", "Симуляція, с", "Збір у БД, точок/с",
                                                   "Фільтр швидкості, точок/с", "Калман, точок/с", "Гібридний, точок/с",
                                                   "Повна обробка AVL, с"], rows, "e6_performance.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    set_calendar(START_DATE)        # фіксований календар 16–20.11.2026 (пн–пт) для відтворюваності
    seeds = [1] if a.quick else [1, 2, 3]
    t0 = time.time()
    REPORT.append("# Результати експериментів ZT Transport\n")
    print("Моделювання даних для експериментів...")
    worlds = [run_world(s, 3 if a.quick else 5) for s in seeds]
    e1_cleaning(worlds)
    e2_eta(worlds)
    e3_congestion(worlds)
    e4_routing(a.quick)
    e5_taxi(worlds)
    e6_performance(a.quick)
    (OUT / "results.md").write_text("\n".join(REPORT) + "\n", encoding="utf-8")
    print(f"\nГотово за {time.time() - t0:.0f} с. Результати: {OUT}")


if __name__ == "__main__":
    main()
