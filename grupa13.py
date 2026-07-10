"""Grupa 13 — robust / anomalija (Loto 7/39)."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np

SEED = 39
FRONT_N = 39
FRONT_SELECT = 7
CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "loto7_4648_k55.csv"

np.random.seed(SEED)


def load_draws(csv_path: Path = CSV_PATH) -> np.ndarray:
    draws = []
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        for row in csv.reader(f):
            if len(row) < FRONT_SELECT:
                continue
            try:
                draw = sorted(int(x.strip()) for x in row[:FRONT_SELECT])
            except ValueError:
                continue
            if len(draw) == FRONT_SELECT and all(1 <= x <= FRONT_N for x in draw):
                if len(set(draw)) == FRONT_SELECT:
                    draws.append(draw)
    if not draws:
        raise ValueError(f"Nema validnih kola u {csv_path}")
    return np.array(draws, dtype=int)


def draw_features(draws: np.ndarray) -> np.ndarray:
    rows = []
    for d in draws:
        nums = d.tolist()
        s = sum(nums)
        odd = sum(1 for x in nums if x % 2)
        span = nums[-1] - nums[0]
        cons = sum(1 for i in range(6) if nums[i + 1] - nums[i] == 1)
        low = sum(1 for x in nums if x <= 13)
        mid = sum(1 for x in nums if 14 <= x <= 26)
        high = sum(1 for x in nums if x >= 27)
        rows.append([s, odd, span, cons, low, mid, high])
    return np.array(rows, dtype=float)


def zscore_mad(series: np.ndarray) -> dict:
    """Z-score i robust MAD z-score na sumi (ceo CSV)."""
    x = np.asarray(series, dtype=float)
    z = (x - x.mean()) / (x.std() + 1e-12)
    med = np.median(x)
    mad = np.median(np.abs(x - med)) + 1e-12
    rz = 0.6745 * (x - med) / mad
    return {
        "z_abs_top": sorted(((int(i), float(z[i])) for i in range(len(z))), key=lambda t: -abs(t[1]))[:10],
        "mad_z_abs_top": sorted(((int(i), float(rz[i])) for i in range(len(rz))), key=lambda t: -abs(t[1]))[:10],
        "n_z_gt3": int(np.sum(np.abs(z) > 3)),
        "n_mad_gt3": int(np.sum(np.abs(rz) > 3)),
    }


def iqr_outliers(series: np.ndarray) -> dict:
    x = np.asarray(series, dtype=float)
    q1, q3 = np.percentile(x, [25, 75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (x < lo) | (x > hi)
    idx = np.where(mask)[0]
    return {
        "q1": float(q1),
        "q3": float(q3),
        "iqr": float(iqr),
        "fence": (float(lo), float(hi)),
        "n_outliers": int(mask.sum()),
        "outlier_idx_head": [int(i) for i in idx[:10]],
    }


def lof_scores(x: np.ndarray, k: int = 20) -> np.ndarray:
    """Local Outlier Factor (brute kNN)."""
    n = len(x)
    # pairwise distances
    d2 = ((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)
    np.fill_diagonal(d2, np.inf)
    knn_idx = np.argsort(d2, axis=1)[:, :k]
    knn_d = np.take_along_axis(np.sqrt(d2), knn_idx, axis=1)
    # reachability distance
    kdist = knn_d[:, -1]
    lrd = np.zeros(n)
    for i in range(n):
        rd = np.maximum(kdist[knn_idx[i]], knn_d[i])
        lrd[i] = 1.0 / (rd.mean() + 1e-12)
    lof = np.zeros(n)
    for i in range(n):
        lof[i] = float(np.mean(lrd[knn_idx[i]]) / (lrd[i] + 1e-12))
    return lof


def isolation_forest(x: np.ndarray, n_trees: int = 39, sample_size: int = 256) -> np.ndarray:
    """Isolation Forest — anomaly score (viši = anomalnije)."""
    rng = np.random.default_rng(SEED)
    n, d = x.shape
    ss = min(sample_size, n)
    lim = int(np.ceil(np.log2(ss)))

    def build(idxs: np.ndarray, depth: int):
        if depth >= lim or len(idxs) <= 1:
            return ("leaf", len(idxs), depth)
        feat = int(rng.integers(0, d))
        col = x[idxs, feat]
        lo, hi = float(col.min()), float(col.max())
        if hi <= lo:
            return ("leaf", len(idxs), depth)
        thr = float(rng.uniform(lo, hi))
        left = idxs[col < thr]
        right = idxs[col >= thr]
        if len(left) == 0 or len(right) == 0:
            return ("leaf", len(idxs), depth)
        return ("node", feat, thr, build(left, depth + 1), build(right, depth + 1))

    def walk(node, point) -> float:
        if node[0] == "leaf":
            nn, depth = node[1], node[2]
            return depth + _c_factor(nn)
        _, feat, thr, left, right = node
        return walk(left if point[feat] < thr else right, point)

    scores = np.zeros(n)
    for _ in range(n_trees):
        idx = rng.choice(n, size=ss, replace=False)
        tree = build(idx, 0)
        for i in range(n):
            scores[i] += walk(tree, x[i])
    scores /= n_trees
    c = _c_factor(ss)
    return np.power(2.0, -scores / (c + 1e-12))


def _c_factor(n: int) -> float:
    if n <= 1:
        return 0.0
    return 2.0 * (np.log(n - 1) + 0.5772156649) - 2.0 * (n - 1) / n


def elliptic_envelope_mahal(x: np.ndarray) -> dict:
    """
    Elliptic envelope proxy: robust center (median) + covariance,
    Mahalanobis distance — top anomalije.
    """
    center = np.median(x, axis=0)
    xc = x - center
    cov = np.cov(xc, rowvar=False) + np.eye(x.shape[1]) * 1e-6
    try:
        inv = np.linalg.inv(cov)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(cov)
    md = np.sqrt(np.sum((xc @ inv) * xc, axis=1))
    top = sorted(((int(i), float(md[i])) for i in range(len(md))), key=lambda t: -t[1])[:10]
    return {"mahal_top": top, "mahal_mean": float(md.mean()), "mahal_last": float(md[-1])}


def leverage_influence(draws: np.ndarray) -> dict:
    """
    Leverage na presence: dijagonala H = X(X'X)+ X' (hat matrix).
    Visok leverage = neuobičajen obrazac presence.
    """
    x = np.zeros((len(draws), FRONT_N), dtype=float)
    for i, draw in enumerate(draws):
        for n in draw.tolist():
            x[i, n - 1] = 1.0
    # add intercept
    x1 = np.column_stack([np.ones(len(x)), x])
    try:
        xtx = x1.T @ x1 + np.eye(x1.shape[1]) * 1e-6
        hdiag = np.sum((x1 @ np.linalg.inv(xtx)) * x1, axis=1)
    except np.linalg.LinAlgError:
        hdiag = np.zeros(len(x))
    top = sorted(((int(i), float(hdiag[i])) for i in range(len(hdiag))), key=lambda t: -t[1])[:10]
    return {"leverage_top": top, "leverage_last": float(hdiag[-1]), "leverage_mean": float(hdiag.mean())}


def one_class_boundary(x: np.ndarray, nu: float = 0.05) -> dict:
    """
    One-Class SVM proxy: sferni / elipsoidni skor oko centra —
    udeo tačaka van (1-nu) kvantila Mahalanobis.
    """
    ee = elliptic_envelope_mahal(x)
    md = np.array([v for _, v in sorted(
        ((i, float(np.linalg.norm((x[i] - np.median(x, axis=0))))) for i in range(len(x))),
        key=lambda t: t[0],
    )])
    # proper mahal again
    center = np.median(x, axis=0)
    xc = x - center
    cov = np.cov(xc, rowvar=False) + np.eye(x.shape[1]) * 1e-6
    inv = np.linalg.pinv(cov)
    md = np.sqrt(np.sum((xc @ inv) * xc, axis=1))
    thr = float(np.quantile(md, 1.0 - nu))
    return {
        "threshold": thr,
        "n_outside": int(np.sum(md > thr)),
        "last_outside": bool(md[-1] > thr),
        "last_score": float(md[-1]),
        "nu": nu,
    }


def learn_next_rule(draws: np.ndarray) -> dict:
    """
    Pravilo next iz grupe 13:
    anomalije = lom obrasca; skor brojeva iz NORMALNIH (ne-outlier) kola
    bliskih last po feature prostoru, plus anti-score iz jakih anomalija.
    """
    feat = draw_features(draws)
    # z-score features
    mu, sd = feat.mean(axis=0), feat.std(axis=0) + 1e-12
    fz = (feat - mu) / sd

    lof = lof_scores(fz, k=20)
    iso = isolation_forest(fz, n_trees=39, sample_size=min(256, len(fz)))
    # combined anomaly rank
    anom = 0.5 * (lof / (lof.max() + 1e-12)) + 0.5 * (iso / (iso.max() + 1e-12))
    thr = float(np.quantile(anom, 0.90))
    normal_mask = anom <= thr
    anomaly_mask = anom > thr

    last = draws[-1]
    last_f = fz[-1]
    # sličnost normalnih kola last-u
    normals = np.where(normal_mask)[0]
    normals = normals[normals < len(draws) - 1]  # need next
    if len(normals) == 0:
        normals = np.arange(len(draws) - 1)

    d = np.linalg.norm(fz[normals] - last_f, axis=1)
    order = np.argsort(d)[:100]
    neigh = normals[order]

    nxt = Counter()
    for i in neigh:
        for n in draws[i + 1].tolist():
            nxt[int(n)] += 1
    max_n = max(nxt.values()) if nxt else 1

    # anomaly co-occurrence: brojevi česti u anomalnim kolima — blagi minus
    anom_idx = np.where(anomaly_mask)[0]
    ac = Counter(draws[anom_idx].reshape(-1).tolist()) if len(anom_idx) else Counter()
    max_a = max(ac.values()) if ac else 1

    freq = Counter(draws.reshape(-1).tolist())
    max_f = max(freq.values()) if freq else 1

    number_score = {}
    for y in range(1, FRONT_N + 1):
        number_score[y] = (
            1.4 * (nxt.get(y, 0) / max_n)
            + 0.25 * (freq.get(y, 0) / max_f)
            - 0.35 * (ac.get(y, 0) / max_a)
        )

    return {
        "number_score": number_score,
        "last_draw": [int(v) for v in last.tolist()],
        "target_sum": float(draws[neigh + 1].sum(axis=1).mean()) if len(neigh) else float(draws.sum(axis=1).mean()),
        "n_normal_neighbors": int(len(neigh)),
        "last_anomaly": float(anom[-1]),
        "anomaly_thr90": thr,
        "n_anomalies": int(anomaly_mask.sum()),
    }


def _combo_fit(combo: list[int], rule: dict) -> float:
    score = sum(rule["number_score"][x] for x in combo)
    score -= 0.02 * abs(sum(combo) - rule["target_sum"])
    return score


def predict_next_from_rule(draws: np.ndarray, rule: dict | None = None) -> list[int]:
    if rule is None:
        rule = learn_next_rule(draws)
    ranked = sorted(rule["number_score"], key=lambda n: (-rule["number_score"][n], n))
    best = None
    best_fit = -1e18
    for start in range(0, min(20, FRONT_N - FRONT_SELECT + 1)):
        base = sorted(ranked[start : start + FRONT_SELECT])
        for repl in ranked[:28]:
            cand = sorted(set(base[1:] + [repl]))
            if len(cand) != FRONT_SELECT:
                continue
            fit = _combo_fit(cand, rule)
            if fit > best_fit:
                best_fit = fit
                best = cand
    return best if best is not None else sorted(ranked[:FRONT_SELECT])


def run_grupa13(csv_path: Path = CSV_PATH) -> None:
    draws = load_draws(csv_path)
    print(f"CSV: {csv_path.name}")
    print(f"Kola: {len(draws)} | seed={SEED} | 7/39 | grupa13")
    print()

    sums = draws.sum(axis=1).astype(float)
    print("=== z-score / MAD (suma) ===")
    print(zscore_mad(sums))
    print()

    print("=== IQR outliers (suma) ===")
    print(iqr_outliers(sums))
    print()

    feat = draw_features(draws)
    mu, sd = feat.mean(axis=0), feat.std(axis=0) + 1e-12
    fz = (feat - mu) / sd

    print("=== LOF top10 (feature) ===")
    lof = lof_scores(fz, k=20)
    top_lof = sorted(((int(i), float(lof[i])) for i in range(len(lof))), key=lambda t: -t[1])[:10]
    print(top_lof)
    print()

    print("=== Isolation Forest top10 ===")
    iso = isolation_forest(fz)
    top_iso = sorted(((int(i), float(iso[i])) for i in range(len(iso))), key=lambda t: -t[1])[:10]
    print(top_iso)
    print()

    print("=== elliptic / Mahalanobis ===")
    print(elliptic_envelope_mahal(fz))
    print()

    print("=== One-Class boundary proxy ===")
    print(one_class_boundary(fz))
    print()

    print("=== leverage (presence hat) ===")
    print(leverage_influence(draws))
    print()

    print("=== pravilo → next (grupa 13) ===")
    rule = learn_next_rule(draws)
    combo = predict_next_from_rule(draws, rule)
    print(
        "rule:",
        {
            "last_draw": rule["last_draw"],
            "target_sum": round(rule["target_sum"], 2),
            "n_normal_neighbors": rule["n_normal_neighbors"],
            "last_anomaly": round(rule["last_anomaly"], 4),
            "n_anomalies": rule["n_anomalies"],
        },
    )
    print("next:", combo)


if __name__ == "__main__":
    run_grupa13()


"""
13. Robust / anomalija (trag „loma“ obrasca)
z-score/MAD, IQR, LOF, isolation forest, One-Class SVM, elliptic envelope,
influence measures, leverage
"""




"""
CSV: loto7_4648_k55.csv
Kola: 4648 | seed=39 | 7/39 | grupa13

=== z-score / MAD (suma) ===
{'z_abs_top': [(1849, -3.3419897880986036), (741, 3.274732258198809), (1464, 3.2024183560534825), (1574, -3.1973619838079497), (2591, 3.1662614049808187), (2711, 3.1662614049808187), (2165, -3.1612050327352863), (3754, -3.0888911305899596), (2480, -3.0527341795172958), (3373, 3.021633600690165)], 'mad_z_abs_top': [(1849, -3.199551282051118), (741, 3.1303717948716345), (1464, 3.061192307692151), (1574, -3.061192307692151), (2165, -3.026602564102409), (2591, 3.026602564102409), (2711, 3.026602564102409), (3754, -2.9574230769229257), (2480, -2.9228333333331835), (3373, 2.8882435897434418)], 'n_z_gt3': 10, 'n_mad_gt3': 7}

=== IQR outliers (suma) ===
{'q1': 121.0, 'q3': 160.0, 'iqr': 39.0, 'fence': (62.5, 218.5), 'n_outliers': 16, 'outlier_idx_head': [31, 246, 722, 741, 1464, 1574, 1849, 2165, 2480, 2591]}

=== LOF top10 (feature) ===
[(2711, 1.840691788214377), (1849, 1.8162194747158664), (4598, 1.658334286512884), (3247, 1.6582538954881643), (2480, 1.6334846798735223), (246, 1.5541373224799129), (1055, 1.5502134270163959), (4442, 1.549721322950119), (1786, 1.536366659485136), (1646, 1.524175136354113)]

=== Isolation Forest top10 ===
[(2711, 0.729906017539474), (1849, 0.7163947679118144), (4442, 0.7020079010389781), (2734, 0.7017107684737763), (934, 0.6945276748112906), (670, 0.6943923972310792), (4087, 0.6943923972310792), (2739, 0.6914873004207723), (31, 0.6869139513466378), (4173, 0.6819565217468705)]

=== elliptic / Mahalanobis ===
{'mahal_top': [(1849, 504.85922664736415), (2711, 504.85884471301887), (4442, 504.8481660355231), (2739, 504.84773934176275), (2734, 504.8454529252264), (2480, 504.8410371716663), (2591, 504.83987418390075), (1574, 504.8392118026462), (3754, 504.83748151296504), (2819, 504.8366676425968)], 'mahal_mean': 504.81639500720695,'mahal_last': 504.814461405312}

=== One-Class boundary proxy ===
{'threshold': 504.82331079967724, 'n_outside': 233, 'last_outside': False, 'last_score': 504.8144613394666, 'nu': 0.05}

=== leverage (presence hat) ===
{'leverage_top': [(207, 0.008999757881611004), (3144, 0.008985050601040712), (878, 0.008970311559096444), (3200, 0.008935814303185907), (1754, 0.008934320227126591), (21, 0.008932001766879694), (4644, 0.008931517333621741), (2964, 0.008931333977670874), (3018, 0.008930719495765516), (3465, 0.008919408843212295)], 'leverage_last': 0.008247824422142003, 'leverage_mean': 0.008390705727257782}

=== pravilo → next (grupa 13) ===
rule: {'last_draw': [3, 7, 12, 13, 18, 24, 29], 'target_sum': 138.26, 'n_normal_neighbors': 100, 'last_anomaly': 0.5618, 'n_anomalies': 465}
next: [9, 10, 15, 19, 24, 34, 35]
"""
