"""Offline CSI, adherence and speed-stratified commitment gap."""

import numpy as np
import pandas as pd

BASELINES = ("apt", "lofi", "tome", "random_split", "apt+logbias", "tome+logbias", "random_split+logbias")


def choose_baseline(cells):
    """Choose at rho 0.5 using median across seeds, with CSI as a tie-breaker."""
    candidates = pd.DataFrame([r for r in cells if r["method"] in BASELINES and float(r["rho_target"]) == 0.5
                               and r.get("ade_p") is not None])
    if candidates.empty:
        raise ValueError("The final comparison needs a measured baseline at rho = 0.5")
    scores = candidates.reindex(columns=["method", "ade_p", "csi"]).groupby("method", as_index=False).median()
    ranked = scores.sort_values(["ade_p", "csi", "method"], ascending=[True, False, True])
    return ranked.iloc[0]["method"]


def adheres(run_command, y_end, tol=0.5):
    return {1: y_end < -tol, 2: y_end > tol, 3: abs(y_end) <= tol}[run_command]


def _csi_pairs(df, max_d, clip):
    regen = df[df["commentary_mode"].eq("regen") & df["d_junction_m"].le(max_d)]
    keys = ["frame_id", "seed"] if "seed" in regen else ["frame_id"]
    true = regen[regen["run_command"].eq(regen["command"])][[*keys, "y_end"]]
    swap = regen[regen["oracle_sep_m"].gt(0)].copy()
    swap = swap.merge(true.rename(columns={"y_end": "y_true"}), on=keys, how="left", validate="many_to_one")
    swap["value"] = ((swap["y_end"] - swap["y_true"]).abs() / swap["oracle_sep_m"]).clip(0, clip)
    swap["pair"] = ["-".join(str(int(c)) for c in sorted((a, b)))
                    for a, b in zip(swap["command"], swap["run_command"])]
    return swap.dropna(subset=["value"])


def csi(df, *, max_d=15.0, clip=1.5):
    pairs = _csi_pairs(df, max_d, clip)
    return {"csi": float(pairs["value"].median()), "n": len(pairs),
            "by_pair": pairs.groupby("pair")["value"].median().to_dict()}


def csi_ci(df, n_resamples=10_000, confidence=0.95, seed=42, *, max_d=15.0, clip=1.5):
    """Resample whole frames so the two swaps on a frame stay paired."""
    if not 0 < confidence < 1 or n_resamples < 0:
        raise ValueError("confidence must be in (0, 1) and resamples must be nonnegative")
    pairs = _csi_pairs(df, max_d, clip)
    groups = [g.to_numpy() for _, g in pairs.groupby("frame_id")["value"]]
    n = len(groups)
    if not n or not n_resamples:
        return {"low": None, "high": None, "n_frames": n, "flagged": True}
    rng = np.random.default_rng(seed)
    values = np.full((n, max(map(len, groups))), np.nan)
    for i, group in enumerate(groups):
        values[i, :len(group)] = group
    samples = np.concatenate([
        np.nanmedian(values[rng.integers(n, size=(min(256, n_resamples - i), n))], axis=(1, 2))
        for i in range(0, n_resamples, 256)
    ])
    alpha = (1 - confidence) / 2
    lo, hi = np.quantile(samples, (alpha, 1 - alpha))
    return {"low": float(lo), "high": float(hi), "n_frames": n, "flagged": False}


def _adherence_rows(df):
    if "success" in df:
        return df
    regen = df[df["commentary_mode"].eq("regen")].dropna(subset=["y_end"]).copy()
    regen["success"] = [adheres(c, y) for c, y in zip(regen["run_command"], regen["y_end"])]
    return regen


def adherence_by_bin(df, bins):
    rows = _adherence_rows(df)
    rates = []
    for lo, hi in zip(bins, bins[1:]):
        sub = rows.loc[rows["d_junction_m"].ge(lo) & rows["d_junction_m"].lt(hi), "success"]
        rates.append({"bin": f"{lo:g}-{hi:g}", "bin_centre": (lo + hi) / 2,
                      "rate": float(sub.mean()), "n": len(sub)})
    return pd.DataFrame(rates)


def d50(rates):
    observed = rates.dropna(subset=["rate"]).sort_values("bin_centre")
    points = list(zip(observed["bin_centre"], observed["rate"]))
    for (x1, y1), (x2, y2) in zip(points, points[1:]):
        if y1 != y2 and min(y1, y2) <= 0.5 <= max(y1, y2):
            return float(x1 + (x2 - x1) * (0.5 - y1) / (y2 - y1))
    return None


def commitment_gap_by_speed(df, distance_bins=(0, 5, 10, 15, 20), speed_bins=(0, 5, 10, np.inf)):
    rows = _adherence_rows(df)
    results = []
    for index, (lo, hi) in enumerate(zip(speed_bins, speed_bins[1:])):
        low = rows["speed"].ge(lo) if index == 0 else rows["speed"].gt(lo)
        sub = rows[low & rows["speed"].le(hi)]
        if sub.empty:
            continue
        crossing = d50(adherence_by_bin(sub, distance_bins))
        feasible = float(sub["d_feas_m"].median())
        results.append({"speed_bin": f"{lo:g}-{hi:g}", "d50_m": crossing, "d_feas_median_m": feasible,
                        "gap_m": None if crossing is None else crossing - feasible, "n_attempts": len(sub)})
    return pd.DataFrame(results, columns=["speed_bin", "d50_m", "d_feas_median_m", "gap_m", "n_attempts"])
