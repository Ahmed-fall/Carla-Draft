"""Paired comparisons with the resampling unit chosen explicitly."""
import numpy as np
import pandas as pd


def paired_bootstrap(baseline, candidate, metric, *, keys, cluster=None, statistic="mean",
                     direction="lower", seed=42, resamples=10_000):
    if not keys or (cluster is not None and cluster not in keys):
        raise ValueError("Cluster must be included in stable pairing keys")
    if statistic not in {"mean", "median"} or direction not in {"lower", "higher"} or resamples < 1:
        raise ValueError("Invalid bootstrap configuration")
    left = baseline[[*keys, metric]].dropna(subset=keys)
    right = candidate[[*keys, metric]].dropna(subset=keys)
    paired = left.merge(right, on=keys, how="inner", suffixes=("_base", "_candidate"), validate="one_to_one")
    values = paired[[metric + "_base", metric + "_candidate"]].apply(pd.to_numeric, errors="coerce")
    finite = np.isfinite(values.to_numpy()).all(axis=1)
    paired = paired.loc[finite].reset_index(drop=True)
    values = values.loc[finite].to_numpy(dtype=float)
    groups = (list(paired.groupby(cluster, sort=False).indices.values()) if cluster else
              [np.array([i]) for i in range(len(paired))])
    if len(groups) < 2:
        raise ValueError("At least two paired resampling units are required")
    rng = np.random.default_rng(seed)
    aggregate = np.mean if statistic == "mean" else np.median

    def effect(sample):
        base, new = aggregate(sample, axis=0)
        difference = new - base
        relative = (100 * (difference if direction == "higher" else -difference) / abs(base)
                    if base != 0 else np.nan)
        return np.array([base, new, difference, relative])

    point = effect(values)
    simulations = np.empty((resamples, 4))
    if statistic == "mean":
        sums = np.stack([values[group].sum(axis=0) for group in groups])
        sizes = np.asarray([len(group) for group in groups])
        for start in range(0, resamples, 100):
            sampled = rng.integers(0, len(groups), size=(min(100, resamples - start), len(groups)))
            average = sums[sampled].sum(axis=1) / sizes[sampled].sum(axis=1)[:, None]
            difference = average[:, 1] - average[:, 0]
            relative = np.divide(100 * (difference if direction == "higher" else -difference),
                                 np.abs(average[:, 0]), out=np.full(len(sampled), np.nan), where=average[:, 0] != 0)
            simulations[start:start + len(sampled)] = np.column_stack((average, difference, relative))
    else:
        for replicate in range(resamples):
            sampled = rng.integers(0, len(groups), size=len(groups))
            indices = np.concatenate([groups[index] for index in sampled])
            simulations[replicate] = effect(values[indices])
    result = dict(metric=metric, pairs=len(values), clusters=len(groups), cluster=cluster, seed=seed,
                  resamples=resamples, statistic=statistic, direction=direction,
                  baseline_sd=float(np.std(values[:, 0], ddof=1)),
                  candidate_sd=float(np.std(values[:, 1], ddof=1)))
    for index, name in enumerate(("baseline", "candidate", "absolute_difference", "relative_improvement_pct")):
        draws = simulations[:, index]
        eligible = draws[np.isfinite(draws)]
        result[name] = float(point[index]) if np.isfinite(point[index]) else None
        result[name + "_ci95"] = np.percentile(eligible, [2.5, 97.5]).tolist() if len(eligible) else None
    return result
