"""Check the score and flood tables against a separately supplied daily archive."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from reproduce import METHODS, METRICS, check, index, read


def nse(obs: np.ndarray, sim: np.ndarray) -> np.ndarray:
    return 1 - np.mean((obs - sim)**2, axis=-1) / obs.var(axis=-1)


def metrics(obs: np.ndarray, sim: np.ndarray, epsilon: np.ndarray) -> np.ndarray:
    """Last axis is daily time. The observation series broadcasts across methods."""
    diff = sim - obs
    score = nse(obs, sim)
    cov = ((obs - obs.mean(-1, keepdims=True)) * (sim - sim.mean(-1, keepdims=True))).mean(-1)
    corr = cov / (obs.std(-1) * sim.std(-1))
    alpha = sim.std(-1) / obs.std(-1)
    beta = sim.mean(-1) / obs.mean(-1)
    kge = 1 - np.sqrt((corr - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)
    return np.stack([
        score, kge, 1 / (2 - score), np.sqrt(np.mean(diff**2, axis=-1)),
        np.mean(np.abs(diff), axis=-1), nse(np.log(obs + epsilon), np.log(sim + epsilon)),
    ], axis=-1)


def verify(filename: Path) -> None:
    with np.load(filename, allow_pickle=False) as data:
        q, ids, labels, dates = (data[k] for k in ("runoff", "basin", "series", "date"))
    check(q.shape == (100, 9, 3653) and np.isfinite(q).all(), "Invalid daily runoff matrix")
    check(list(labels) == ["observed", *METHODS], "Unexpected series order")
    check(np.array_equal(dates, np.arange("1999-10-01", "2009-10-01", dtype="datetime64[D]").astype(str)),
          "Unexpected dates or gaps")
    targets = read("target_basins.csv")
    check(list(ids) == [r["basin"] for r in targets], "Use target_basins.csv order")
    check(np.all(q[:,0] >= 0), "Negative observed runoff")
    q = np.maximum(q, 0)
    epsilon = np.array([float(r["epsilon_mm_day"]) for r in targets])[:,None,None]
    calculated = metrics(q[:,:1], q[:,1:], epsilon)
    table = index(read("benchmark_scores.csv"), "basin", "method")
    expected = np.array([[[float(table[b,m][key]) for key in METRICS] for m in METHODS] for b in ids])
    np.testing.assert_allclose(calculated, expected, rtol=1e-5, atol=2e-5)

    events = read("flood_windows.csv")
    lookup = {day:i for i,day in enumerate(dates)}
    reductions = index(read("flood_reductions.csv"), "basin", "method")
    for b, series in zip(ids, q):
        days = np.array([lookup[r["peak_date"]] for r in events if r["basin"] == b])
        check(days.min() >= 3 and days.max() + 3 < len(dates), "Window outside test period")
        windows = series[:, days[:,None] + np.arange(-3,4)]
        for key, values in (("peak_pp", windows.max(-1)), ("volume_pp", windows.sum(-1))):
            ape = 100 * np.abs(values[1:] / values[:1] - 1)
            delta = np.median(ape[1:] - ape[:1], axis=1)
            np.testing.assert_allclose(delta, [float(reductions[b,m][key]) for m in METHODS[1:]],
                                       rtol=1e-5, atol=2e-5)
    print(f"Verified {calculated.size} basin metrics and paired reductions for {len(events)} events.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    verify(parser.parse_args().archive)
