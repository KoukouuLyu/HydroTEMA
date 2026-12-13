"""Verify the study's reported summaries offline with the Python standard library."""
from __future__ import annotations

import argparse
import csv
import difflib
import io
import json
import math
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from statistics import median, quantiles

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
METHODS = ("HydroTEMA", "BOHB", "Random search", "Fixed GR4J–LSTM",
           "Regional δHBV", "dPL–XAJ", "Tuned LSTM", "HBV")
METRICS = ("NSE", "KGE", "NNSE", "RMSE_mm_day", "MAE_mm_day", "logNSE")


def read(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(encoding="utf-8", newline="") as src:
        return list(csv.DictReader(src))


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def index(rows, *keys):
    out = {}
    for row in rows:
        key = tuple(row[field] for field in keys)
        check(key not in out, f"Duplicate {keys} record for {key}")
        out[key] = row
    return out


def summary() -> str:
    stream = io.StringIO()

    def emit(*values, sep=" "):
        print(*values, sep=sep, file=stream)

    targets = read("target_basins.csv")
    basins = {r["basin"] for r in targets}
    fixed = {r["basin"] for r in targets if r["fixed_20"] == "True"}
    sources = read("source_basins.csv")
    donors = {r["basin"] for r in sources}
    check(len(targets) == len(basins) == len(donors) == len(sources) == 100,
          "Expected 100 distinct sources and 100 distinct targets")
    check(not donors & basins and len(fixed) == 20, "Invalid panel overlap or subset size")
    check(sorted(Counter(r["stratum"] for r in targets).values()) == [25]*4, "Climate groups")
    jobs = json.loads((ROOT / "configs/jobs.json").read_text(encoding="utf-8"))["jobs"]
    actual = {(r["source_count"], r["basin"].removeprefix("camels_")) for r in jobs}
    expected = {(n,b) for n in range(0,101,20) for b in (basins if n==100 else fixed)}
    check(all(r["budget_seconds"] == 7200 and r["seed"] == 91611 for r in jobs),
          "Unexpected search budget or seed")
    check(actual == expected and len(jobs) == 200, "Task manifest and panels disagree")
    scores = index(read("benchmark_scores.csv"), "basin", "method")
    check(set(scores) == {(b,m) for b in basins for m in METHODS}, "Incomplete score matrix")

    def values(method, key, group=basins):
        vals = [float(scores[b,method][key]) for b in group]
        check(all(math.isfinite(x) for x in vals), f"Nonfinite {method} {key}")
        return vals

    emit("Tables 3 and 4. Test medians and number of basins at NSE >= 0.50")
    emit("Method", *METRICS, "n", sep="\t")
    for method in METHODS:
        emit(method, *(f"{median(values(method,k)):.4f}" for k in METRICS),
             sum(v >= .5 for v in values(method,"NSE")), sep="\t")
    emit("Table 5. Median test NSE by climate group in the method order above")
    for group in sorted({r["stratum"] for r in targets}, reverse=True):
        members = [r["basin"] for r in targets if r["stratum"] == group]
        emit(group, *(f"{median(values(m,'NSE',members)):.4f}" for m in METHODS))

    floods = index(read("flood_reductions.csv"), "basin", "method")
    check(set(floods) == {(b,m) for b in basins for m in METHODS[1:]}, "Incomplete flood data")
    counts = {b:int(floods[b,METHODS[1]]["events"]) for b in basins}
    check(all(counts[b] == int(r["events"]) for (b,m),r in floods.items()),"Event counts")
    check(sum(counts.values()) == 2837 and sum(counts[b] for b in fixed) == 570, "Event panels")
    windows = index(read("flood_windows.csv"), "basin", "peak_date")
    check(Counter(b for b, _ in windows) == counts, "Flood windows and counts disagree")
    for (_, day), row in windows.items():
        peak = date.fromisoformat(day)
        start, end = peak - timedelta(days=3), peak + timedelta(days=3)
        check(start.isoformat() == row["window_start"] and end.isoformat() == row["window_end"]
              and date(1999, 10, 1) <= start <= end <= date(2009, 9, 30), "Invalid event window")
    emit("Table S8. Median reductions in peak and volume APE (percentage points),",
         sum(counts.values()), "events")
    for method in METHODS[1:]:
        emit(method, *(f"{median(float(floods[b,method][k]) for b in basins):.2f}"
                       for k in ("peak_pp","volume_pp")))

    trials = index(read("experience_search_records.csv"), "source_count","seconds","basin")
    subset = index(read("subset_test.csv"), "setting","basin")
    emit("Tables S9–S11. Sources, median 15-min validation NSE, median test NSE, test Q25, test coverage")
    early = {}
    for n in range(0,101,20):
        check(sum(int(r["first_pool_size"])<=n for r in sources)==n, "Source pool size")
        early[n] = {b:float(trials[str(n),"900",b]["best_validation_NSE"]) for b in fixed}
        name = "HydroTEMA" if n == 100 else f"{n} sources"
        test = [float(subset[name,b]["NSE"]) for b in fixed]
        q25 = quantiles(test,n=4,method="inclusive")[0]
        emit(n, *(f"{v:.4f}" for v in (median(early[n].values()),median(test),q25)),
             sum(v >= .5 for v in test))
    check(all(abs(float(subset["HydroTEMA",b]["NSE"])-float(scores[b,"HydroTEMA"]["NSE"]))<1e-7
              for b in fixed), "The 100-source and main results differ")
    emit("15-minute validation gains > 0.001 over zero sources:",
         sum(early[100][b]-early[0][b]>.001 for b in fixed), "of 20")
    tasks = index(read("search_task_records.csv"), "setting","basin")
    tokens = []
    for name in ("HydroTEMA","Single agent"):
        structures = median(float(tasks[name,b]["structures"]) for b in fixed)
        tokens.append(median(float(tasks[name,b]["tokens"]) for b in fixed))
        emit("Table S13.",name,"median structures",structures,"median tokens",tokens[-1])
    emit(f"Median token reduction: {100*(1-tokens[0]/tokens[1]):.1f}%")
    return stream.getvalue()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare every line with the paper snapshot.")
    args = parser.parse_args()
    result = summary()
    print(result, end="")
    if args.check:
        reference = (RESULTS / "expected_output.txt").read_text(encoding="utf-8")
        if result != reference:
            sys.stderr.writelines(difflib.unified_diff(reference.splitlines(True),
                result.splitlines(True), fromfile="expected", tofile="computed"))
            return 1
        print("All saved summaries matched.",file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
