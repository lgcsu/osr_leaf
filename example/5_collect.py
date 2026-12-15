#!/usr/bin/env python3
"""Step 5: collect the benchmark runs into tables and a trade-off plot. Run on the desktop.

Reads   every sessions.csv under out/results/ (out/results/sessions.csv for runs made here,
        out/results/<host>/sessions.csv for runs fetched from a device) and each run's summary.json and stats.csv
Writes  out/collected/runs.csv      one row per run
        out/collected/models.csv    one row per device, model and thread count: accuracy, median timing over the runs
        out/collected/shots.csv     rule x photos per identification
        out/collected/models.md     the model table, readable
        out/collected/pareto.png    Rank-5 against latency, Pareto front marked (needs matplotlib)

Nothing is estimated: a value that was not measured stays empty.

    python 5_collect.py                    session main, 4 threads
    python 5_collect.py --session smoke
"""
import argparse
import csv
import json
import statistics
from pathlib import Path

import leaf

COLLECTED = leaf.OUT / "collected"
TARGET_MS, TARGET_W, TARGET_MB = 500, 5, 100


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def during_photos(stats_file, start, end):
    # Sampler rows taken while the photos were processed -> mean chip W, peak temperature, throttle flags seen
    if not stats_file.exists():
        return {"chip_w": None, "temp_max_c": None, "throttled": ""}
    with open(stats_file, newline="") as f:
        rows = [row for row in csv.DictReader(f) if start[:19] <= row["time"] <= end[:19]]     # times compare as text
    watts = [number(row["chip_w"]) for row in rows if number(row["chip_w"]) is not None]
    temps = [number(row["cpu_temp_c"]) for row in rows if number(row["cpu_temp_c"]) is not None]
    return {"chip_w": statistics.mean(watts) if watts else None, "temp_max_c": max(temps) if temps else None,
            "throttled": " ".join(sorted({row["throttled"] for row in rows if row["throttled"]}))}


def read_runs(sessions):
    # -> (one row per finished run, rule x photos rows from each setting's first full run)
    host = sessions.parent.name if sessions.parent != leaf.RESULTS else "here"
    runs, shots, skipped = [], [], 0
    with open(sessions, newline="") as f:
        for row in csv.DictReader(f):
            folder = sessions.parent / row["folder"]
            if row["exit"] != "0" or not (folder / "summary.json").exists():
                print(f"    skipped: {row['session']} {row['bundle']} t{row['threads']} r{row['repeat']} (exit {row['exit']})")
                skipped += 1
                continue
            s = json.loads((folder / "summary.json").read_text())
            total, model = s["latency_ms"]["total"], s["latency_ms"]["model"]
            idle_w, run_w = number(row["idle_w"]), number(row["run_w"])
            setting = {"host": host, "device": row["device"], "session": row["session"], "bundle": row["bundle"], "threads": int(row["threads"])}
            runs.append({
                **setting, "repeat": int(row["repeat"]), "photos": s["photos"],
                "rank5": s["accuracy"]["rank5"], "rank1": s["accuracy"]["rank1"],
                "reference_rank5": (s.get("reference") or {}).get("rank5") if row["photos"] == "all" else None, "model_mb": s["model_mb"],
                "total_ms_mean": total["mean"], "total_ms_p95": total["p95"], "model_ms_mean": model["mean"],
                "photos_per_second": s["photos_per_second"], "peak_memory_mb": s["peak_memory_mb"],
                "idle_w": idle_w, "run_w": run_w,
                # energy per photo = power during the run x mean seconds per photo
                "joules_per_photo": run_w * total["mean"] / 1000 if run_w is not None else None,
                **during_photos(folder / "stats.csv", s["photos_started"], s["photos_finished"]),
                "xnnpack": s["conditions"]["xnnpack"], "start": row["start"], "folder": row["folder"],
            })
            if row["photos"] == "all" and row["repeat"] == "1":
                shots += [{**setting, **c} for c in s["comparison"]]
    print(f"    {sessions}: {len(runs)} runs read, {skipped} skipped")
    return runs, shots


def by_model(runs):
    # One row per (host, bundle, threads): accuracy from the run with the most photos, timing = median over the runs
    groups = {}
    for run in runs:
        groups.setdefault((run["host"], run["bundle"], run["threads"]), []).append(run)
    rows = []
    for (host, bundle, threads), group in sorted(groups.items()):
        full = max(group, key=lambda run: run["photos"])
        row = {"host": host, "device": full["device"], "bundle": bundle, "threads": threads, "runs": len(group),
               "photos": full["photos"], "rank5": full["rank5"], "rank1": full["rank1"],
               "reference_rank5": full["reference_rank5"], "model_mb": full["model_mb"], "xnnpack": full["xnnpack"]}
        for key in ("total_ms_mean", "total_ms_p95", "model_ms_mean", "photos_per_second", "peak_memory_mb",
                    "idle_w", "run_w", "joules_per_photo", "chip_w", "temp_max_c"):
            row[key] = median([run[key] for run in group])
        row["throttled"] = " ".join(sorted({flag for run in group for flag in run["throttled"].split()}))
        rows.append(row)
    return rows


def pareto_front(points):
    # points: (latency, rank5, ...). Kept: no other point is both faster and at least as accurate.
    front, best = [], -1.0
    for point in sorted(points, key=lambda p: (p[0], -p[1])):
        if point[1] > best:
            front.append(point)
            best = point[1]
    return front


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(key for row in rows for key in row)))
        writer.writeheader()
        writer.writerows(rows)
    print(f"    wrote {path} ({len(rows)} rows)")


def fmt(value, digits=1):
    return "" if value is None else f"{value:.{digits}f}"


def write_markdown(path, models):
    lines = ["| device | model | Rank-5 / Rank-1 | MB | ms mean | ms p95 | model ms | peak MB | W | J / photo | targets missed |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        missed = [name for name, value, limit in (("500 ms", m["total_ms_p95"], TARGET_MS), ("5 W", m["run_w"], TARGET_W),
                                                   ("100 MB", m["model_mb"], TARGET_MB)) if value is not None and value > limit]
        lines.append(f"| {m['host']} | {m['bundle']} | {fmt(m['rank5'], 3)} / {fmt(m['rank1'], 3)} | {fmt(m['model_mb'])} | "
                     f"{fmt(m['total_ms_mean'])} | {fmt(m['total_ms_p95'])} | {fmt(m['model_ms_mean'])} | {fmt(m['peak_memory_mb'], 0)} | "
                     f"{fmt(m['run_w'], 2)} | {fmt(m['joules_per_photo'], 2)} | {', '.join(missed)} |")
    path.write_text("\n".join(lines) + "\n")
    print(f"    wrote {path} ({len(models)} rows)")


def plot(path, models, shots):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("    no matplotlib here: pareto.png skipped (pip install matplotlib)")
        return
    hosts = sorted({m["host"] for m in models})
    figure, axes = plt.subplots(1, len(hosts), figsize=(6.5 * len(hosts), 4.5), squeeze=False)
    for axis, host in zip(axes[0], hosts):
        one = [(m["total_ms_mean"], m["rank5"], m["bundle"]) for m in models if m["host"] == host and m["rank5"] is not None]
        three = [(c["latency_ms_mean"], c["rank5"], c["bundle"] + " x3") for c in shots
                 if c["host"] == host and c["rule"] == "proto+nn" and int(c["shots"]) == 3 and c["rank5"] is not None]
        front = pareto_front(one + three)
        axis.scatter([p[0] for p in one], [p[1] for p in one], color="#2F5D3A", label="1 photo", zorder=3)
        axis.scatter([p[0] for p in three], [p[1] for p in three], color="#E9C46A", marker="^", label="3 photos", zorder=3)
        axis.plot([p[0] for p in front], [p[1] for p in front], color="#5B4636", linewidth=1.5, label="Pareto front", zorder=2)
        for x, y, name in front:
            axis.annotate(name, (x, y), fontsize=7, xytext=(4, 4), textcoords="offset points")
        axis.axvline(TARGET_MS, color="gray", linestyle="--", linewidth=1)
        axis.set(xscale="log", xlabel="latency per identification, ms (mean, end to end)", ylabel="Rank-5", title=host)
        axis.grid(True, which="both", alpha=0.3)
        axis.legend(loc="lower right", fontsize=8)
        print(f"    {host}: {len(one)} models, {len(three)} three-photo points; on the front: {', '.join(p[2] for p in front)}")
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    print(f"    wrote {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--session", default="main", help="session behind the tables and the plot (default main)")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    found = sorted(leaf.RESULTS.glob("sessions.csv")) + sorted(leaf.RESULTS.glob("*/sessions.csv"))
    print(f"[1/3] {len(found)} sessions.csv under {leaf.RESULTS}")
    if not found:
        raise SystemExit("nothing to collect: run 4_bench.sh first")

    print("[2/3] reading runs")
    runs, shots = [], []
    for sessions in found:
        device_runs, device_shots = read_runs(sessions)
        runs += device_runs
        shots += device_shots
    wanted = lambda row: row["session"] == args.session and row["threads"] == args.threads
    models = by_model([run for run in runs if wanted(run)])
    shots = [row for row in shots if wanted(row)]
    if not models:
        raise SystemExit(f"no finished run in session {args.session!r} with {args.threads} threads; sessions seen: {sorted({r['session'] for r in runs})}")

    print("[3/3] tables and plot")
    write_csv(COLLECTED / "runs.csv", runs)
    write_csv(COLLECTED / "models.csv", models)
    if shots:
        write_csv(COLLECTED / "shots.csv", shots)
    write_markdown(COLLECTED / "models.md", models)
    plot(COLLECTED / "pareto.png", models, shots)

    print(f"\nSummary: {len(runs)} runs; session {args.session}, {args.threads} threads: {len(models)} model rows, {len(shots)} rule x photos rows")
    print(f"  USB meter readings for {sum(m['run_w'] is not None for m in models)} of {len(models)} rows (W and J stay empty without one)")
    refused = [m["bundle"] for m in models if not m["xnnpack"]]
    if refused:
        print(f"  ran without XNNPACK (time not comparable): {refused}")
    off = [m["bundle"] for m in models if m["reference_rank5"] is not None and abs(m["rank5"] - m["reference_rank5"]) > 1e-9]
    print(f"  Rank-5 differs from the packing machine for: {off or 'none'}")


if __name__ == "__main__":
    main()
