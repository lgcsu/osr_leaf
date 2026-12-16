#!/usr/bin/env python3
"""Collect the Pi benchmark results into tables and a trade-off plot for the report. Run on the laptop.

Reads   results/pi/<device>/sessions.csv, the logs and stats it names, and each run's summary.json
        (fetched by scripts/fetch_pi.sh).
Writes  results/pi/collected/runs.csv          one row per run, everything measured
        results/pi/collected/models.csv        one row per device, model and thread count (accuracy from the
                                               full run; timing = median over that setting's runs)
        results/pi/collected/comparison.csv    scoring rule x photos per identification, from the full runs
        docs/tex/generated/pi_models.tex        table rows for the report
        docs/tex/generated/pi_threads.tex
        docs/tex/generated/pi_shots.tex
        docs/tex/plots/pi_pareto.tex            pgfplots picture: Rank-5 against latency, Pareto front marked

Standard library only. Nothing is estimated: a value that was not measured stays empty.

    util/pi_collect.py                 every device folder in results/pi/
    util/pi_collect.py --session main  which session the model table and the plot use (default main)
"""
import argparse
import csv
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "pi"
COLLECTED = RESULTS / "collected"
GENERATED = ROOT / "docs" / "tex" / "generated"
PLOTS = ROOT / "docs" / "tex" / "plots"
TARGET_MS = 500         # the latency target, drawn in the plot


def number(text):
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def median(values):
    values = [v for v in values if v is not None]
    return statistics.median(values) if values else None


def summary_dir(device_dir, log_file):
    # The run's own folder: named in the log line "[4/4] wrote <folder>/predictions.csv ..."
    if not log_file.exists():
        return None
    found = re.findall(r"\[4/4\] wrote (\S+)/predictions\.csv", log_file.read_text(errors="replace"))
    return device_dir / Path(found[-1]).name if found else None


def stats_between(stats_file, start, end):
    # Samples taken while the photos were processed -> their means and peaks. Times compare as text.
    out = {"samples": 0, "chip_w": None, "temp_max_c": None, "rss_max_mb": None, "throttled": ""}
    if not (stats_file.exists() and start and end):
        return out
    with open(stats_file, newline="") as f:
        rows = [row for row in csv.DictReader(f) if start[:19] <= row["time"] <= end[:19]]
    watts = [number(row["pmic_w"]) for row in rows if number(row["pmic_w"]) is not None]
    temps = [number(row["cpu_temp_c"]) for row in rows if number(row["cpu_temp_c"]) is not None]
    rss = [number(row["python_rss_mb"]) for row in rows if number(row["python_rss_mb"]) is not None]
    out.update(samples=len(rows), chip_w=statistics.mean(watts) if watts else None,
               temp_max_c=max(temps) if temps else None, rss_max_mb=max(rss) if rss else None,
               throttled=" ".join(sorted({row["throttled"] for row in rows if row["throttled"]})))
    return out


def read_runs(device_dir):
    # -> (rows for runs.csv, comparison rows), from one device's sessions.csv
    sessions = device_dir / "sessions.csv"
    runs, comparisons, skipped = [], [], 0
    with open(sessions, newline="") as f:
        for row in csv.DictReader(f):
            folder = summary_dir(device_dir, device_dir / "logs" / Path(row["log"]).name)
            if row["exit"] != "0" or folder is None or not (folder / "summary.json").exists():
                print(f"    skipped: {row['session']} {row['bundle']} t{row['threads']} r{row['repeat']} "
                      f"(exit {row['exit']}, {'no summary found' if folder is None else folder.name})")
                skipped += 1
                continue
            s = json.loads((folder / "summary.json").read_text())
            sampled = stats_between(device_dir / "logs" / Path(row["stats"]).name, s.get("photos_started"), s.get("photos_finished"))
            total, model = s["latency_ms"]["total"], s["latency_ms"]["model"]
            idle_w, run_w = number(row["idle_w"]), number(row["run_w"])
            accuracy = s.get("accuracy") or {}
            reference = s.get("reference") or {}
            runs.append({
                "device": s["device"], "host": device_dir.name, "session": row["session"], "bundle": row["bundle"],
                "threads": int(row["threads"]), "repeat": int(row["repeat"]), "limit": row["limit"],
                "photos": s["photos"], "scoring": s["scoring"],
                "rank5": accuracy.get("rank5"), "rank1": accuracy.get("rank1"), "mrr": accuracy.get("mrr"),
                "reference_rank5": reference.get("rank5"), "reference_rank1": reference.get("rank1"),
                "model_mb": s["model_mb"],
                "total_ms_mean": total["mean"], "total_ms_p50": total["p50"], "total_ms_p95": total["p95"],
                "model_ms_mean": model["mean"], "model_ms_p50": model["p50"], "model_ms_p95": model["p95"],
                "photos_per_second": s["photos_per_second"], "model_load_ms": s["model_load_ms"],
                "peak_memory_mb": s["peak_memory_mb"],
                "idle_w": idle_w, "run_w": run_w,
                # energy per identification = power during the run x mean time per photo (J = W x s)
                "joules_per_photo": run_w * total["mean"] / 1000 if run_w is not None else None,
                "joules_per_photo_above_idle": (run_w - idle_w) * total["mean"] / 1000 if run_w is not None and idle_w is not None else None,
                "chip_w_mean": sampled["chip_w"], "stats_samples": sampled["samples"],
                "temp_max_c": sampled["temp_max_c"], "throttled": sampled["throttled"],
                "xnnpack_refused": (s.get("conditions") or {}).get("xnnpack_refused"),
                "start": row["start"], "end": row["end"], "seconds": row["seconds"], "note": row["note"],
                "folder": folder.name,
            })
            if row["limit"] == "all":
                for c in s.get("comparison") or []:
                    comparisons.append({"device": s["device"], "host": device_dir.name, "session": row["session"],
                                        "bundle": row["bundle"], "threads": int(row["threads"]), **c})
    print(f"    {sessions.relative_to(ROOT)}: {len(runs)} runs read, {skipped} skipped")
    return runs, comparisons


def by_model(runs, session):
    # One row per (host, bundle, threads): accuracy from the run over all photos, timing = median over the runs
    groups = {}
    for run in runs:
        if run["session"] == session:
            groups.setdefault((run["host"], run["bundle"], run["threads"]), []).append(run)
    rows = []
    for (host, bundle, threads), group in sorted(groups.items()):
        full = [run for run in group if run["limit"] == "all"] or group
        best = max(full, key=lambda run: run["photos"])
        row = {"device": best["device"], "host": host, "bundle": bundle, "threads": threads, "runs": len(group),
               "accuracy_photos": best["photos"], "rank5": best["rank5"], "rank1": best["rank1"],
               "reference_rank5": best["reference_rank5"], "model_mb": best["model_mb"],
               "xnnpack_refused": best["xnnpack_refused"]}
        for key in ("total_ms_mean", "total_ms_p50", "total_ms_p95", "model_ms_mean", "model_ms_p95", "photos_per_second",
                    "peak_memory_mb", "run_w", "idle_w", "joules_per_photo", "joules_per_photo_above_idle", "chip_w_mean", "temp_max_c"):
            row[key] = median([run[key] for run in group])
        row["total_ms_mean_min"] = min(run["total_ms_mean"] for run in group)
        row["total_ms_mean_max"] = max(run["total_ms_mean"] for run in group)
        rows.append(row)
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"    wrote {path.relative_to(ROOT)} ({len(rows)} rows)")


def fmt(value, digits=1, blank="--"):
    return blank if value is None else f"{value:.{digits}f}"


def tex_name(text):
    return str(text).replace("_", r"\_")


def write_tex(path, lines, what):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("% made by util/pi_collect.py: do not edit, run it again\n" + "\n".join(lines) + "\n")
    print(f"    wrote {path.relative_to(ROOT)} ({what})")


def pareto_front(points):
    # points: (latency, rank5, ...). Kept: no other point is both faster and at least as accurate.
    front, best = [], -1.0
    for point in sorted(points, key=lambda p: (p[0], -p[1])):
        if point[1] > best:
            front.append(point)
            best = point[1]
    return front


def family(bundle):
    # "efficientnet_b0-chan25ft" -> "efficientnet_b0": the extractor a variant was made from
    return bundle.split("-")[0]


def plot_picks(rows):
    # {bundle: [roles]}: per extractor, the best Rank-5 (ties: Rank-1, then lower W) and the most Rank-5 per watt
    picks = {}
    for name in sorted({family(row["bundle"]) for row in rows}):
        group = [row for row in rows if family(row["bundle"]) == name]
        best = max(group, key=lambda row: (row["rank5"], row["rank1"] or 0, -(row["run_w"] or 0)))
        picks.setdefault(best["bundle"], []).append("accuracy")
        metered = [row for row in group if row["run_w"]]
        if metered:
            lean = max(metered, key=lambda row: row["rank5"] / row["run_w"])
            picks.setdefault(lean["bundle"], []).append("efficiency")
        else:
            print(f"      {name}: no meter reading, so no efficiency pick")
    return picks


SHORT = {"bioclip": "BioCLIP", "plantnet_vits": "Pl@ntNet", "efficientnet_b0": "EffNet-B0", "mobilenet_v3_small": "MobNetV3-S"}
BOARDS = {"lucia": "Compute Module 5", "nellie": "Raspberry Pi 5"}


def short_name(bundle):
    # "bioclip-drop4ft-dyn" -> "BioCLIP $-$4 blk dyn.": short enough to sit next to a mark
    words = [SHORT.get(family(bundle), tex_name(family(bundle)))]
    for part in bundle.split("-")[1:]:
        drop, chan = re.match(r"drop(\d+)", part), re.match(r"chan(\d+)", part)
        words.append(f"$-${drop.group(1)} blk" if drop else rf"$-${chan.group(1)}\% ch." if chan else
                     {"dyn": "dyn.", "minimal": "minimal"}.get(part, tex_name(part)))
    return " ".join(words) if len(words) > 1 else words[0] + " f32"


def pareto_pictures(shown, shot_rows):
    # One picture per device, side by side, same axes: per extractor its most accurate and its most efficient variant,
    # one photo (proto + nn), plus the 3-photo point of each. Full-gallery (+crops) runs are a different test: left out.
    boards = []
    for host in sorted({row["host"] for row in shown}):
        rows = [row for row in shown if row["host"] == host and row["rank5"] is not None and "+" not in row["bundle"]]
        left_out = sum(row["host"] == host and "+" in row["bundle"] for row in shown)
        picks = plot_picks(rows)
        picked = [row for row in rows if row["bundle"] in picks]
        print(f"    {host}: {len(picked)} of {len(rows)} models plotted" + (f" ({left_out} full-gallery rows left out)" if left_out else ""))
        for row in picked:
            per_watt = f"{row['rank5'] / row['run_w']:.3f} Rank-5 per W" if row["run_w"] else "no W"
            print(f"      {row['bundle']:28s} {' + '.join(picks[row['bundle']]):22s} Rank-5 {row['rank5']:.3f}, {fmt(row['run_w'], 2)} W, {per_watt}")
        three = []
        for row in picked:      # the runs of a model share their Rank-5; latency: the median run
            runs = [c for c in shot_rows if c["host"] == host and c["bundle"] == row["bundle"] and c["scoring"] == "proto+nn"
                    and int(c["shots"]) == 3 and c["rank5"] is not None]
            if runs:
                three.append((median([c["latency_ms_mean"] for c in runs]), runs[0]["rank5"], row["bundle"]))
        front = pareto_front([(row["total_ms_mean"], row["rank5"], row["bundle"], 1) for row in picked] + [(x, y, name, 3) for x, y, name in three])
        print("      on the Pareto front: " + ", ".join(f"{p[2]}{' (3 photos)' if p[3] == 3 else ''}" for p in front))
        boards.append((host, len(rows), picks, picked, three, front))

    # the same axes on every picture, so the boards can be compared by eye
    heights = [row["rank5"] for _, _, _, picked, three, _ in boards for row in picked] + [p[1] for b in boards for p in b[4]]
    times = [row["total_ms_mean"] for _, _, _, picked, _, _ in boards for row in picked] + [p[0] for b in boards for p in b[4]]
    limits = f"xmin={min(times) * 0.8:.0f}, xmax={max(max(times), TARGET_MS) * 1.25:.0f}, ymin={min(heights) - 0.012:.3f}, ymax={max(heights) + 0.008:.3f}"
    coordinates = lambda points: " ".join(f"({p[0]:.1f},{p[1]:.3f})" for p in points)      # noqa: E731
    pictures = []
    for number, (host, n_rows, picks, picked, three, front) in enumerate(boards):
        first = number == 0     # the legend is collected from the first picture and drawn once, under both
        marks = {role: [(row["total_ms_mean"], row["rank5"]) for row in picked if role in picks[row["bundle"]]] for role in ("accuracy", "efficiency")}
        lines = [r"\begin{tikzpicture}", r"\begin{semilogxaxis}[width=0.98\columnwidth, height=0.72\columnwidth, " + limits + ",",
                 rf"    title={{{BOARDS.get(host, tex_name(host))}}}, title style={{font=\small}}, xlabel={{latency per identification, ms (mean, end to end)}}, ylabel={{Rank-5}},",
                 r"    grid=both, tick label style={font=\footnotesize}, label style={font=\small}, yticklabel style={/pgf/number format/.cd, fixed, precision=2},"
                 + (r" legend to name=paretolegend, legend columns=2, legend cell align=left, legend style={font=\footnotesize, /tikz/every even column/.append style={column sep=6pt}}]" if first else "]")]
        for row in picked:      # an arrow from each one-photo mark to the same variant with 3 photos
            for x, y, name in three:
                if name == row["bundle"]:
                    lines.append(rf"\draw[gray, thin, ->, shorten >=2.5pt, shorten <=2.5pt] (axis cs:{row['total_ms_mean']:.1f},{row['rank5']:.3f}) -- (axis cs:{x:.1f},{y:.3f});")
        for style, points, entry in ((r"only marks, mark=square*, mark size=3pt, green!55!black", marks["efficiency"], "most Rank-5 per W"),
                                     (r"only marks, mark=*, mark size=1.8pt, blue", marks["accuracy"], "best Rank-5"),
                                     (r"only marks, mark=triangle*, mark size=2.4pt, red", three, "that variant with 3 photos (gray arrow from its 1-photo mark)"),
                                     (r"black, thick, no marks", front, "Pareto front")):
            lines.append(rf"\addplot[{style}] coordinates {{{coordinates(points)}}};")
            if first:
                lines.append(rf"\addlegendentry{{{entry}}}")
        lines.append(rf"\draw[dashed, gray] (axis cs:{TARGET_MS},\pgfkeysvalueof{{/pgfplots/ymin}}) -- (axis cs:{TARGET_MS},\pgfkeysvalueof{{/pgfplots/ymax}});")
        for row in picked:      # accuracy-only picks are labeled above their mark, the rest below, so neighbors do not collide
            anchor = "south west" if picks[row["bundle"]] == ["accuracy"] else "north west"
            lines.append(rf"\node[font=\scriptsize, anchor={anchor}, inner sep=2pt] at (axis cs:{row['total_ms_mean']:.1f},{row['rank5']:.3f}) {{{short_name(row['bundle'])}}};")
        lines += [r"\end{semilogxaxis}", r"\end{tikzpicture}%",
                  f"% {host}: {len(picked)} of {n_rows} models (per extractor: best Rank-5, most Rank-5 per W), {len(three)} with a 3-photo point, {len(front)} on the front"]
        pictures += lines + ([r"\hfill"] if number < len(boards) - 1 else [])
    return pictures + ["", r"\ref{paretolegend}"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--session", default="main", help="session behind the model table and the plot (default main)")
    parser.add_argument("--threads", type=int, default=4, help="thread count for the model table and the plot (default 4)")
    args = parser.parse_args()

    devices = sorted(path.parent for path in RESULTS.glob("*/sessions.csv"))
    print(f"[1/4] {len(devices)} device folders with a sessions.csv in {RESULTS.relative_to(ROOT)}/: {[d.name for d in devices]}")
    if not devices:
        raise SystemExit("nothing to collect: run scripts/fetch_pi.sh first")

    print("[2/4] reading runs")
    runs, comparisons = [], []
    for device_dir in devices:
        device_runs, device_comparisons = read_runs(device_dir)
        runs += device_runs
        comparisons += device_comparisons
    if not runs:
        raise SystemExit("no finished run found")

    print("[3/4] tables")
    write_csv(COLLECTED / "runs.csv", runs)
    models = by_model(runs, args.session)
    write_csv(COLLECTED / "models.csv", models)
    thread_rows = by_model(runs, "threads")
    if thread_rows:
        write_csv(COLLECTED / "threads.csv", thread_rows)
    if comparisons:
        write_csv(COLLECTED / "comparison.csv", comparisons)

    print("[4/4] report pieces")
    shown = [row for row in models if row["threads"] == args.threads]
    write_tex(GENERATED / "pi_models.tex", [
        f"{tex_name(row['host'])} & {tex_name(row['bundle'])} & {fmt(row['rank5'], 3)} / {fmt(row['rank1'], 3)} & {fmt(row['model_mb'])} & "
        f"{fmt(row['total_ms_mean'])} & {fmt(row['total_ms_p95'])} & {fmt(row['model_ms_mean'])} & {fmt(row['photos_per_second'], 2)} & "
        f"{fmt(row['peak_memory_mb'], 0)} & {fmt(row['run_w'], 2)} & {fmt(row['joules_per_photo'], 2)} \\\\ \\hline"
        for row in shown], f"{len(shown)} rows: device, model, Rank-5 / Rank-1, MB, total mean ms, total p95 ms, model mean ms, photos/s, peak MB, W, J per photo")
    write_tex(GENERATED / "pi_threads.tex", [
        f"{tex_name(row['host'])} & {tex_name(row['bundle'])} & {row['threads']} & {fmt(row['total_ms_mean'])} & {fmt(row['total_ms_p95'])} & "
        f"{fmt(row['model_ms_mean'])} & {fmt(row['run_w'], 2)} & {fmt(row['joules_per_photo'], 2)} \\\\ \\hline"
        for row in thread_rows], f"{len(thread_rows)} rows: device, model, threads, total mean ms, p95 ms, model mean ms, W, J per photo")
    shot_rows = [c for c in comparisons if c["session"] == args.session and c["threads"] == args.threads]
    write_tex(GENERATED / "pi_shots.tex", [
        f"{tex_name(c['host'])} & {tex_name(c['bundle'])} & {tex_name(c['scoring'])} & {c['shots']} & {fmt(c['rank5'], 3)} / {fmt(c['rank1'], 3)} & "
        f"{fmt(c['latency_ms_mean'])} & {fmt(c['latency_ms_p95'])} \\\\ \\hline"
        for c in shot_rows], f"{len(shot_rows)} rows: device, model, rule, photos, Rank-5 / Rank-1, mean ms, p95 ms")

    pictures = pareto_pictures(shown, shot_rows)
    write_tex(PLOTS / "pi_pareto.tex", pictures, "pgfplots, one picture per device: side by side (use inside figure*), per extractor its best Rank-5 and its most Rank-5 per W; dashed line = the 500 ms target")

    measured_w = sum(row["run_w"] is not None for row in shown)
    print(f"\nSummary: {len(runs)} runs from {len(devices)} devices; model table: {len(shown)} rows (session {args.session}, {args.threads} threads)")
    print(f"  meter readings present for {measured_w} of {len(shown)} rows (J per photo is empty without one)")
    print(f"  thread sweep rows: {len(thread_rows)}; rule x photos rows: {len(shot_rows)}")
    refused = [row["bundle"] for row in shown if row["xnnpack_refused"]]
    if refused:
        print(f"  ran without XNNPACK (time not comparable with the others): {refused}")
    print(f"  the report reads docs/tex/generated/pi_*.tex and docs/tex/plots/pi_pareto.tex when they exist")


if __name__ == "__main__":
    main()
