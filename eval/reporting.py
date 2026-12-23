"""Shared experiment logging, JSON result persistence, and comparison plots."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence
import numpy as np

from eval.scr_analysis import plot_scr_comparison

DEFAULT_LOG_COLUMNS: list[str] = [
    "run_name",
    "dataset",
    "model_family",
    "source",
    "backbone",
    "loss",
    "nwd_c",
    "nwd_weight",
    "use_nwd_in_simota",
    "attention",
    "attention_locations",
    "threshold",
    "seed",
    "Pd",
    "Fa_per_frame",
    "Fa_pixel_rate",
    "center_dist_px",
    "low_iou_pd",
    "nwd_pd",
    "params_m",
    "flops_g",
    "fps_t4",
    "notes",
]


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, Path):
        return obj.as_posix()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def save_run_result_json(result: Mapping[str, Any], output_path: str | Path) -> Path:
    """Persist a model evaluation + SCR + benchmark summary dictionary as JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=_json_default)
    return out


def build_log_row_from_result(result: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten a structured run result JSON into an experiment_log.csv row."""
    meta = result.get("meta", {})
    metrics = result.get("metrics", {})
    cd = metrics.get("center_distance", {})
    low_iou = metrics.get("low_iou", {})
    nwd = metrics.get("nwd", {})
    bench = result.get("benchmark", {})

    def _fmt(val: Any, digits: int = 4) -> str:
        if val is None or val == "":
            return ""
        if isinstance(val, bool):
            return str(val).lower()
        if isinstance(val, (int, np.integer)):
            return str(int(val))
        if isinstance(val, (float, np.floating)):
            return f"{float(val):.{digits}f}"
        return str(val)

    locs = meta.get("attention_locations", "")
    if isinstance(locs, (list, tuple)):
        locs = ";".join(str(x) for x in locs)

    return {
        "run_name": str(result.get("run_name", meta.get("run_name", ""))),
        "dataset": str(result.get("dataset", meta.get("dataset", ""))),
        "model_family": str(meta.get("model_family", "")),
        "source": str(meta.get("source", "eval")),
        "backbone": str(meta.get("backbone", "")),
        "loss": str(meta.get("loss", "")),
        "nwd_c": _fmt(meta.get("nwd_c"), 2),
        "nwd_weight": _fmt(meta.get("nwd_weight"), 2),
        "use_nwd_in_simota": _fmt(meta.get("use_nwd_in_simota")),
        "attention": str(meta.get("attention", "")),
        "attention_locations": str(locs),
        "threshold": _fmt(result.get("threshold", meta.get("threshold")), 3),
        "seed": _fmt(meta.get("seed")),
        "Pd": _fmt(cd.get("Pd"), 4),
        "Fa_per_frame": _fmt(cd.get("Fa_per_frame"), 4),
        "Fa_pixel_rate": _fmt(cd.get("Fa_pixel_rate"), 6),
        "center_dist_px": _fmt(cd.get("mean_center_dist_px"), 3),
        "low_iou_pd": _fmt(low_iou.get("Pd"), 4),
        "nwd_pd": _fmt(nwd.get("Pd"), 4),
        "params_m": _fmt(bench.get("params_m"), 4),
        "flops_g": _fmt(bench.get("flops_g"), 4),
        "fps_t4": _fmt(bench.get("fps"), 2),
        "notes": str(meta.get("notes", "")),
    }


def upsert_experiment_log(csv_path: str | Path, row: Mapping[str, Any]) -> Path:
    """Insert or update a row in ``experiment_log.csv`` while preserving existing columns."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    existing_rows: list[dict[str, str]] = []
    fieldnames: list[str] = list(DEFAULT_LOG_COLUMNS)

    if path.exists() and path.stat().st_size > 0:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                fieldnames = list(reader.fieldnames)
                for col in DEFAULT_LOG_COLUMNS:
                    if col not in fieldnames:
                        fieldnames.append(col)
            for r in reader:
                existing_rows.append({k: (v if v is not None else "") for k, v in r.items()})

    for k in row.keys():
        if k not in fieldnames:
            fieldnames.append(k)

    clean_row = {col: str(row.get(col, "")) if row.get(col) is not None else "" for col in fieldnames}
    target_run = clean_row.get("run_name", "")
    target_ds = clean_row.get("dataset", "")

    updated = False
    for idx, old in enumerate(existing_rows):
        same_run = old.get("run_name", "") == target_run and target_run != ""
        same_ds = (old.get("dataset", "") == target_ds) or (old.get("dataset", "") == "")
        if same_run and same_ds:
            merged = {col: (clean_row[col] if clean_row[col] != "" else old.get(col, "")) for col in fieldnames}
            existing_rows[idx] = merged
            updated = True
            break

    if not updated:
        existing_rows.append(clean_row)

    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in existing_rows:
            writer.writerow({col: r.get(col, "") for col in fieldnames})
    return path


def load_run_results(results_dir: str | Path) -> list[dict[str, Any]]:
    """Load all evaluation JSON files from ``results_dir``."""
    root = Path(results_dir)
    if not root.exists():
        raise FileNotFoundError(f"Results directory does not exist: {root}")
    results: list[dict[str, Any]] = []
    for path in sorted(root.rglob("*.json")):
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "metrics" in data:
            if "run_name" not in data:
                data["run_name"] = path.stem
            results.append(data)
    return results


def plot_pd_vs_fps(
    run_results: Sequence[Mapping[str, Any]],
    save_path: str | Path | None = None,
    title: str = "Detection Probability (Pd) vs. Inference Speed (FPS)",
) -> Any:
    """Plot Pd (%) against FPS for all models that include benchmark metrics."""
    import matplotlib.pyplot as plt

    points: list[tuple[str, float, float]] = []
    for res in run_results:
        fps = res.get("benchmark", {}).get("fps")
        pd = res.get("metrics", {}).get("center_distance", {}).get("Pd")
        if fps is not None and pd is not None:
            points.append((str(res.get("run_name", "model")), float(fps), float(pd) * 100.0))

    if not points:
        return None

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    xs = [p[1] for p in points]
    ys = [p[2] for p in points]
    ax.scatter(xs, ys, s=70)
    for name, x, y in points:
        ax.annotate(name, (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax.set_xlabel("Inference Speed (FPS)")
    ax.set_ylabel("Probability of Detection Pd (%)")
    ax.set_title(title)
    ax.set_ylim(0.0, 105.0)
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200)
    return fig


def format_markdown_summary(rows: Sequence[Mapping[str, Any]]) -> str:
    """Render a compact Markdown comparison table from log rows."""
    cols = [
        "run_name",
        "dataset",
        "threshold",
        "Pd",
        "Fa_per_frame",
        "center_dist_px",
        "low_iou_pd",
        "nwd_pd",
        "params_m",
        "flops_g",
        "fps_t4",
    ]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def generate_comparison_report(
    results_dir: str | Path,
    output_dir: str | Path,
    csv_path: str | Path | None = None,
) -> dict[str, Any]:
    """Aggregate per-run JSONs into CSV log, Markdown table, SCR plot, and Pd-vs-FPS plot."""
    runs = load_run_results(results_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_csv = Path(csv_path) if csv_path is not None else out_dir / "experiment_log.csv"

    rows: list[dict[str, Any]] = []
    scr_map: dict[str, Sequence[Mapping[str, Any]]] = {}
    for run in runs:
        row = build_log_row_from_result(run)
        upsert_experiment_log(log_csv, row)
        rows.append(row)
        if run.get("scr_analysis"):
            label = f"{run['run_name']} ({run.get('dataset', '')})".strip(" ()")
            scr_map[label] = run["scr_analysis"]

    md_path = out_dir / "summary_table.md"
    md_path.write_text(format_markdown_summary(rows), encoding="utf-8")

    artifacts: dict[str, str | None] = {
        "csv": log_csv.as_posix(),
        "markdown": md_path.as_posix(),
        "scr_plot": None,
        "pd_vs_fps_plot": None,
    }

    if scr_map:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        scr_out = out_dir / "scr_comparison.png"
        fig = plot_scr_comparison(scr_map, save_path=scr_out)
        plt.close(fig)
        artifacts["scr_plot"] = scr_out.as_posix()

    if any(r.get("benchmark", {}).get("fps") is not None for r in runs):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fps_out = out_dir / "pd_vs_fps.png"
        fig = plot_pd_vs_fps(runs, save_path=fps_out)
        if fig is not None:
            plt.close(fig)
            artifacts["pd_vs_fps_plot"] = fps_out.as_posix()

    return {"num_runs": len(runs), "artifacts": artifacts}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate model eval JSONs into tables and plots.")
    parser.add_argument("--results-dir", type=Path, required=True, help="Directory with *_eval.json files.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for tables and plots.")
    parser.add_argument("--csv", type=Path, default=None, help="Optional path to experiment_log.csv.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = generate_comparison_report(args.results_dir, args.output_dir, csv_path=args.csv)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
