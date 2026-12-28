"""Shared experiment logging, JSON result persistence, and final_comparison plots."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence
import numpy as np

from eval.scr_analysis import plot_scr_comparison, plot_scr_false_alarms

DEFAULT_LOG_COLUMNS: list[str] = [
    "run_name",
    "dataset",
    "split",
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
    "ap_dist3",
    "ap_iou01",
    "ap_nwd05",
    "params_m",
    "flops_g",
    "fps_t4",
    "bench_device",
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
    """Persist a model evaluation + FROC + SCR + benchmark summary dictionary as JSON."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, default=_json_default)
    return out


def build_log_row_from_result(
    result: Mapping[str, Any],
    benchmark_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Flatten a structured run result JSON into an experiment_log.csv row."""
    meta = result.get("meta", {})
    metrics = result.get("metrics", {})
    cd = metrics.get("center_distance", {})
    low_iou = metrics.get("low_iou", {})
    nwd = metrics.get("nwd", {})
    bench = dict(result.get("benchmark", {}))
    if benchmark_override:
        bench.update(benchmark_override)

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
        "split": str(result.get("split", "test")),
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
        "ap_dist3": _fmt(cd.get("AP"), 4),
        "ap_iou01": _fmt(low_iou.get("AP"), 4),
        "ap_nwd05": _fmt(nwd.get("AP"), 4),
        "params_m": _fmt(bench.get("params_m"), 4),
        "flops_g": _fmt(bench.get("flops_g"), 4),
        "fps_t4": _fmt(bench.get("fps"), 2),
        "bench_device": str(bench.get("device", "")),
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
    target_split = clean_row.get("split", "")

    updated = False
    for idx, old in enumerate(existing_rows):
        same_run = old.get("run_name", "") == target_run and target_run != ""
        same_ds = old.get("dataset", "") == target_ds
        same_split = old.get("split", "") == target_split
        if same_run and same_ds and same_split:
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


def _run_label(run: Mapping[str, Any]) -> str:
    name = str(run.get("run_name", "model"))
    ds = str(run.get("dataset", ""))
    sp = str(run.get("split", ""))
    suffix = f"{ds}:{sp}" if (ds and sp and sp != "test") else ds
    return f"{name} ({suffix})" if suffix and suffix.lower() not in name.lower() else name


def plot_froc_comparison(
    run_results: Sequence[Mapping[str, Any]],
    save_path: str | Path | None = None,
    title: str = "FROC Curve: Detection Probability (Pd) vs. False Alarms per Frame",
) -> Any:
    """Plot FROC curves (Pd % vs Fa/frame) across all models with FROC or threshold-sweep data."""
    import matplotlib.pyplot as plt

    curves: list[tuple[str, list[float], list[float]]] = []
    for run in run_results:
        pts = run.get("froc")
        if not pts and isinstance(run.get("threshold_sweep"), dict):
            pts = run["threshold_sweep"].get("sweep")
        if not pts:
            continue
        sorted_pts = sorted(pts, key=lambda r: (float(r["Fa_per_frame"]), float(r["Pd"])))
        fas = [float(p["Fa_per_frame"]) for p in sorted_pts]
        pds = [float(p["Pd"]) * 100.0 for p in sorted_pts]
        curves.append((_run_label(run), fas, pds))

    if not curves:
        return None

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    for label, fas, pds in curves:
        ax.plot(fas, pds, marker="o", markersize=4, linewidth=1.8, label=label)
    ax.set_xlabel("False Alarms per Frame (Fa/frame)")
    ax.set_ylabel("Probability of Detection Pd (%)")
    ax.set_title(title)
    ax.set_ylim(0.0, 105.0)
    ax.set_xlim(left=0.0)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(fontsize=8)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=200)
    return fig


def plot_pd_vs_fps(
    run_results: Sequence[Mapping[str, Any]],
    benchmark_overrides: Mapping[str, Mapping[str, Any]] | None = None,
    save_path: str | Path | None = None,
    title: str = "Detection Probability (Pd) vs. Inference Speed (FPS)",
) -> Any:
    """Plot Pd (%) against FPS for all models that include benchmark metrics."""
    import matplotlib.pyplot as plt

    points: list[tuple[str, float, float]] = []
    for res in run_results:
        rname = str(res.get("run_name", "model"))
        bench = dict(res.get("benchmark", {}))
        if benchmark_overrides and rname in benchmark_overrides:
            bench.update(benchmark_overrides[rname])
        fps = bench.get("fps")
        pd = res.get("metrics", {}).get("center_distance", {}).get("Pd")
        if fps is not None and pd is not None:
            points.append((_run_label(res), float(fps), float(pd) * 100.0))

    if not points:
        return None

    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    xs = [p[1] for p in points]
    ys = [p[2] for p in points]
    ax.scatter(xs, ys, s=75)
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


def plot_training_curves(
    checkpoints_dir: str | Path,
    save_path: str | Path | None = None,
    title: str = "Training Loss & Validation F1 Curves",
) -> Any:
    """Discover ``train_history.json`` files under ``checkpoints_dir`` and plot Loss / Val F1."""
    import matplotlib.pyplot as plt

    root = Path(checkpoints_dir)
    if not root.exists():
        return None

    histories: list[tuple[str, list[dict[str, Any]]]] = []
    for hist_path in sorted(root.rglob("train_history.json")):
        try:
            rows = json.loads(hist_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(rows, list) and rows:
            histories.append((hist_path.parent.name, rows))

    if not histories:
        return None

    fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for name, rows in histories:
        epochs = [int(r.get("epoch", i)) + 1 for i, r in enumerate(rows)]
        losses = [float(r["train_loss"]) for r in rows if "train_loss" in r]
        f1s = [float(r["val_f1"]) for r in rows if "val_f1" in r]
        if len(losses) == len(epochs):
            ax_loss.plot(epochs, losses, linewidth=1.6, label=name)
        if len(f1s) == len(epochs):
            ax_f1.plot(epochs, f1s, linewidth=1.6, label=name)

    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Train Loss")
    ax_loss.set_title("Training Loss")
    ax_loss.grid(True, linestyle="--", alpha=0.4)
    ax_loss.legend(fontsize=8)

    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("Validation F1")
    ax_f1.set_title("Validation F1")
    ax_f1.set_ylim(0.0, 1.05)
    ax_f1.grid(True, linestyle="--", alpha=0.4)
    ax_f1.legend(fontsize=8)

    fig.suptitle(title)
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
        "split",
        "threshold",
        "Pd",
        "Fa_per_frame",
        "center_dist_px",
        "low_iou_pd",
        "nwd_pd",
        "ap_dist3",
        "ap_iou01",
        "ap_nwd05",
        "params_m",
        "flops_g",
        "fps_t4",
        "bench_device",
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
    checkpoints_dir: str | Path | None = None,
    benchmark_json: str | Path | None = None,
) -> dict[str, Any]:
    """Aggregate per-run JSONs into final_comparison tables and plots without modifying raw JSONs."""
    runs = load_run_results(results_dir)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_csv = Path(csv_path) if csv_path is not None else out_dir / "experiment_log.csv"

    bench_overrides: dict[str, dict[str, Any]] = {}
    if benchmark_json is not None and Path(benchmark_json).is_file():
        b_data = json.loads(Path(benchmark_json).read_text(encoding="utf-8"))
        entries = b_data.get("models", b_data) if isinstance(b_data, dict) else b_data
        if isinstance(entries, dict):
            for k, v in entries.items():
                if isinstance(v, dict):
                    bench_overrides[str(k)] = v
        elif isinstance(entries, list):
            for item in entries:
                if isinstance(item, dict) and "run_name" in item:
                    bench_overrides[str(item["run_name"])] = item

    rows: list[dict[str, Any]] = []
    grouped_runs: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in runs:
        rname = str(run.get("run_name", ""))
        row = build_log_row_from_result(run, benchmark_override=bench_overrides.get(rname))
        upsert_experiment_log(log_csv, row)
        rows.append(row)
        g_key = (str(run.get("dataset", "default")), str(run.get("split", "test")))
        grouped_runs.setdefault(g_key, []).append(run)

    md_path = out_dir / "summary_table.md"
    md_path.write_text(format_markdown_summary(rows), encoding="utf-8")

    artifacts: dict[str, Any] = {
        "csv": log_csv.as_posix(),
        "markdown": md_path.as_posix(),
        "froc_plot": None,
        "scr_plot": None,
        "scr_false_alarms_plot": None,
        "pd_vs_fps_plot": None,
        "training_curves_plot": None,
        "per_group_plots": {},
    }

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def _slug(ds: str, sp: str) -> str:
        raw = f"{ds}_{sp}".lower()
        return "".join(ch if ch.isalnum() else "_" for ch in raw).strip("_")

    def _render_group(group_runs: list[dict[str, Any]], suffix: str, title_tag: str) -> dict[str, str | None]:
        out_map: dict[str, str | None] = {
            "froc_plot": None,
            "scr_plot": None,
            "scr_false_alarms_plot": None,
            "pd_vs_fps_plot": None,
        }
        scr_gt_map = {_run_label(r): r["scr_analysis"] for r in group_runs if r.get("scr_analysis")}
        scr_fp_map = {_run_label(r): r["scr_false_alarms"] for r in group_runs if r.get("scr_false_alarms")}

        froc_out = out_dir / f"froc_pd_vs_fa{suffix}.png"
        fig = plot_froc_comparison(
            group_runs,
            save_path=froc_out,
            title=f"FROC Curve ({title_tag}): Pd vs. Fa/frame" if title_tag else "FROC Curve: Detection Probability (Pd) vs. False Alarms per Frame",
        )
        if fig is not None:
            plt.close(fig)
            out_map["froc_plot"] = froc_out.as_posix()

        if scr_gt_map:
            scr_out = out_dir / f"scr_comparison{suffix}.png"
            fig = plot_scr_comparison(
                scr_gt_map,
                save_path=scr_out,
                title=f"Target Miss Rate across SCR Ranges ({title_tag})" if title_tag else "Target Miss Rate across SCR Ranges",
            )
            plt.close(fig)
            out_map["scr_plot"] = scr_out.as_posix()

        if scr_fp_map:
            fp_out = out_dir / f"scr_false_alarms{suffix}.png"
            fig = plot_scr_false_alarms(
                scr_fp_map,
                save_path=fp_out,
                title=f"False Alarms per Frame across SCR Ranges ({title_tag})" if title_tag else "False Alarms per Frame across SCR Ranges",
            )
            plt.close(fig)
            out_map["scr_false_alarms_plot"] = fp_out.as_posix()

        fps_out = out_dir / f"pd_vs_fps{suffix}.png"
        fig = plot_pd_vs_fps(
            group_runs,
            benchmark_overrides=bench_overrides,
            save_path=fps_out,
            title=f"Pd vs. FPS ({title_tag})" if title_tag else "Detection Probability (Pd) vs. Inference Speed (FPS)",
        )
        if fig is not None:
            plt.close(fig)
            out_map["pd_vs_fps_plot"] = fps_out.as_posix()

        return out_map

    if len(grouped_runs) == 1:
        (ds, sp), g_runs = next(iter(grouped_runs.items()))
        primary = _render_group(g_runs, suffix="", title_tag=f"{ds}:{sp}")
        artifacts.update(primary)
    elif len(grouped_runs) > 1:
        # Render clean unmixed plots per (dataset, split) and also export primary group without suffix
        primary_key = max(grouped_runs.keys(), key=lambda k: (k == ("MIST", "test"), len(grouped_runs[k])))
        for (ds, sp), g_runs in sorted(grouped_runs.items()):
            slug = _slug(ds, sp)
            g_art = _render_group(g_runs, suffix=f"_{slug}", title_tag=f"{ds}:{sp}")
            artifacts["per_group_plots"][f"{ds}:{sp}"] = g_art
        primary = _render_group(grouped_runs[primary_key], suffix="", title_tag=f"{primary_key[0]}:{primary_key[1]}")
        artifacts.update(primary)

    if checkpoints_dir is not None and Path(checkpoints_dir).exists():
        curves_out = out_dir / "training_curves.png"
        fig = plot_training_curves(checkpoints_dir, save_path=curves_out)
        if fig is not None:
            plt.close(fig)
            artifacts["training_curves_plot"] = curves_out.as_posix()

    return {"num_runs": len(runs), "groups": [f"{d}:{s}" for d, s in sorted(grouped_runs)], "artifacts": artifacts}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate model eval JSONs into final_comparison tables and plots.")
    parser.add_argument("--results-dir", type=Path, required=True, help="Directory with *_eval.json files.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory (e.g. final_comparison).")
    parser.add_argument("--csv", type=Path, default=None, help="Optional path to experiment_log.csv.")
    parser.add_argument("--checkpoints-dir", type=Path, default=None, help="Optional checkpoints dir for training_curves.png.")
    parser.add_argument("--benchmark-json", type=Path, default=None, help="Optional benchmark_summary.json from eval.benchmark_all.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary = generate_comparison_report(
        results_dir=args.results_dir,
        output_dir=args.output_dir,
        csv_path=args.csv,
        checkpoints_dir=args.checkpoints_dir,
        benchmark_json=args.benchmark_json,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
