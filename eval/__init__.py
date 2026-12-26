"""Evaluation, NWD loss/similarity, SCR error analysis, and efficiency benchmarking."""

from eval.nwd import compute_iou_matrix_np, compute_nwd_matrix_np
from eval.metrics import (
    BoxDetectionEvaluator,
    DEFAULT_FROC_THRESHOLDS,
    DEFAULT_THRESHOLD_SWEEP,
    compute_box_ap,
    compute_froc_curve,
    evaluate_all_criteria,
    match_frame_boxes,
    sweep_score_thresholds,
)
from eval.reporting import (
    DEFAULT_LOG_COLUMNS,
    build_log_row_from_result,
    generate_comparison_report,
    save_run_result_json,
    upsert_experiment_log,
)
from eval.scr_analysis import (
    analyze_errors_by_scr,
    analyze_false_alarms_by_scr,
    compute_target_scr,
    plot_scr_comparison,
    plot_scr_false_alarms,
)

__all__ = [
    "BoxDetectionEvaluator",
    "DEFAULT_FROC_THRESHOLDS",
    "DEFAULT_LOG_COLUMNS",
    "DEFAULT_THRESHOLD_SWEEP",
    "analyze_errors_by_scr",
    "analyze_false_alarms_by_scr",
    "build_log_row_from_result",
    "compute_box_ap",
    "compute_froc_curve",
    "compute_iou_matrix_np",
    "compute_nwd_matrix_np",
    "compute_target_scr",
    "evaluate_all_criteria",
    "generate_comparison_report",
    "match_frame_boxes",
    "plot_scr_comparison",
    "plot_scr_false_alarms",
    "save_run_result_json",
    "sweep_score_thresholds",
    "upsert_experiment_log",
]

try:
    from eval.nwd import HybridNWDIoULoss, NWDLoss

    __all__.extend(["HybridNWDIoULoss", "NWDLoss"])
except ImportError:
    pass

try:
    from eval.benchmark import count_parameters, measure_flops, measure_fps

    __all__.extend(["count_parameters", "measure_flops", "measure_fps"])
except ImportError:
    pass
