"""Evaluation, NWD loss/similarity, SCR error analysis, and efficiency benchmarking."""

from eval.nwd import compute_iou_matrix_np, compute_nwd_matrix_np
from eval.metrics import BoxDetectionEvaluator, evaluate_all_criteria, match_frame_boxes
from eval.scr_analysis import analyze_errors_by_scr, compute_target_scr, plot_scr_comparison

__all__ = [
    "BoxDetectionEvaluator",
    "analyze_errors_by_scr",
    "compute_iou_matrix_np",
    "compute_nwd_matrix_np",
    "compute_target_scr",
    "evaluate_all_criteria",
    "match_frame_boxes",
    "plot_scr_comparison",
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
