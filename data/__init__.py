"""Dataset split utilities and mask-to-bounding-box conversion helpers."""

from data.splits import (
    build_two_frame_pairs,
    create_mist_split,
    create_sequence_split,
    discover_sequences,
    load_split_manifest,
    save_split_manifest,
)

__all__ = [
    "build_two_frame_pairs",
    "create_mist_split",
    "create_sequence_split",
    "discover_sequences",
    "load_split_manifest",
    "save_split_manifest",
]

try:
    from data.mask_to_bbox import (
        cxcywh_to_xyxy,
        gray_to_3ch,
        mask_to_boxes,
        xyxy_to_cxcywh,
    )

    __all__.extend([
        "cxcywh_to_xyxy",
        "gray_to_3ch",
        "mask_to_boxes",
        "xyxy_to_cxcywh",
    ])
except ImportError:
    # Allow pure-stdlib split utilities to run in minimal environments without numpy.
    pass
