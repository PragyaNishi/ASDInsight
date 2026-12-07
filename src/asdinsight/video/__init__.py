"""Video ingestion, metadata extraction, frame sampling, and quality assurance."""

from asdinsight.video.loader import VideoLoadOutcome, load_video
from asdinsight.video.metadata import (
    CorruptedVideoError,
    EmptyVideoError,
    FileSizeLimitError,
    UnsupportedExtensionError,
    VideoNotFoundError,
    VideoProcessingError,
    compute_sampling_plan,
    decode_fourcc,
    extract_video_metadata,
    validate_video_file,
)
from asdinsight.video.quality import (
    LandmarkCoverageStats,
    assess_frames_quality,
    assess_video_quality,
    compute_frame_blur,
    compute_frame_brightness,
)
from asdinsight.video.sampler import (
    SampledFrame,
    SamplingResult,
    resize_frame_preserve_aspect,
    sample_video_frames,
)

__all__ = [
    "CorruptedVideoError",
    "EmptyVideoError",
    "FileSizeLimitError",
    "LandmarkCoverageStats",
    "SampledFrame",
    "SamplingResult",
    "UnsupportedExtensionError",
    "VideoLoadOutcome",
    "VideoNotFoundError",
    "VideoProcessingError",
    "assess_frames_quality",
    "assess_video_quality",
    "compute_frame_blur",
    "compute_frame_brightness",
    "compute_sampling_plan",
    "decode_fourcc",
    "extract_video_metadata",
    "load_video",
    "resize_frame_preserve_aspect",
    "sample_video_frames",
    "validate_video_file",
]
