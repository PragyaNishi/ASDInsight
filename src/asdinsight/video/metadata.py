"""Video metadata extraction, validation, and sampling plan calculation."""

from __future__ import annotations

import math
from pathlib import Path

from asdinsight.config import VideoConfig
from asdinsight.schemas import VideoMetadata


class VideoProcessingError(Exception):
    """Base exception for recoverable video ingestion errors."""

    error_code: str = "video_processing_error"


class VideoNotFoundError(VideoProcessingError):
    """Raised when the specified video file does not exist or is not a file."""

    error_code = "video_not_found"


class UnsupportedExtensionError(VideoProcessingError):
    """Raised when the video file extension is outside allowed formats."""

    error_code = "unsupported_extension"


class FileSizeLimitError(VideoProcessingError):
    """Raised when the video file is empty (0 bytes) or exceeds max allowed size."""

    error_code = "invalid_file_size"


class EmptyVideoError(VideoProcessingError):
    """Raised when a video container has zero readable frames."""

    error_code = "empty_video"


class CorruptedVideoError(VideoProcessingError):
    """Raised when OpenCV cannot open or decode frames from the video."""

    error_code = "corrupted_video"


class InvalidContainerSignatureError(CorruptedVideoError):
    """Raised when a file's binary container signature does not match its declared video extension."""

    error_code = "corrupted_video"


def validate_container_signature(path: Path, extension: str) -> None:
    """Validate binary container magic bytes against declared extension before invoking OpenCV."""
    try:
        with path.open("rb") as handle:
            header = handle.read(16)
    except OSError as exc:
        raise CorruptedVideoError(f"Unable to read video header: {path.name}") from exc

    ext = extension.strip().lower()
    if ext in (".mp4", ".mov"):
        # ISO BMFF containers (MP4/MOV) carry a 4-byte box size followed by box type at bytes 4..8.
        valid_boxes = {b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot", b"uuid"}
        if len(header) < 8 or header[4:8] not in valid_boxes:
            raise InvalidContainerSignatureError(
                f"Invalid or mismatched container signature for '{ext}' file: {path.name}"
            )
    elif ext == ".avi":
        if len(header) < 12 or header[0:4] != b"RIFF" or header[8:12] != b"AVI ":
            raise InvalidContainerSignatureError(
                f"Invalid or mismatched container signature for '.avi' file: {path.name}"
            )
    elif ext == ".webm":
        # WebM/Matroska uses the EBML magic header 0x1A 0x45 0xDF 0xA3.
        if len(header) < 4 or header[0:4] != b"\x1a\x45\xdf\xa3":
            raise InvalidContainerSignatureError(
                f"Invalid or mismatched container signature for '.webm' file: {path.name}"
            )


def sanitize_filename(filename: str | None, *, fallback: str = "upload.mp4") -> str:
    """Strip directory components and control/null characters from an uploaded filename."""
    cleaned = (filename or fallback).replace("\x00", "").replace("\\", "/")
    base = Path(cleaned).name.strip()
    return base or fallback


def decode_fourcc(fourcc_value: float | int) -> str | None:
    """Convert an OpenCV integer FOURCC property into a clean 4-char codec string."""
    try:
        code = int(fourcc_value)
    except (TypeError, ValueError):
        return None
    if code <= 0:
        return None
    chars = [chr((code >> (8 * idx)) & 0xFF) for idx in range(4)]
    codec = "".join(ch for ch in chars if ch.isprintable() and ch != "\x00").strip()
    return codec or None


def validate_video_file(path: Path | str, video_config: VideoConfig) -> tuple[Path, str, int]:
    """Validate file existence, extension, and byte-size constraints before decoding."""
    video_path = Path(path)
    if not video_path.exists() or not video_path.is_file():
        raise VideoNotFoundError(f"Video file not found: {video_path}")

    extension = video_path.suffix.strip().lower()
    if extension not in video_config.allowed_extensions:
        allowed = ", ".join(video_config.allowed_extensions)
        raise UnsupportedExtensionError(
            f"Unsupported video extension '{extension or '<none>'}'. Allowed: {allowed}"
        )

    file_size_bytes = video_path.stat().st_size
    if file_size_bytes <= 0:
        raise EmptyVideoError(f"Video file is empty (0 bytes): {video_path.name}")

    max_bytes = video_config.max_file_size_mb * 1024 * 1024
    if file_size_bytes > max_bytes:
        raise FileSizeLimitError(
            f"Video size ({file_size_bytes / (1024 * 1024):.2f} MB) exceeds limit "
            f"of {video_config.max_file_size_mb} MB."
        )

    validate_container_signature(video_path, extension)
    return video_path, extension, file_size_bytes


def compute_sampling_plan(
    frame_count: int,
    source_fps: float,
    video_config: VideoConfig,
) -> tuple[float, int]:
    """Calculate effective sample FPS and expected sampled frame count."""
    if frame_count <= 0 or source_fps <= 0.0:
        return min(video_config.target_sample_fps, max(source_fps, 1.0)), 0

    effective_sample_fps = min(source_fps, video_config.target_sample_fps)
    step = source_fps / effective_sample_fps
    sampled_count = 0
    next_target = 0.0
    for frame_idx in range(frame_count):
        if frame_idx + 1e-9 >= next_target:
            sampled_count += 1
            if sampled_count >= video_config.max_sampled_frames:
                break
            next_target += step
    return effective_sample_fps, sampled_count


def extract_video_metadata(
    path: Path | str,
    video_id: str,
    video_config: VideoConfig,
) -> VideoMetadata:
    """Safely inspect video container headers and verify at least one readable frame."""
    video_path, extension, file_size_bytes = validate_video_file(path, video_config)

    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise CorruptedVideoError(f"Unable to open video container: {video_path.name}")

    try:
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        raw_frame_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        codec = decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))

        ok, first_frame = cap.read()
        if not ok or first_frame is None or first_frame.size == 0:
            raise CorruptedVideoError(
                f"Video container opened but no readable frames could be decoded: {video_path.name}"
            )

        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]

        if not math.isfinite(raw_fps) or raw_fps <= 0.0:
            raise CorruptedVideoError(
                f"Video reported invalid FPS ({raw_fps}): {video_path.name}"
            )

        frame_count = raw_frame_count
        if frame_count <= 0:
            # Some containers (e.g., WebM/streamed clips) omit frame count headers.
            counted = 1
            while cap.grab():
                counted += 1
            frame_count = counted

        duration_sec = frame_count / raw_fps
        if not math.isfinite(duration_sec) or duration_sec <= 0.0:
            raise EmptyVideoError(f"Video duration is zero or invalid: {video_path.name}")

        sample_fps, sampled_frame_count = compute_sampling_plan(
            frame_count=frame_count,
            source_fps=raw_fps,
            video_config=video_config,
        )

        return VideoMetadata(
            video_id=video_id,
            filename=video_path.name,
            file_size_bytes=file_size_bytes,
            extension=extension,
            width=width,
            height=height,
            fps=raw_fps,
            frame_count=frame_count,
            duration_sec=duration_sec,
            sampled_frame_count=sampled_frame_count,
            sample_fps=sample_fps,
            codec=codec,
        )
    finally:
        cap.release()
