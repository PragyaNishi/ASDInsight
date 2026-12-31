"""Comprehensive synthetic unit tests for the isolated pose_activity_v2.0.0 pipeline."""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from scipy.signal import sosfiltfilt

from asdinsight.features.pose_activity_v2 import (
    POSE_ACTIVITY_V2_FEATURE_NAMES,
    POSE_ACTIVITY_V2_SCHEMA_VERSION,
    EventThresholdsV2,
    PreprocessingSpecV2,
    build_antialias_sos,
    compute_sos_padlen,
    extract_pose_activity_v2_features,
    run_elevated_wrist_hold_step,
)
from asdinsight.landmarks.skeleton import build_upper_body_skeleton
from asdinsight.schemas import FrameLandmarks, LandmarkPoint


def _pt(x: float, y: float, vis: float = 0.95) -> LandmarkPoint:
    return LandmarkPoint(x=x, y=y, z=0.0, visibility=vis)


def _make_frame(
    idx: int,
    fps: float,
    *,
    lw: tuple[float, float] | None = (0.6, 0.2),
    rw: tuple[float, float] | None = (-0.6, 0.2),
    le: tuple[float, float] | None = (0.55, 0.1),
    re: tuple[float, float] | None = (-0.55, 0.1),
    head: tuple[float, float] | None = (0.0, -0.4),
    ls: tuple[float, float] | None = (0.5, 0.0),
    rs: tuple[float, float] | None = (-0.5, 0.0),
    lh: tuple[float, float] | None = (0.35, 1.0),
    rh: tuple[float, float] | None = (-0.35, 1.0),
    hand_points: bool = False,
) -> FrameLandmarks:
    joints = {
        "head": _pt(*head) if head else None,
        "left_shoulder": _pt(*ls) if ls else None,
        "right_shoulder": _pt(*rs) if rs else None,
        "left_elbow": _pt(*le) if le else None,
        "right_elbow": _pt(*re) if re else None,
        "left_wrist": _pt(*lw) if lw else None,
        "right_wrist": _pt(*rw) if rw else None,
        "left_hip": _pt(*lh) if lh else None,
        "right_hip": _pt(*rh) if rh else None,
    }
    ub = build_upper_body_skeleton(joints, source_format="canonical")
    hands = [_pt(0.0, 0.0) for _ in range(21)] if hand_points else []
    return FrameLandmarks(
        frame_index=idx,
        timestamp_sec=idx / fps,
        subject_detected=True,
        pose_detected=True,
        left_hand_detected=hand_points,
        right_hand_detected=hand_points,
        left_hand_landmarks=hands,
        right_hand_landmarks=hands,
        upper_body=ub,
    )


def _make_static_clip(duration_sec: float = 6.0, fps: float = 30.0, **kwargs) -> list[FrameLandmarks]:
    n = int(round(duration_sec * fps))
    return [_make_frame(i, fps, **kwargs) for i in range(n)]


def test_explicit_source_fps_required_and_schema_exact() -> None:
    with pytest.raises(ValidationError):
        PreprocessingSpecV2()  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        PreprocessingSpecV2(source_fps_hz=0.0)

    spec = PreprocessingSpecV2(source_fps_hz=30.0)
    assert len(POSE_ACTIVITY_V2_FEATURE_NAMES) == 19
    assert spec.use_hand_landmarks is False
    assert spec.scale_mode == "clip_torso_p75"
    assert POSE_ACTIVITY_V2_SCHEMA_VERSION == "2.0.0"


def test_static_signal_returns_genuine_zeros_not_none() -> None:
    frames = _make_static_clip(duration_sec=6.0, fps=30.0)
    res = extract_pose_activity_v2_features(frames, PreprocessingSpecV2(source_fps_hz=30.0))
    assert res.success is True and res.status == "ok"
    feat_dict = res.features.to_ordered_dict()
    assert list(feat_dict.keys()) == list(POSE_ACTIVITY_V2_FEATURE_NAMES)
    non_zero = {k: v for k, v in feat_dict.items() if v != 0.0}
    assert not non_zero, f"Expected exact 0.0 for all static features, got: {non_zero!r}"


def test_static_signal_platform_independent_and_preserves_small_motion() -> None:
    from asdinsight.features.pose_activity_v2 import _split_and_resample_joint

    # 1. Constant coordinates that trigger non-zero DC ripple inside raw sosfiltfilt (e.g. 0.35, 0.70)
    #    must stay bitwise exact across filtering, resampling, and EMA at multiple FPS values.
    for fps in (15.0, 25.0, 30.0, 60.0):
        spec = PreprocessingSpecV2(source_fps_hz=fps)
        sos, padlen = build_antialias_sos(spec) if fps > spec.target_fs_hz else (None, None)
        n = int(round(6.0 * fps))
        ts = [i / fps for i in range(n)]
        for cx, cy in ((0.35, -0.35), (0.70, 0.55), (-0.60, 0.20)):
            segs, dropped, _ = _split_and_resample_joint(ts, [(cx, cy)] * n, spec, sos, padlen)
            assert dropped == 0 and len(segs) == 1
            assert np.all(segs[0].values[:, 0] == cx)
            assert np.all(segs[0].values[:, 1] == cy)

        # Full pipeline deterministic exact zeros across non-zero coordinates and FPS values
        # (bent arm geometry below arm-extension threshold so FSM counts are genuinely 0)
        frames = _make_static_clip(
            duration_sec=6.0, fps=fps, lw=(0.65, 0.35), rw=(-0.65, 0.35), le=(0.70, 0.10), re=(-0.70, 0.10)
        )
        r1 = extract_pose_activity_v2_features(frames, spec).features.to_ordered_dict()
        r2 = extract_pose_activity_v2_features(frames, spec).features.to_ordered_dict()
        assert r1 == r2
        non_zero = {k: v for k, v in r1.items() if v != 0.0}
        assert not non_zero, f"fps={fps} expected exact 0.0 for static clip, got: {non_zero!r}"

    # 2. Static clip with a short omitted-frame gap exercises non-uniform regridding cleanly
    spec30 = PreprocessingSpecV2(source_fps_hz=30.0)
    gap_frames = _make_static_clip(duration_sec=6.0, fps=30.0, lw=(0.65, 0.35), rw=(-0.65, 0.35), le=(0.70, 0.10), re=(-0.70, 0.10))
    gap_frames.pop(60)
    gap_res = extract_pose_activity_v2_features(gap_frames, spec30)
    assert gap_res.status == "ok"
    gap_non_zero = {k: v for k, v in gap_res.features.to_ordered_dict().items() if v != 0.0}
    assert not gap_non_zero, f"Static clip with dropped frame returned non-zero: {gap_non_zero!r}"

    # 3. Missing joint observations remain None (distinct from genuine stillness 0.0)
    no_head = _make_static_clip(duration_sec=6.0, fps=30.0, head=None)
    nh_dict = extract_pose_activity_v2_features(no_head, spec30).features.to_ordered_dict()
    assert nh_dict["head_movement_energy"] is None
    assert nh_dict["head_sway_rms"] is None
    assert nh_dict["wrist_movement_energy"] == 0.0

    # 4. Small real motion is NOT zeroed out by constant-channel handling
    moving = []
    for i in range(180):
        t = i / 30.0
        y = 0.2 + 1e-3 * math.sin(2.0 * math.pi * 1.5 * t)
        moving.append(_make_frame(i, 30.0, lw=(0.6, y), rw=(-0.6, 0.2)))
    mv_dict = extract_pose_activity_v2_features(moving, spec30).features.to_ordered_dict()
    assert mv_dict["wrist_movement_energy"] is not None and mv_dict["wrist_movement_energy"] > 0.0
    assert math.isfinite(mv_dict["wrist_movement_energy"])
    assert all(v is None or math.isfinite(v) for v in mv_dict.values())


def test_periodic_signal_detects_frequency_and_period_and_matches_30_vs_15hz() -> None:
    def _build(fps: float) -> list[FrameLandmarks]:
        n = int(round(6.0 * fps))
        out = []
        for i in range(n):
            t = i / fps
            y = 0.2 + 0.25 * math.sin(2.0 * math.pi * 2.0 * t)
            x_h = 0.08 * math.sin(2.0 * math.pi * 1.0 * t)
            out.append(_make_frame(i, fps, lw=(0.6, y), rw=(-0.6, y), head=(x_h, -0.4)))
        return out

    r30 = extract_pose_activity_v2_features(_build(30.0), PreprocessingSpecV2(source_fps_hz=30.0))
    r15 = extract_pose_activity_v2_features(_build(15.0), PreprocessingSpecV2(source_fps_hz=15.0))
    assert r30.status == "ok" and r15.status == "ok"
    f30, f15 = r30.features, r15.features
    assert f30.wrist_is_periodic == 1.0
    assert f30.head_is_periodic == 1.0
    assert f30.wrist_dominant_freq_hz is not None and abs(f30.wrist_dominant_freq_hz - 2.0) < 0.15
    assert f30.wrist_autocorr_period_sec is not None and abs(f30.wrist_autocorr_period_sec - 0.5) < 0.08
    assert f30.head_autocorr_period_sec is not None and abs(f30.head_autocorr_period_sec - 1.0) < 0.10
    assert f30.bilateral_wrist_speed_corr is not None and f30.bilateral_wrist_speed_corr > 0.99
    # Energy parity across 30 Hz (anti-aliased + resampled) vs 15 Hz
    assert f30.wrist_movement_energy is not None and f15.wrist_movement_energy is not None
    assert abs(f30.wrist_movement_energy - f15.wrist_movement_energy) / f15.wrist_movement_energy < 0.08


def test_antialias_filter_attenuates_high_frequencies_and_dynamic_padlen() -> None:
    spec30 = PreprocessingSpecV2(source_fps_hz=30.0)
    sos30, pad30 = build_antialias_sos(spec30)
    assert pad30 == 21
    assert pad30 == compute_sos_padlen(sos30)

    # Dynamic padlen reacts to filter order & source FPS (never hardcoded to 30 Hz order-6)
    spec_ord4 = PreprocessingSpecV2(source_fps_hz=30.0, antialias_order=4)
    sos_ord4, pad_ord4 = build_antialias_sos(spec_ord4)
    assert pad_ord4 == compute_sos_padlen(sos_ord4) == 15

    # Different source FPS values (25 Hz and 60 Hz) build their own SOS filters and resample cleanly
    spec25 = PreprocessingSpecV2(source_fps_hz=25.0)
    sos25, pad25 = build_antialias_sos(spec25)
    assert pad25 == compute_sos_padlen(sos25) == 21
    spec60 = PreprocessingSpecV2(source_fps_hz=60.0)
    sos60, pad60 = build_antialias_sos(spec60)
    assert pad60 == compute_sos_padlen(sos60) == 21 and sos30.shape[0] == 3
    assert not np.allclose(sos25, sos30)
    assert not np.allclose(sos60, sos30)

    r25 = extract_pose_activity_v2_features(_make_static_clip(duration_sec=5.0, fps=25.0), spec25)
    assert r25.status == "ok" and r25.filter_padlen_src == pad25

    # Direct steady-state interior attenuation checks at 8.5 Hz (~-55 dB) and 10.0 Hz (~-90 dB)
    t30 = np.arange(300) / 30.0
    for freq_hz, min_atten_db in ((8.5, 50.0), (10.0, 85.0)):
        sig = 0.2 + 0.3 * np.sin(2.0 * math.pi * freq_hz * t30)
        filt = sosfiltfilt(sos30, sig)
        e_in = float(np.mean((np.diff(sig[45:-45:2]) * 15.0) ** 2))
        e_out = float(np.mean((np.diff(filt[45:-45:2]) * 15.0) ** 2))
        atten_db = -10.0 * math.log10(e_out / e_in)
        assert atten_db >= min_atten_db, f"{freq_hz} Hz attenuation was only {atten_db:.2f} dB"

    # Full-pipeline 10.0 Hz signal @ 30 Hz (would alias directly to 5.0 Hz without AA filter!).
    # Note: sosfiltfilt uses default padtype='odd', creating a small endpoint transient on non-mean-ended
    # segments; overall pipeline energy is still crushed > 30 dB relative to the unfiltered aliased signal.
    n = 300
    high_frames = [
        _make_frame(i, 30.0, lw=(0.6, 0.2 + 0.3 * math.sin(2.0 * math.pi * 10.0 * (i / 30.0))), rw=(-0.6, 0.2))
        for i in range(n)
    ]
    res_hi = extract_pose_activity_v2_features(high_frames, spec30)
    assert res_hi.status == "ok"
    unfiltered_lw_15 = 0.2 + 0.3 * np.sin(2.0 * math.pi * 10.0 * (np.arange(0, n, 2) / 30.0))
    aliased_energy = 0.5 * float(np.mean((np.diff(unfiltered_lw_15) * 15.0) ** 2))
    assert res_hi.features.wrist_movement_energy is not None
    full_atten_db = -10.0 * math.log10(res_hi.features.wrist_movement_energy / aliased_energy)
    assert full_atten_db >= 30.0

    # Source FPS < target_fs clamps spectral upper cutoff cleanly
    spec12 = PreprocessingSpecV2(source_fps_hz=12.0)
    low_frames = _make_static_clip(duration_sec=5.0, fps=12.0)
    res12 = extract_pose_activity_v2_features(low_frames, spec12)
    assert res12.source_fps_below_target is True
    assert math.isclose(res12.effective_spectral_max_hz, 4.8, abs_tol=1e-3)


def test_short_segments_long_gaps_and_missing_vs_zero() -> None:
    # 1. Very short source segment (20 frames @ 30 Hz passes min_torso_valid_frames=15,
    #    but fails N > padlen=21) -> dropped cleanly with NO unfiltered decimation.
    short_src = _make_static_clip(duration_sec=20.0 / 30.0, fps=30.0)
    res_short = extract_pose_activity_v2_features(short_src, PreprocessingSpecV2(source_fps_hz=30.0))
    assert res_short.status == "insufficient_data"
    assert res_short.short_segments_dropped_antialias > 0
    assert all(v is None for v in res_short.features.to_ordered_dict().values())

    # 2. 2.0s clip passes scale check but fails N >= 45 (3.0s) FFT/ACF/event minimums -> None (NOT 0.0!)
    two_sec = _make_static_clip(duration_sec=2.0, fps=15.0)
    res_2s = extract_pose_activity_v2_features(two_sec, PreprocessingSpecV2(source_fps_hz=15.0))
    assert res_2s.status == "ok"
    assert res_2s.features.wrist_movement_energy == 0.0
    assert res_2s.features.wrist_spectral_peak_ratio is None
    assert res_2s.features.wrist_is_periodic is None
    assert res_2s.features.wrist_autocorr_peak_strength is None
    assert res_2s.features.arm_extended_event_rate_per_min is None

    # 3. Long gap (> 0.20s) splits 6s clip into two 2.5s segments (< 3.0s each) on BOTH wrists -> FFT/ACF remain None
    gap_frames = []
    for i in range(90):
        t = i / 15.0
        drop = 2.5 <= t < 3.5
        gap_frames.append(
            _make_frame(i, 15.0, lw=None if drop else (0.6, 0.2), rw=None if drop else (-0.6, 0.2))
        )
    res_gap = extract_pose_activity_v2_features(gap_frames, PreprocessingSpecV2(source_fps_hz=15.0))
    assert res_gap.features.head_spectral_peak_ratio == 0.0
    assert res_gap.features.elbow_spectral_peak_ratio == 0.0
    assert res_gap.features.wrist_movement_energy == 0.0
    assert res_gap.features.wrist_spectral_peak_ratio is None
    assert res_gap.features.wrist_dominant_freq_hz is None
    assert res_gap.features.wrist_is_periodic is None
    assert res_gap.features.wrist_autocorr_peak_strength is None
    assert res_gap.features.wrist_autocorr_period_sec is None

    # 4. Missing elbows invalidate arm_extended_* while elevated_* and wrist features stay valid
    no_elbows = _make_static_clip(duration_sec=5.0, fps=15.0, le=None, re=None)
    res_no_e = extract_pose_activity_v2_features(no_elbows, PreprocessingSpecV2(source_fps_hz=15.0))
    assert res_no_e.features.arm_extended_duration_ratio is None
    assert res_no_e.features.arm_extended_event_rate_per_min is None
    assert res_no_e.features.elevated_wrist_osc_rate_per_min == 0.0
    assert res_no_e.features.elevated_wrist_hold_rate_per_min == 0.0

    # 5. Missing head invalidates head_* while wrist/elbow features succeed
    no_head = _make_static_clip(duration_sec=5.0, fps=15.0, head=None)
    res_no_h = extract_pose_activity_v2_features(no_head, PreprocessingSpecV2(source_fps_hz=15.0))
    assert res_no_h.features.head_movement_energy is None
    assert res_no_h.features.head_spectral_peak_ratio is None
    assert res_no_h.features.head_is_periodic is None
    assert res_no_h.features.head_sway_rms is None
    assert res_no_h.features.wrist_movement_energy == 0.0


def test_normalization_failure_and_scale_instability() -> None:
    # Partial hips (< 30% valid) -> scale_unreliable
    no_hips = [
        _make_frame(i, 15.0, lh=None if i < 70 else (0.35, 1.0))
        for i in range(90)
    ]
    r_hips = extract_pose_activity_v2_features(no_hips, PreprocessingSpecV2(source_fps_hz=15.0))
    assert r_hips.status == "scale_unreliable" and r_hips.scale_estimate.scale_value is None

    # Camera depth doubling (IQR/median > 0.60) -> scale_unreliable
    depth_shift = [
        _make_frame(
            i, 15.0,
            ls=(0.5, 0.0), rs=(-0.5, 0.0),
            lh=(0.35, 1.0 if i < 45 else 2.6), rh=(-0.35, 1.0 if i < 45 else 2.6),
        )
        for i in range(90)
    ]
    r_depth = extract_pose_activity_v2_features(depth_shift, PreprocessingSpecV2(source_fps_hz=15.0))
    assert r_depth.status == "scale_unreliable"

    # Persistent extreme sideways ratio (tl/sw > 3.5) -> scale_unreliable
    sideways = [
        _make_frame(i, 15.0, ls=(0.1, 0.0), rs=(-0.1, 0.0), lh=(0.05, 1.2), rh=(-0.05, 1.2))
        for i in range(90)
    ]
    r_side = extract_pose_activity_v2_features(sideways, PreprocessingSpecV2(source_fps_hz=15.0))
    assert r_side.status == "scale_unreliable"

    # Degenerate zero shoulder width (sw == 0) must NOT silently bypass torso/shoulder sanity gate
    sw_zero = [
        _make_frame(i, 15.0, ls=(0.0, 0.0), rs=(0.0, 0.0), lh=(0.0, 1.0), rh=(0.0, 1.0))
        for i in range(60)
    ]
    r_sw0 = extract_pose_activity_v2_features(sw_zero, PreprocessingSpecV2(source_fps_hz=15.0))
    assert r_sw0.status == "scale_unreliable" and r_sw0.scale_estimate.scale_value is None

    # Persistent crouching (tl/sw < 0.80) -> scale_unreliable
    crouch_all = [
        _make_frame(i, 15.0, ls=(0.5, 0.0), rs=(-0.5, 0.0), lh=(0.35, 0.5), rh=(-0.35, 0.5))
        for i in range(60)
    ]
    r_crouch_all = extract_pose_activity_v2_features(crouch_all, PreprocessingSpecV2(source_fps_hz=15.0))
    assert r_crouch_all.status == "scale_unreliable"

    # Tracking ID switch (2.0x abrupt scale jump mid-clip => IQR/median = 0.667 > 0.60) -> scale_unreliable
    # Note: a 50/50 1.8x switch yields IQR/median = 0.571, just below the provisional 0.60 gate.
    id_switch = [
        _make_frame(
            i, 15.0,
            ls=(0.5, 0.0) if i < 45 else (1.0, 0.0),
            rs=(-0.5, 0.0) if i < 45 else (-1.0, 0.0),
            lh=(0.35, 1.0) if i < 45 else (0.70, 2.0),
            rh=(-0.35, 1.0) if i < 45 else (-0.70, 2.0),
        )
        for i in range(90)
    ]
    r_switch = extract_pose_activity_v2_features(id_switch, PreprocessingSpecV2(source_fps_hz=15.0))
    assert r_switch.status == "scale_unreliable"

    # Brief transient crouch (15% of clip) still returns ok with stable clip_torso_p75 scale
    crouch = [
        _make_frame(
            i, 15.0,
            lh=(0.35, 0.25 if 30 <= i < 43 else 1.0),
            rh=(-0.35, 0.25 if 30 <= i < 43 else 1.0),
        )
        for i in range(90)
    ]
    r_base = extract_pose_activity_v2_features(_make_static_clip(6.0, 15.0), PreprocessingSpecV2(source_fps_hz=15.0))
    r_crouch = extract_pose_activity_v2_features(crouch, PreprocessingSpecV2(source_fps_hz=15.0))
    assert r_crouch.status == "ok"
    assert r_crouch.scale_estimate.scale_value is not None and r_base.scale_estimate.scale_value is not None
    assert math.isclose(r_crouch.scale_estimate.scale_value, r_base.scale_estimate.scale_value, rel_tol=1e-6)


def test_one_stationary_wrist_vs_two_stationary_wrists_for_feature_14() -> None:
    fps = 15.0
    n = 90
    # One moving, one stationary -> None (undefined 0/0)
    one_moving = [
        _make_frame(i, fps, lw=(0.6, 0.2 + 0.2 * math.sin(2.0 * math.pi * 1.5 * i / fps)), rw=(-0.6, 0.2))
        for i in range(n)
    ]
    r_one = extract_pose_activity_v2_features(one_moving, PreprocessingSpecV2(source_fps_hz=fps))
    assert r_one.features.bilateral_wrist_speed_corr is None

    # Both stationary -> 0.0 (observed stillness sentinel)
    r_both = extract_pose_activity_v2_features(_make_static_clip(6.0, fps), PreprocessingSpecV2(source_fps_hz=fps))
    assert r_both.features.bilateral_wrist_speed_corr == 0.0

    # Near-zero numerical noise below tolerance (1e-6) is treated as stillness, not amplified noise
    tiny_noise = [
        _make_frame(i, fps, lw=(0.6, 0.2 + (1e-8 if i % 2 == 0 else -1e-8)), rw=(-0.6, 0.2))
        for i in range(n)
    ]
    r_tiny = extract_pose_activity_v2_features(tiny_noise, PreprocessingSpecV2(source_fps_hz=fps))
    assert r_tiny.features.bilateral_wrist_speed_corr == 0.0


def test_hold_hysteresis_boundary_crossings_and_priority_rules() -> None:
    th = EventThresholdsV2(steady_enter=0.45, steady_exit_ratio=1.3)
    assert th.steady_exit == 0.585

    speeds = [0.60, 0.50, 0.45, 0.50, 0.5849, 0.585, 0.50, 0.40]
    expected = [False, False, True, True, True, False, False, True]
    state = False
    actual = []
    for spd in speeds:
        state = run_elevated_wrist_hold_step(
            in_hold=state, elev_cond=True, ext_cond=False, in_osc=False, speed=spd, thresholds=th
        )
        actual.append(state)
    assert actual == expected

    # Priority: ARM_EXTENDED and ELEVATED_OSC both immediately exit an active HOLD
    assert run_elevated_wrist_hold_step(in_hold=True, elev_cond=True, ext_cond=True, in_osc=False, speed=0.0, thresholds=th) is False
    assert run_elevated_wrist_hold_step(in_hold=True, elev_cond=True, ext_cond=False, in_osc=True, speed=0.0, thresholds=th) is False


def test_hand_veto_invariance_exposure_units_and_determinism() -> None:
    fps = 15.0
    n = 150  # 10.0 s

    def _build_ext(with_hands: bool, drop_right: bool = False) -> list[FrameLandmarks]:
        frames = []
        for i in range(n):
            t = i / fps
            # Two clean 1.0s arm extensions on left separated by 2.0s (>= 0.5s cooldown)
            ext = (1.0 <= t < 2.0) or (4.0 <= t < 5.0)
            lw = (1.2, 0.0) if ext else (0.55, 0.35)
            le = (0.85, 0.0) if ext else (0.52, 0.18)
            rw = None if drop_right else ((-1.2, 0.0) if ext else (-0.55, 0.35))
            re = None if drop_right else ((-0.85, 0.0) if ext else (-0.52, 0.18))
            frames.append(_make_frame(i, fps, lw=lw, le=le, rw=rw, re=re, hand_points=with_hands))
        return frames

    spec = PreprocessingSpecV2(source_fps_hz=fps)
    r_no_hands = extract_pose_activity_v2_features(_build_ext(False), spec)
    r_hands = extract_pose_activity_v2_features(_build_ext(True), spec)
    # 1. Hand-veto invariance: identical 19 features with or without 21-point hand arrays!
    assert r_no_hands.features.to_ordered_dict() == r_hands.features.to_ordered_dict()

    # 2. Deterministic repeated execution
    r_repeat = extract_pose_activity_v2_features(_build_ext(False), spec)
    assert r_no_hands.features.to_ordered_dict() == r_repeat.features.to_ordered_dict()

    # 3. Exposure-time unit consistency: 1-arm vs 2-arm symmetric extension yields IDENTICAL rate!
    r_one_arm = extract_pose_activity_v2_features(_build_ext(False, drop_right=True), spec)
    assert r_no_hands.exposure_stats is not None and r_one_arm.exposure_stats is not None
    assert math.isclose(r_no_hands.exposure_stats.arm_side_sum_sec, 2.0 * r_one_arm.exposure_stats.arm_side_sum_sec, abs_tol=1e-6)
    assert r_no_hands.features.arm_extended_event_rate_per_min is not None
    assert r_one_arm.features.arm_extended_event_rate_per_min is not None
    assert math.isclose(
        r_no_hands.features.arm_extended_event_rate_per_min,
        r_one_arm.features.arm_extended_event_rate_per_min,
        abs_tol=1e-5,
    )
    assert math.isclose(
        r_no_hands.features.arm_extended_duration_ratio or 0.0,
        r_one_arm.features.arm_extended_duration_ratio or 0.0,
        abs_tol=1e-5,
    )


def test_event_merging_cooldown_and_minimum_hold_debouncing() -> None:
    fps = 15.0
    n = 120  # 8.0 s

    def _build_two_exts(gap_sec: float, hold_sec: float = 0.6) -> list[FrameLandmarks]:
        frames = []
        s1, e1 = 1.0, 1.0 + hold_sec
        s2, e2 = e1 + gap_sec, e1 + gap_sec + hold_sec
        for i in range(n):
            t = i / fps
            ext = (s1 <= t < e1) or (s2 <= t < e2)
            lw = (1.2, 0.0) if ext else (0.55, 0.35)
            le = (0.85, 0.0) if ext else (0.52, 0.18)
            frames.append(_make_frame(i, fps, lw=lw, le=le, rw=None, re=None))
        return frames

    spec = PreprocessingSpecV2(source_fps_hz=fps)
    # Gap 0.40s <= cooldown 0.50s -> merges into 1 event
    r_merge = extract_pose_activity_v2_features(_build_two_exts(gap_sec=0.40), spec)
    assert r_merge.exposure_stats is not None
    expected_1 = 1.0 / (r_merge.exposure_stats.arm_side_sum_sec / 60.0)
    assert r_merge.features.arm_extended_event_rate_per_min is not None
    assert math.isclose(r_merge.features.arm_extended_event_rate_per_min, expected_1, rel_tol=1e-5)

    # Gap 0.67s > cooldown 0.50s -> 2 distinct events
    r_sep = extract_pose_activity_v2_features(_build_two_exts(gap_sec=0.67), spec)
    assert r_sep.exposure_stats is not None
    expected_2 = 2.0 / (r_sep.exposure_stats.arm_side_sum_sec / 60.0)
    assert r_sep.features.arm_extended_event_rate_per_min is not None
    assert math.isclose(r_sep.features.arm_extended_event_rate_per_min, expected_2, rel_tol=1e-5)

    # Brief 0.25s extension (< min_hold_ext_sec=0.40s) -> debounced to 0 events
    r_short = extract_pose_activity_v2_features(_build_two_exts(gap_sec=2.0, hold_sec=0.25), spec)
    assert r_short.features.arm_extended_event_rate_per_min == 0.0


def test_elevated_wrist_osc_and_hold_rates_and_unit_consistency() -> None:
    fps = 15.0
    n = 120  # 8.0 s

    # Steady elevated left wrist (y = -0.35 => elev = +0.35 > 0.09) held for 2.0s; right wrist dropped
    hold_frames = [
        _make_frame(
            i, fps,
            lw=(0.6, -0.35) if (1.0 <= i / fps < 3.0) else (0.55, 0.35),
            rw=None, re=None,
        )
        for i in range(n)
    ]
    r_hold = extract_pose_activity_v2_features(hold_frames, PreprocessingSpecV2(source_fps_hz=fps))
    assert r_hold.exposure_stats is not None
    expected_hold_rate = 1.0 / (r_hold.exposure_stats.wrist_side_sum_sec / 60.0)
    assert r_hold.features.elevated_wrist_hold_rate_per_min is not None
    assert math.isclose(r_hold.features.elevated_wrist_hold_rate_per_min, expected_hold_rate, rel_tol=1e-5)
    assert r_hold.features.elevated_wrist_osc_rate_per_min == 0.0

    # Elevated oscillating left wrist (~2.0 Hz horizontal wave for 2.0s)
    osc_frames = []
    for i in range(n):
        t = i / fps
        if 1.0 <= t < 3.0:
            lw = (0.6 + 0.18 * math.sin(2.0 * math.pi * 2.0 * (t - 1.0)), -0.35)
        else:
            lw = (0.55, 0.35)
        osc_frames.append(_make_frame(i, fps, lw=lw, rw=None, re=None))
    r_osc = extract_pose_activity_v2_features(osc_frames, PreprocessingSpecV2(source_fps_hz=fps))
    assert r_osc.exposure_stats is not None
    expected_osc_rate = 1.0 / (r_osc.exposure_stats.wrist_side_sum_sec / 60.0)
    assert r_osc.features.elevated_wrist_osc_rate_per_min is not None
    assert math.isclose(r_osc.features.elevated_wrist_osc_rate_per_min, expected_osc_rate, rel_tol=1e-5)
    assert r_osc.features.elevated_wrist_hold_rate_per_min == 0.0


def test_spectral_length_weighting_winner_and_autocorr_existence() -> None:
    fps = 15.0
    # Left wrist has two unequal-length periodic segments (4.0s @ 1.5Hz, 3.0s @ 3.0Hz)
    # separated by a 1.0s gap; right wrist is static -> left wins both ratio and dominant freq.
    # Total clip = 8.0s (120 frames).
    frames = []
    for i in range(120):
        t = i / fps
        if 0.0 <= t < 4.0:
            lw = (0.6, 0.2 + 0.25 * math.sin(2.0 * math.pi * 1.5 * t))
        elif 4.0 <= t < 5.0:
            lw = None
        else:
            lw = (0.6, 0.2 + 0.25 * math.sin(2.0 * math.pi * 3.0 * (t - 5.0)))
        frames.append(_make_frame(i, fps, lw=lw, rw=(-0.6, 0.2)))

    res = extract_pose_activity_v2_features(frames, PreprocessingSpecV2(source_fps_hz=fps))
    assert res.status == "ok"
    assert res.features.wrist_is_periodic == 1.0
    assert res.features.wrist_spectral_peak_ratio is not None and res.features.wrist_spectral_peak_ratio > 0.5
    # Length-weighted average of 1.5 Hz (60 frames) and 3.0 Hz (45 frames) is exactly (60*1.5 + 45*3.0)/105
    assert res.features.wrist_dominant_freq_hz is not None
    assert math.isclose(res.features.wrist_dominant_freq_hz, (60.0 * 1.5 + 45.0 * 3.0) / 105.0, abs_tol=1e-5)

    # Single winning autocorrelation tuple: period matches the winning periodic segment (not static side)
    assert res.features.wrist_autocorr_peak_strength is not None and res.features.wrist_autocorr_peak_strength >= 0.30
    assert res.features.wrist_autocorr_period_sec is not None and res.features.wrist_autocorr_period_sec > 0.0

    # Left/right tie-break: identical periodic signals produce deterministic identical features
    sym_frames = [
        _make_frame(
            i, fps,
            lw=(0.6, 0.2 + 0.25 * math.sin(2.0 * math.pi * 2.0 * (i / fps))),
            rw=(-0.6, 0.2 + 0.25 * math.sin(2.0 * math.pi * 2.0 * (i / fps))),
        )
        for i in range(90)
    ]
    r_sym = extract_pose_activity_v2_features(sym_frames, PreprocessingSpecV2(source_fps_hz=fps))
    assert r_sym.features.wrist_dominant_freq_hz is not None
    assert abs(r_sym.features.wrist_dominant_freq_hz - 2.0) < 0.15


def test_cranium_proxy_head_anchor_fallback_order() -> None:
    fps = 15.0
    n = 60

    def _build_pose33(*, ears_ok: bool, eyes_ok: bool, nose_ok: bool) -> list[FrameLandmarks]:
        frames = []
        for i in range(n):
            t = i / fps
            f = _make_frame(i, fps, head=(0.99, -0.99))  # sentinel upper_body head
            pts = [_pt(0.0, -0.4, vis=0.0) for _ in range(33)]
            pts[0] = _pt(0.10 * math.sin(2.0 * math.pi * 1.0 * t), -0.40, vis=0.95 if nose_ok else 0.1)
            pts[2] = _pt(0.05 + 0.08 * math.sin(2.0 * math.pi * 1.0 * t), -0.45, vis=0.95 if eyes_ok else 0.1)
            pts[5] = _pt(-0.05 + 0.08 * math.sin(2.0 * math.pi * 1.0 * t), -0.45, vis=0.95 if eyes_ok else 0.1)
            pts[7] = _pt(0.08, -0.42, vis=0.95 if ears_ok else 0.1)
            pts[8] = _pt(-0.08, -0.42, vis=0.95 if ears_ok else 0.1)
            frames.append(f.model_copy(update={"pose_landmarks": pts}))
        return frames

    spec = PreprocessingSpecV2(source_fps_hz=fps, head_anchor="cranium_proxy")
    # Ears visible -> static ear midpoint (head_movement_energy ~ 0.0 within float64 precision)
    e_ears = extract_pose_activity_v2_features(_build_pose33(ears_ok=True, eyes_ok=True, nose_ok=True), spec).features.head_movement_energy
    assert e_ears is not None and math.isclose(e_ears, 0.0, abs_tol=1e-24)
    # Ears occluded, eyes visible -> moving eye midpoint (> 0)
    r_eyes = extract_pose_activity_v2_features(_build_pose33(ears_ok=False, eyes_ok=True, nose_ok=True), spec)
    assert r_eyes.features.head_movement_energy is not None and r_eyes.features.head_movement_energy > 0.01
    # Ears & eyes occluded, nose visible -> larger moving nose (> eye energy)
    r_nose = extract_pose_activity_v2_features(_build_pose33(ears_ok=False, eyes_ok=False, nose_ok=True), spec)
    assert r_nose.features.head_movement_energy is not None and r_eyes.features.head_movement_energy is not None
    assert r_nose.features.head_movement_energy > r_eyes.features.head_movement_energy
    # All pose33 head landmarks occluded -> falls back to static upper_body head (0.0)
    r_fb = extract_pose_activity_v2_features(_build_pose33(ears_ok=False, eyes_ok=False, nose_ok=False), spec)
    assert r_fb.features.head_movement_energy == 0.0

    # head_anchor='existing_head' ignores pose33 cranium_proxy and uses static upper_body head
    spec_ex = PreprocessingSpecV2(source_fps_hz=fps, head_anchor="existing_head")
    r_ex = extract_pose_activity_v2_features(_build_pose33(ears_ok=False, eyes_ok=False, nose_ok=True), spec_ex)
    assert r_ex.features.head_movement_energy == 0.0


def test_audit_regression_timestamp_validation_and_nonuniform_regridding() -> None:
    spec30 = PreprocessingSpecV2(source_fps_hz=30.0)

    # Duplicate timestamp rejected
    dup_frames = _make_static_clip(duration_sec=2.0, fps=30.0)
    dup_frames[10] = dup_frames[10].model_copy(update={"timestamp_sec": dup_frames[9].timestamp_sec})
    with pytest.raises(ValueError, match="strictly increasing"):
        extract_pose_activity_v2_features(dup_frames, spec30)

    # Decreasing timestamp rejected
    dec_frames = _make_static_clip(duration_sec=2.0, fps=30.0)
    dec_frames[10] = dec_frames[10].model_copy(update={"timestamp_sec": dec_frames[9].timestamp_sec - 0.01})
    with pytest.raises(ValueError, match="strictly increasing"):
        extract_pose_activity_v2_features(dec_frames, spec30)

    # FPS mismatch (60 Hz timestamps passed with source_fps_hz=30.0) rejected
    fps60_frames = _make_static_clip(duration_sec=2.0, fps=60.0)
    with pytest.raises(ValueError, match="disagrees with spec.source_fps_hz"):
        extract_pose_activity_v2_features(fps60_frames, spec30)

    # Omitted frames (30, 31, 32 missing at 30 Hz => 0.133s <= max_gap_sec=0.20s) regridded cleanly with warning
    omitted = [_make_frame(i, 30.0) for i in range(90) if i not in (30, 31, 32)]
    r_om = extract_pose_activity_v2_features(omitted, spec30)
    assert r_om.status == "ok"
    assert any("Regridded" in w for w in r_om.warnings)


def test_audit_regression_target_nyquist_empty_band_and_threshold_consistency() -> None:
    # antialias_cutoff_hz above target Nyquist (6.0 >= 10.0 / 2) rejected
    with pytest.raises(ValidationError, match="target Nyquist"):
        PreprocessingSpecV2(source_fps_hz=30.0, target_fs_hz=10.0, antialias_cutoff_hz=6.0)

    # Empty spectral band at ultra-low source_fps_hz emits explicit warning
    spec_15 = PreprocessingSpecV2(source_fps_hz=1.5)
    r_15 = extract_pose_activity_v2_features(_make_static_clip(duration_sec=20.0, fps=1.5), spec_15)
    assert r_15.features.wrist_spectral_peak_ratio is None
    assert any("empty" in w.lower() for w in r_15.warnings)

    # Derived hysteresis bounds remain strictly ordered even at tiny values (no rounding to 0.0!)
    th_tiny = EventThresholdsV2(steady_enter=1e-7, steady_exit_ratio=1.3, near_zero_std_tol=1e-6, near_zero_var_tol=1e-12)
    assert th_tiny.steady_exit > th_tiny.steady_enter

    # Inconsistent std/var tolerances rejected
    with pytest.raises(ValidationError, match="tolerance consistency"):
        EventThresholdsV2(near_zero_std_tol=1e-2, near_zero_var_tol=1e-12)


def test_audit_regression_fsm_priority_vertical_osc_and_autocorr_sign() -> None:
    fps = 15.0
    n = 120  # 8.0 s

    # 1. End-to-end FSM priority: straight elevated arm waving at 2.0 Hz must NOT count as ELEVATED_OSC or HOLD
    ext_osc = []
    for i in range(n):
        t = i / fps
        if 1.0 <= t < 3.0:
            x = 0.6 + 0.18 * math.sin(2.0 * math.pi * 2.0 * (t - 1.0))
            lw = (x, -0.35)
            le = (0.5 * (0.5 + x), -0.175)
        else:
            lw = (0.55, 0.35)
            le = (0.52, 0.18)
        ext_osc.append(_make_frame(i, fps, lw=lw, le=le, rw=None, re=None))
    r_ov = extract_pose_activity_v2_features(ext_osc, PreprocessingSpecV2(source_fps_hz=fps))
    assert r_ov.features.arm_extended_event_rate_per_min is not None and r_ov.features.arm_extended_event_rate_per_min > 0.0
    assert r_ov.features.elevated_wrist_osc_rate_per_min == 0.0
    assert r_ov.features.elevated_wrist_hold_rate_per_min == 0.0

    # 2. Vertical elevated oscillation (bent arm) detected as OSC, NOT HOLD
    v_osc = []
    for i in range(n):
        t = i / fps
        if 1.0 <= t < 3.0:
            lw = (0.6, -0.35 + 0.15 * math.sin(2.0 * math.pi * 2.0 * (t - 1.0)))
        else:
            lw = (0.55, 0.35)
        v_osc.append(_make_frame(i, fps, lw=lw, rw=None, re=None))
    r_vo = extract_pose_activity_v2_features(v_osc, PreprocessingSpecV2(source_fps_hz=fps))
    assert r_vo.features.elevated_wrist_osc_rate_per_min is not None and r_vo.features.elevated_wrist_osc_rate_per_min > 0.0
    assert r_vo.features.elevated_wrist_hold_rate_per_min == 0.0

    # 3. Signed zero check: non-periodic/static autocorrelation peak is +0.0 (never -0.0)
    r_stat = extract_pose_activity_v2_features(_make_static_clip(6.0, fps), PreprocessingSpecV2(source_fps_hz=fps))
    assert r_stat.features.wrist_autocorr_peak_strength == 0.0
    assert math.copysign(1.0, r_stat.features.wrist_autocorr_peak_strength) == 1.0
    assert r_stat.features.head_autocorr_peak_strength == 0.0
    assert math.copysign(1.0, r_stat.features.head_autocorr_peak_strength) == 1.0

    # 4. Tiny 2-frame occluded right wrist glimpse is excluded from unweighted wrist_movement_energy mean
    lw_only = [
        _make_frame(i, fps, lw=(0.6, 0.2 + 0.3 * math.sin(2.0 * math.pi * 2.0 * (i / fps))), rw=None)
        for i in range(60)
    ]
    with_glimpse = [
        _make_frame(i, fps, lw=(0.6, 0.2 + 0.3 * math.sin(2.0 * math.pi * 2.0 * (i / fps))), rw=(-0.6, 0.2) if i < 2 else None)
        for i in range(60)
    ]
    r_lwo = extract_pose_activity_v2_features(lw_only, PreprocessingSpecV2(source_fps_hz=fps))
    r_gl = extract_pose_activity_v2_features(with_glimpse, PreprocessingSpecV2(source_fps_hz=fps))
    assert r_lwo.features.wrist_movement_energy == r_gl.features.wrist_movement_energy
    assert any("Excluded right_wrist" in w for w in r_gl.warnings)


def test_audit_regression_all_excluded_modalities_and_corr_bounds() -> None:
    fps = 15.0
    base = [
        _make_frame(
            i, fps,
            lw=(0.6, 0.2 + 0.2 * math.sin(2.0 * math.pi * 1.5 * (i / fps))),
            rw=(-0.6, 0.2 + 0.2 * math.sin(2.0 * math.pi * 1.5 * (i / fps))),
        )
        for i in range(60)
    ]
    polluted = [
        f.model_copy(
            update={
                "face_detected": True,
                "face_landmarks": [_pt(99.0, -99.0)],
                "iris_left_landmarks": [_pt(50.0, 50.0)],
                "iris_right_landmarks": [_pt(-50.0, -50.0)],
                "facial_blendshapes": {"smile": 0.99},
                "head_pose_euler": {"yaw": 45.0, "pitch": -30.0, "roll": 15.0},
                "left_hand_detected": True,
                "right_hand_detected": True,
                "left_hand_landmarks": [_pt(10.0, 10.0) for _ in range(21)],
                "right_hand_landmarks": [_pt(-10.0, -10.0) for _ in range(21)],
            }
        )
        for f in base
    ]
    spec = PreprocessingSpecV2(source_fps_hz=fps)
    r_base = extract_pose_activity_v2_features(base, spec)
    r_pol = extract_pose_activity_v2_features(polluted, spec)
    assert r_base.features.to_ordered_dict() == r_pol.features.to_ordered_dict()
    assert r_base.features.bilateral_wrist_speed_corr is not None
    assert -1.0 <= r_base.features.bilateral_wrist_speed_corr <= 1.0

    # < 30 shared consecutive pairs returns None for Feature 14
    short_corr = extract_pose_activity_v2_features(_make_static_clip(duration_sec=1.5, fps=fps), spec)
    assert short_corr.features.bilateral_wrist_speed_corr is None
