"""Unit tests for ASDInsight configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from asdinsight.config import (
    AppConfig,
    TrainingConfig,
    load_app_config,
    load_training_config,
)


def test_load_default_app_config() -> None:
    cfg = load_app_config()
    assert isinstance(cfg, AppConfig)
    assert cfg.app.name == "ASDInsight"
    assert ".mp4" in cfg.video.allowed_extensions
    assert cfg.video.min_duration_sec < cfg.video.max_duration_sec
    assert cfg.quality.min_brightness < cfg.quality.max_brightness
    assert cfg.inference.inconclusive_low_threshold < cfg.inference.inconclusive_high_threshold
    assert "not a medical or clinical diagnosis" in cfg.inference.disclaimer.lower()


def test_load_default_training_config() -> None:
    cfg = load_training_config()
    assert isinstance(cfg, TrainingConfig)
    assert cfg.reproducibility.random_seed == 42
    assert cfg.datasets.require_subject_id is True
    assert cfg.cross_validation.strategy == "stratified_group_kfold"
    assert cfg.cross_validation.group_column == "subject_id"
    assert cfg.cross_validation.n_splits >= 2


def test_missing_config_file_raises(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.yaml"
    with pytest.raises(FileNotFoundError):
        load_app_config(missing_path)
    with pytest.raises(FileNotFoundError):
        load_training_config(missing_path)


def test_invalid_duration_bounds_rejected(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_video.yaml"
    bad_yaml.write_text(
        yaml.safe_dump({"video": {"min_duration_sec": 120.0, "max_duration_sec": 60.0}}),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="min_duration_sec"):
        load_app_config(bad_yaml)


def test_invalid_brightness_bounds_rejected(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_quality.yaml"
    bad_yaml.write_text(
        yaml.safe_dump({"quality": {"min_brightness": 200.0, "max_brightness": 100.0}}),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="min_brightness"):
        load_app_config(bad_yaml)


def test_invalid_inconclusive_band_rejected(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_inf.yaml"
    bad_yaml.write_text(
        yaml.safe_dump(
            {
                "inference": {
                    "inconclusive_low_threshold": 0.7,
                    "inconclusive_high_threshold": 0.4,
                }
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError, match="inconclusive_low_threshold"):
        load_app_config(bad_yaml)


def test_unknown_yaml_key_rejected(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "unknown_key.yaml"
    bad_yaml.write_text(
        yaml.safe_dump({"unexpected_section": {"foo": 1}}),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_app_config(bad_yaml)


def test_extension_normalization() -> None:
    cfg = AppConfig(video={"allowed_extensions": ["MP4", ".Mov"]})
    assert cfg.video.allowed_extensions == [".mp4", ".mov"]


def test_env_override_applies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASDINSIGHT_APP__LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("ASDINSIGHT_APP__DATABASE_PATH", "custom_state/my_db.sqlite3")
    monkeypatch.setenv("ASDINSIGHT_APP__ALLOW_PUBLIC_DEMO_ANALYSIS", "true")
    cfg = load_app_config()
    assert cfg.app.log_level == "DEBUG"
    assert cfg.app.database_path == Path("custom_state/my_db.sqlite3")
    assert cfg.app.allow_public_demo_analysis is True


def test_default_database_path_outside_temp_and_auth_fail_closed() -> None:
    cfg = load_app_config()
    assert cfg.app.database_path == Path("data/state/asdinsight_state.sqlite3")
    assert "tmp" not in cfg.app.database_path.parts
    assert cfg.app.allow_public_demo_analysis is False
