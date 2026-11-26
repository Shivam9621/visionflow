"""Tests for configuration parsing and validation."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from visionflow.config import PipelineConfig, load_config


def test_load_default_config() -> None:
    """Test loading the default YAML configuration file."""
    config_path = Path("configs/default.yaml")
    config = load_config(config_path)

    assert isinstance(config, PipelineConfig)
    assert config.source.queue_size == 64
    assert config.detector.backend == "yolo_torch"
    assert config.detector.model_path == "yolo11n.pt"
    assert config.detector.target_classes == [0]
    assert config.tracker.track_buffer == 30
    assert config.analytics.line_counter.enabled is True
    assert len(config.analytics.zones) == 1
    assert config.analytics.zones[0].name == "entrance_zone"


def test_load_config_missing_file() -> None:
    """Test loading non-existent config file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_config("configs/non_existent_file.yaml")


def test_load_config_invalid_data(tmp_path: Path) -> None:
    """Test loading invalid YAML content raises ValueError or ValidationError."""
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("- this is a list, not a dict\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must be a dictionary"):
        load_config(bad_yaml)

    invalid_val_yaml = tmp_path / "invalid_val.yaml"
    invalid_val_yaml.write_text("detector:\n  confidence_threshold: 1.5\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(invalid_val_yaml)
