from pathlib import Path

import yaml
import pytest

from accelerometer_pipeline.config import (
    ConfigError,
    load_app_config,
    load_pipeline_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_checked_in_configs_validate() -> None:
    pipeline = load_pipeline_config(PROJECT_ROOT / "configs" / "pipeline.yaml")
    app = load_app_config(PROJECT_ROOT / "configs" / "app.yaml")

    assert pipeline.processing.epoch_seconds == 10
    assert pipeline.labels.min_label_purity == 0.50
    assert pipeline.nonwear.method == "vector_magnitude_sd"
    assert pipeline.evaluation.classifier_backends == ["random_forest"]
    assert app.app.default_window_mode in app.app.allowed_window_modes


def test_classifier_backend_list_accepts_random_forest_and_mlp(tmp_path: Path) -> None:
    source = PROJECT_ROOT / "configs" / "pipeline.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["evaluation"]["classifier_backends"] = ["random_forest", "mlp"]
    config_path = tmp_path / "two_classifiers.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    loaded = load_pipeline_config(config_path)

    assert loaded.evaluation.classifier_backends == ["random_forest", "mlp"]


@pytest.mark.parametrize("backends", [[], ["mlp", "mlp"], ["unknown"]])
def test_classifier_backend_list_rejects_empty_duplicate_or_unknown_values(
    backends: list[str],
    tmp_path: Path,
) -> None:
    source = PROJECT_ROOT / "configs" / "pipeline.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["evaluation"]["classifier_backends"] = backends
    config_path = tmp_path / "invalid_classifiers.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ConfigError, match="classifier_backends"):
        load_pipeline_config(config_path)


def test_missing_required_config_field_fails_fast(tmp_path: Path) -> None:
    config_path = tmp_path / "incomplete.yaml"
    config_path.write_text("data: {}\n", encoding="utf-8")

    with pytest.raises(ConfigError, match="expected_sampling_hz"):
        load_pipeline_config(config_path)


def test_unknown_config_field_fails_fast(tmp_path: Path) -> None:
    source = PROJECT_ROOT / "configs" / "pipeline.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["unexpected_setting"] = True
    config_path = tmp_path / "unknown.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ConfigError, match="unexpected_setting"):
        load_pipeline_config(config_path)


def test_default_window_must_be_allowed(tmp_path: Path) -> None:
    source = PROJECT_ROOT / "configs" / "app.yaml"
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["app"]["allowed_window_modes"] = ["trailing_24_hours"]
    config_path = tmp_path / "invalid_app.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ConfigError, match="default_window_mode"):
        load_app_config(config_path)
