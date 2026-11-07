"""Typed loading and validation for pipeline and app configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, TypeVar
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


class ConfigError(ValueError):
    """Raised when a configuration file cannot be loaded or validated."""


class StrictConfigModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class DataSettings(StrictConfigModel):
    expected_sampling_hz: int = Field(gt=0)
    axis_min_g: float
    axis_max_g: float

    @model_validator(mode="after")
    def validate_axis_range(self) -> DataSettings:
        if self.axis_min_g >= self.axis_max_g:
            raise ValueError("axis_min_g must be less than axis_max_g")
        return self


class QualitySettings(StrictConfigModel):
    max_nonfinite_fraction: float = Field(ge=0.0, le=1.0)
    timestamp_gap_factor: float = Field(gt=1.0)
    out_of_range_policy: Literal["flag_only"]
    clipping_window_seconds: int = Field(gt=0)
    clipping_step_seconds: int = Field(gt=0)
    clipping_rail_tolerance_g: float = Field(gt=0.0)
    clipping_fraction_limit: float = Field(ge=0.0, le=1.0)
    clipping_severe_abs_g_threshold: float = Field(gt=0.0)
    sensitivity_clipping_fraction_limit: list[float] = Field(min_length=1)
    sensitivity_timestamp_gap_factor: list[float] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_sensitivity_values(self) -> QualitySettings:
        if any(not 0.0 <= value <= 1.0 for value in self.sensitivity_clipping_fraction_limit):
            raise ValueError("sensitivity_clipping_fraction_limit values must be in [0, 1]")
        if any(value <= 1.0 for value in self.sensitivity_timestamp_gap_factor):
            raise ValueError("sensitivity_timestamp_gap_factor values must be greater than 1")
        return self


class ProcessingSettings(StrictConfigModel):
    epoch_seconds: int = Field(gt=0)
    epoch_alignment: Literal["recording_start"]


class LabelSettings(StrictConfigModel):
    min_label_purity: float = Field(ge=0.0, le=1.0)
    label_tie_policy: Literal["mixed_label"]
    sensitivity_min_label_purity: list[float] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_sensitivity_values(self) -> LabelSettings:
        if any(not 0.0 <= value <= 1.0 for value in self.sensitivity_min_label_purity):
            raise ValueError("sensitivity_min_label_purity values must be in [0, 1]")
        return self


class NonwearSettings(StrictConfigModel):
    method: Literal["vector_magnitude_sd"]
    source_doi: str = Field(min_length=1)
    window_seconds: int = Field(gt=0)
    step_seconds: int = Field(gt=0)
    vector_magnitude_sd_threshold_mg: float = Field(gt=0.0)
    min_consecutive_windows: int = Field(gt=0)
    short_wear_duration_lt_minutes: float = Field(gt=0.0)
    short_wear_to_each_bordering_nonwear_fraction_lt: float = Field(ge=0.0, le=1.0)
    sleep_context_bridge_seconds: int = Field(ge=0)
    sleep_overlap_policy: Literal["preserve_reference_sleep_mark_unlabeled_ambiguous"]
    sensitivity_min_consecutive_minutes: list[float] = Field(min_length=1)
    sensitivity_sd_threshold_mg: list[float] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_sensitivity_values(self) -> NonwearSettings:
        if any(value <= 0.0 for value in self.sensitivity_min_consecutive_minutes):
            raise ValueError("sensitivity_min_consecutive_minutes values must be positive")
        if any(value <= 0.0 for value in self.sensitivity_sd_threshold_mg):
            raise ValueError("sensitivity_sd_threshold_mg values must be positive")
        return self


class EstimatorSettings(StrictConfigModel):
    backend: str = Field(min_length=1)
    random_seed: int = Field(ge=0)
    class_weight: Literal["balanced"]
    n_estimators: int = Field(gt=0)
    training_progress_interval_trees: int = Field(ge=0)
    mlp_hidden_layer_size: int = Field(gt=0)
    mlp_max_iter: int = Field(gt=0)
    mlp_validation_fraction: float = Field(gt=0.0, lt=1.0)
    mlp_tol: float = Field(gt=0.0)
    mlp_n_iter_no_change: int = Field(gt=0)


class EvaluationSettings(StrictConfigModel):
    outer_split: Literal["leave_one_participant_out"]
    model_selection: Literal["fixed_config_with_optional_inner_early_stopping"]
    classifier_backends: list[Literal["random_forest", "mlp"]] = Field(min_length=1)
    gap_simulation_error_percentile: int = Field(gt=0, le=100)
    progress_log_enabled: bool

    @model_validator(mode="after")
    def validate_classifier_backends(self) -> EvaluationSettings:
        if len(set(self.classifier_backends)) != len(self.classifier_backends):
            raise ValueError("classifier_backends must not contain duplicates")
        return self


class PipelineConfig(StrictConfigModel):
    data: DataSettings
    quality: QualitySettings
    processing: ProcessingSettings
    labels: LabelSettings
    nonwear: NonwearSettings
    estimator: EstimatorSettings
    evaluation: EvaluationSettings


class LLMSettings(StrictConfigModel):
    provider: Literal["ollama", "rule_based"]
    model_tag: str = Field(min_length=1)
    base_url: str = Field(min_length=1)
    connect_timeout_seconds: float = Field(gt=0.0)
    request_timeout_seconds: float = Field(gt=0.0)
    max_output_tokens: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_base_url(self) -> LLMSettings:
        parsed = urlsplit(self.base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("base_url must be an absolute http(s) URL")
        return self


WindowMode = Literal["calendar_day", "trailing_24_hours"]


class AppWindowSettings(StrictConfigModel):
    default_window_mode: WindowMode
    allowed_window_modes: list[WindowMode] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_modes(self) -> AppWindowSettings:
        if len(set(self.allowed_window_modes)) != len(self.allowed_window_modes):
            raise ValueError("allowed_window_modes must not contain duplicates")
        if self.default_window_mode not in self.allowed_window_modes:
            raise ValueError("default_window_mode must be included in allowed_window_modes")
        return self


class AppConfig(StrictConfigModel):
    llm: LLMSettings
    app: AppWindowSettings


ConfigModel = TypeVar("ConfigModel", bound=StrictConfigModel)


def _read_yaml_mapping(path: str | Path) -> tuple[Path, dict[str, object]]:
    config_path = Path(path)
    try:
        with config_path.open("r", encoding="utf-8") as config_file:
            contents = yaml.safe_load(config_file)
    except FileNotFoundError as error:
        raise ConfigError(f"Configuration file not found: {config_path}") from error
    except OSError as error:
        raise ConfigError(f"Could not read configuration file {config_path}: {error}") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"Invalid YAML in {config_path}: {error}") from error

    if not isinstance(contents, dict):
        raise ConfigError(f"Configuration root in {config_path} must be a YAML mapping")
    return config_path, contents


def _load_config(path: str | Path, model_type: type[ConfigModel]) -> ConfigModel:
    config_path, contents = _read_yaml_mapping(path)
    try:
        return model_type.model_validate(contents)
    except ValidationError as error:
        details = []
        for issue in error.errors():
            location = ".".join(str(part) for part in issue["loc"]) or "<root>"
            details.append(f"{location}: {issue['msg']}")
        raise ConfigError(f"Invalid configuration in {config_path}:\n- " + "\n- ".join(details)) from error


def load_pipeline_config(path: str | Path = "configs/pipeline.yaml") -> PipelineConfig:
    """Load and validate pipeline configuration."""
    return _load_config(path, PipelineConfig)


def load_app_config(path: str | Path = "configs/app.yaml") -> AppConfig:
    """Load and validate app/chat configuration."""
    return _load_config(path, AppConfig)
