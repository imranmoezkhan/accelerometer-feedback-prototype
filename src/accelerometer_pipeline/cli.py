"""Command-line entry point for pipeline utilities."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

from accelerometer_pipeline.config import ConfigError, load_app_config, load_pipeline_config


def _create_progress_logger(path: Path, initial_message: str = "Validation run started"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")

    def write_progress(message: str) -> None:
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        with path.open("a", encoding="utf-8") as progress_file:
            progress_file.write(f"{timestamp}\t{message}\n")
            progress_file.flush()

    write_progress(initial_message)
    return write_progress


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="accelerometer-pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser(
        "validate-config",
        help="validate pipeline and app YAML before processing",
    )
    validate_parser.add_argument(
        "--pipeline-config", type=Path, default=Path("configs/pipeline.yaml")
    )
    validate_parser.add_argument(
        "--app-config", type=Path, default=Path("configs/app.yaml")
    )

    audit_parser = subparsers.add_parser(
        "audit-data",
        help="audit participant Parquet files sequentially and write QC reports",
    )
    audit_parser.add_argument("--input-dir", type=Path, default=Path("Data"))
    audit_parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("reports/data_availability_by_participant.csv"),
    )
    audit_parser.add_argument(
        "--trace-plot",
        type=Path,
        default=Path("reports/signal_trace_review.png"),
    )
    audit_parser.add_argument(
        "--pipeline-config", type=Path, default=Path("configs/pipeline.yaml")
    )

    nonwear_parser = subparsers.add_parser(
        "nonwear-sensitivity",
        help="run the configured SD_VM sensitivity grid sequentially",
    )
    nonwear_parser.add_argument("--input-dir", type=Path, default=Path("Data"))
    nonwear_parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("reports/nonwear_sensitivity_by_participant.csv"),
    )
    nonwear_parser.add_argument(
        "--pipeline-config", type=Path, default=Path("configs/pipeline.yaml")
    )

    evaluation_parser = subparsers.add_parser(
        "evaluate-validation",
        help="run fixed-baseline outer LOPO validation and reports",
    )
    evaluation_parser.add_argument("--input-dir", type=Path, default=Path("Data"))
    evaluation_parser.add_argument(
        "--output-dir", type=Path, default=Path("reports/validation_runs")
    )
    evaluation_parser.add_argument(
        "--pipeline-config", type=Path, default=Path("configs/pipeline.yaml")
    )

    export_parser = subparsers.add_parser(
        "export-activity-days",
        help="process participants sequentially and export validated activity-day JSON",
    )
    export_parser.add_argument("--input-dir", type=Path, default=Path("Data"))
    export_parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/activity_day_runs")
    )
    export_parser.add_argument(
        "--pipeline-config", type=Path, default=Path("configs/pipeline.yaml")
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run CLI command and return a process exit code."""
    parser = _build_parser()
    arguments = parser.parse_args(argv)

    if arguments.command == "validate-config":
        try:
            pipeline = load_pipeline_config(arguments.pipeline_config)
            app = load_app_config(arguments.app_config)
        except ConfigError as error:
            parser.exit(2, f"configuration error: {error}\n")

        pipeline_hash = hashlib.sha256(arguments.pipeline_config.read_bytes()).hexdigest()
        app_hash = hashlib.sha256(arguments.app_config.read_bytes()).hexdigest()
        print(
            json.dumps(
                {
                    "status": "valid",
                    "pipeline_config": str(arguments.pipeline_config),
                    "pipeline_config_sha256": pipeline_hash,
                    "participant_sampling_hz": pipeline.data.expected_sampling_hz,
                    "epoch_seconds": pipeline.processing.epoch_seconds,
                    "label_purity": pipeline.labels.min_label_purity,
                    "nonwear_method": pipeline.nonwear.method,
                    "app_config": str(arguments.app_config),
                    "app_config_sha256": app_hash,
                    "chat_provider": app.llm.provider,
                    "default_window_mode": app.app.default_window_mode,
                },
                indent=2,
            )
        )
        return 0

    if arguments.command == "audit-data":
        try:
            pipeline = load_pipeline_config(arguments.pipeline_config)
        except ConfigError as error:
            parser.exit(2, f"configuration error: {error}\n")

        from accelerometer_pipeline.quality.audit import audit_dataset

        report = audit_dataset(
            input_dir=arguments.input_dir,
            output_csv=arguments.output_csv,
            trace_plot=arguments.trace_plot,
            config=pipeline,
        )
        errors = report["audit_status"].isin(["error", "missing_input"])
        print(
            json.dumps(
                {
                    "status": "error" if errors.any() else "complete",
                    "participants": len(report),
                    "flagged_participants": int((report["audit_status"] == "flagged").sum()),
                    "input_errors": int(errors.sum()),
                    "report_csv": str(arguments.output_csv),
                    "trace_plot": str(arguments.trace_plot),
                },
                indent=2,
            )
        )
        return 1 if errors.any() else 0

    if arguments.command == "nonwear-sensitivity":
        try:
            pipeline = load_pipeline_config(arguments.pipeline_config)
        except ConfigError as error:
            parser.exit(2, f"configuration error: {error}\n")

        from accelerometer_pipeline.nonwear import run_nonwear_sensitivity

        report = run_nonwear_sensitivity(
            input_dir=arguments.input_dir,
            output_csv=arguments.output_csv,
            config=pipeline,
        )
        if "audit_status" in report.columns:
            errors = report["audit_status"].isin(["error", "missing_input"])
            successful_rows = report.loc[~errors]
            error_count = int(errors.sum())
        else:
            successful_rows = report
            error_count = 0
        participant_count = int(successful_rows["participant_id"].nunique())
        print(
            json.dumps(
                {
                    "status": "error" if error_count else "complete",
                    "participants": participant_count,
                    "sensitivity_rows": len(successful_rows),
                    "input_errors": error_count,
                    "interpretation": "sensitivity_not_accuracy",
                    "report_csv": str(arguments.output_csv),
                },
                indent=2,
            )
        )
        return 1 if error_count else 0

    if arguments.command == "evaluate-validation":
        try:
            pipeline = load_pipeline_config(arguments.pipeline_config)
        except ConfigError as error:
            parser.exit(2, f"configuration error: {error}\n")

        from accelerometer_pipeline.evaluation import run_validation

        started_at = datetime.now().astimezone()
        run_id = started_at.strftime("%Y%m%d_%H%M%S_%f")
        backend_suffix = "_".join(pipeline.evaluation.classifier_backends)
        run_dir = arguments.output_dir / f"{run_id}_{backend_suffix}"
        progress_path = run_dir / "validation_progress.log"
        metadata_path = run_dir / "run_metadata.json"
        run_dir.mkdir(parents=True, exist_ok=False)
        metadata: dict[str, object] = {
            "run_id": run_id,
            "status": "running",
            "started_at": started_at.isoformat(timespec="seconds"),
            "input_dir": str(arguments.input_dir),
            "output_dir": str(run_dir),
            "pipeline_config": str(arguments.pipeline_config),
            "pipeline_config_sha256": hashlib.sha256(
                arguments.pipeline_config.read_bytes()
            ).hexdigest(),
            "estimator_backend": pipeline.estimator.backend,
            "classifier_backends": pipeline.evaluation.classifier_backends,
            "random_seed": pipeline.estimator.random_seed,
            "class_weight": pipeline.estimator.class_weight,
            "n_estimators": pipeline.estimator.n_estimators,
            "training_progress_interval_trees": pipeline.estimator.training_progress_interval_trees,
            "model_selection": pipeline.evaluation.model_selection,
            "mlp_settings": {
                "hidden_layer_size": pipeline.estimator.mlp_hidden_layer_size,
                "max_iter": pipeline.estimator.mlp_max_iter,
                "validation_fraction": pipeline.estimator.mlp_validation_fraction,
                "tol": pipeline.estimator.mlp_tol,
                "n_iter_no_change": pipeline.estimator.mlp_n_iter_no_change,
                "activation": "relu",
                "solver": "adam",
                "early_stopping_metric": "validation_accuracy",
            },
        }

        def write_metadata() -> None:
            metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

        write_metadata()
        progress_callback = (
            _create_progress_logger(progress_path)
            if pipeline.evaluation.progress_log_enabled
            else None
        )
        try:
            reports = run_validation(
                arguments.input_dir,
                run_dir,
                pipeline,
                progress=progress_callback,
            )
        except Exception as error:
            metadata.update(
                {
                    "status": "failed",
                    "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
            write_metadata()
            if progress_callback is not None:
                progress_callback(f"Validation run failed: {type(error).__name__}: {error}")
            raise
        folds = reports["fold_metrics"]
        scored_blocks = reports["simulated_gap_selection"]["selection_status"].eq("scored").sum()
        metadata.update(
            {
                "status": "complete",
                "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "participants": int(folds["participant_id"].nunique()),
                "model_fold_rows": len(folds),
                "simulated_gap_blocks": int(scored_blocks),
            }
        )
        write_metadata()
        print(
            json.dumps(
                {
                    "status": "complete",
                    "run_id": run_id,
                    "participants": int(folds["participant_id"].nunique()),
                    "model_fold_rows": len(folds),
                    "simulated_gap_blocks": int(scored_blocks),
                    "classifier_backends": pipeline.evaluation.classifier_backends,
                    "output_dir": str(run_dir),
                    "progress_log": str(progress_path) if progress_callback else None,
                },
                indent=2,
            )
        )
        return 0

    if arguments.command == "export-activity-days":
        try:
            pipeline = load_pipeline_config(arguments.pipeline_config)
        except ConfigError as error:
            parser.exit(2, f"configuration error: {error}\n")

        from accelerometer_pipeline.serialization import run_activity_day_export

        started_at = datetime.now().astimezone()
        run_id = started_at.strftime("%Y%m%d_%H%M%S_%f")
        estimator_backend = pipeline.estimator.backend
        run_suffix = (
            f"{pipeline.estimator.n_estimators}trees"
            if estimator_backend == "random_forest"
            else estimator_backend
        )
        run_dir = arguments.output_dir / f"{run_id}_{run_suffix}"
        progress_path = run_dir / "export_progress.log"
        metadata_path = run_dir / "run_metadata.json"
        run_dir.mkdir(parents=True, exist_ok=False)
        metadata: dict[str, object] = {
            "run_id": run_id,
            "status": "running",
            "started_at": started_at.isoformat(timespec="seconds"),
            "input_dir": str(arguments.input_dir),
            "output_dir": str(run_dir),
            "pipeline_config": str(arguments.pipeline_config),
            "pipeline_config_sha256": hashlib.sha256(
                arguments.pipeline_config.read_bytes()
            ).hexdigest(),
            "estimator_backend": estimator_backend,
            "random_seed": pipeline.estimator.random_seed,
            "class_weight": pipeline.estimator.class_weight,
        }
        if estimator_backend == "random_forest":
            metadata.update(
                {
                    "n_estimators": pipeline.estimator.n_estimators,
                    "training_progress_interval_trees": (
                        pipeline.estimator.training_progress_interval_trees
                    ),
                }
            )
        elif estimator_backend == "mlp":
            metadata["mlp_settings"] = {
                "hidden_layer_size": pipeline.estimator.mlp_hidden_layer_size,
                "max_iter": pipeline.estimator.mlp_max_iter,
                "validation_fraction": pipeline.estimator.mlp_validation_fraction,
                "tol": pipeline.estimator.mlp_tol,
                "n_iter_no_change": pipeline.estimator.mlp_n_iter_no_change,
                "activation": "relu",
                "solver": "adam",
                "early_stopping_metric": "validation_accuracy",
            }

        def write_metadata() -> None:
            metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")

        write_metadata()
        progress_callback = _create_progress_logger(progress_path, "Activity-day export started")
        try:
            result = run_activity_day_export(
                arguments.input_dir,
                run_dir / "activity_days",
                pipeline,
                run_id=run_id,
                config_sha256=str(metadata["pipeline_config_sha256"]),
                progress=progress_callback,
            )
        except Exception as error:
            metadata.update(
                {
                    "status": "failed",
                    "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            )
            write_metadata()
            progress_callback(f"Activity-day export failed: {type(error).__name__}: {error}")
            raise

        metadata.update(
            {
                "status": "complete",
                "finished_at": datetime.now().astimezone().isoformat(timespec="seconds"),
                "participants": result["participants"],
                "documents": result["documents"],
                "estimator": result["estimator"],
                "estimator_training": result["estimator_training"],
            }
        )
        write_metadata()
        print(
            json.dumps(
                {
                    "status": "complete",
                    "run_id": run_id,
                    "participants": result["participants"],
                    "documents": result["documents"],
                    "output_dir": str(run_dir),
                    "progress_log": str(progress_path),
                },
                indent=2,
            )
        )
        return 0

    parser.error(f"unsupported command: {arguments.command}")
    return 2
