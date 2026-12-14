# Accelerometer Feedback Prototype

This is an app developed as a pre-interview task for a position at Monash University. It is a digital tool designed to provide feedback to users wearing wrist accelerometers about their physical activity during the day. The dataset is public and provided by Monash University.

There are 3 parts to the software:
1. A data pre-processing pipeline that ingests and cleans the raw accelerometer measurements from Parquet files.
2. A classifier component that detects various activity states from the measurements including non-wear, sleep detection, and activity-level detection (sedentary, moderate-to-vigorous, etc) and prepares a user JSON file for the user's day. Two classifiers were developed and tested: a small random forest classifier and a neural network classifier. The results of the classifier validation are also provided in the repository. The architecture allows swapping between classifiers using a config.
3. A GUI app that displays the activity metrics to the user and has a chatbot to answer simple questions about the day.

A video demonstration of the GUI app can be found here: https://drive.google.com/file/d/1kZeAmhQXyJxkF3DTyt3NcVRLLh15bjxe/view?usp=sharing

The interview process allowed for 8 hours to complete this task with the assistance of AI coding agents. Github copilot was used.

## Prerequisites

- Windows 10/11
- Python 3.11 or newer (the project has been audited with Python 3.14)
- Internet access for the initial Python/model downloads
- Ollama for local chatbot inference; no paid API or API key is used
- The authorized task dataset placed locally under `Data/` as `P001.parquet` through `P010.parquet`

The data owner confirms these public research data may be used for the task. At the user's request, the Parquet files are included in the private reviewer snapshot so reviewers can rerun the pipeline. Keep that repository private until the recruitment process is complete. The task-provided root `README-task.md`, recruitment documents, and source paper PDF are excluded.

## Quick Start: Parquet to App

Run these steps from the project root in PowerShell. The pipeline expects all ten participant files, named `P001.parquet` through `P010.parquet`, in `Data/`.

1. Create and activate the environment, then install the project:

	```powershell
	py -3.14 -m venv .venv
	.\.venv\Scripts\Activate.ps1
	python -m pip install --upgrade pip
	python -m pip install -e ".[dev]"
	```

2. Validate the pipeline and app configuration:

	```powershell
	accelerometer-pipeline validate-config --pipeline-config configs/pipeline.yaml --app-config configs/app.yaml
	```

3. Optionally audit the input Parquet files before processing:

	```powershell
	accelerometer-pipeline audit-data --input-dir Data --output-csv reports/data_availability_by_participant.csv --trace-plot reports/signal_trace_review.png --pipeline-config configs/pipeline.yaml
	```

4. Export the activity-day JSON files:

	```powershell
	accelerometer-pipeline export-activity-days --input-dir Data --output-dir outputs/activity_day_runs --pipeline-config configs/pipeline.yaml
	```

	The command processes participants sequentially and creates a timestamped run folder under `outputs/activity_day_runs/`. App-ready files are in `activity_days/participants/Pxxx/` within that run folder. Use a file named `*_calendar_day_*.json`; the UI does not accept trailing-24-hour JSON.

5. Start the app and upload one calendar-day JSON file from the new run:

	```powershell
	streamlit run src/accelerometer_app/ui.py
	```

	Open the local URL printed by Streamlit, select the JSON file from the export run, and the participant metrics and timeline will load. Parquet files stay in the pipeline input directory; do not upload them to the app.

## Environment Setup

From the project root in PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

If PowerShell blocks activation, invoke the environment interpreter directly as `.\.venv\Scripts\python.exe` and its installed commands under `.\.venv\Scripts\`.

## Configuration Check

Validate both YAML files before processing:

```powershell
accelerometer-pipeline validate-config --pipeline-config configs/pipeline.yaml --app-config configs/app.yaml
```

The command should exit non-zero with a field-specific message for missing, invalid, or unknown configuration values. Current configuration contains the audited 100 Hz/device settings, 10-second epochs, 50% label purity, SD_VM paper settings, and local Ollama/window settings.

## Input Audit

Audit participant files one at a time without sorting or modifying their source rows:

```powershell
accelerometer-pipeline audit-data --input-dir Data --output-csv reports/data_availability_by_participant.csv --trace-plot reports/signal_trace_review.png --pipeline-config configs/pipeline.yaml
```

The CSV reports schema, cadence and timestamp issues, finite/range/clipping counts, expected versus observed sample counts, reference-label support, missing-label share, and unlabeled-gap length/time-of-day summaries. QC findings are flagged, not silently excluded. A local signal plot shows representative sleep-labeled intervals for P004/P006/P009 and overlays reference-label periods.

## Non-Wear Sensitivity

Run the configured SD_VM parameter grid one participant at a time:

```powershell
accelerometer-pipeline nonwear-sensitivity --input-dir Data --output-csv reports/nonwear_sensitivity_by_participant.csv --pipeline-config configs/pipeline.yaml
```

The report compares the configured VM-SD thresholds and consecutive durations. Results are sensitivity summaries, not wear/non-wear accuracy; the supplied labels are not wear-status ground truth. VM-SD algorithm taken from paper: "Non-wear or sleep? Evaluation of five non-wear detection algorithms for raw accelerometer data" by Matthew Ahmadi et al (2019).
Paper-setting findings are summarized in `reports/nonwear_sensitivity_summary.md`.

## Validation

Run the participant-held-out evaluation and reports sequentially:

```powershell
accelerometer-pipeline evaluate-validation --input-dir Data --output-dir reports/validation_runs --pipeline-config configs/pipeline.yaml
```

Each invocation creates a timestamped run folder with its own `run_metadata.json` and progress log. Validation uses outer leave-one-participant-out folds. `evaluation.classifier_backends` selects the learned classifiers: it defaults to `[random_forest]` to limit runtime; set it to `[random_forest, mlp]` for a direct comparison on the same folds. The majority and ENMO-signal baselines remain in either case. The MLP has one 50-neuron ReLU hidden layer and uses Adam. A stratified 10% inner validation split from the nine outer-training participants controls early stopping; imputation, scaling, and class-balanced weights are fitted on the other 90% only. Training is capped at 250 epochs, and the early-stopped model is evaluated as-is without a second refit. There is no parameter grid search. Follow progress live in PowerShell with `Get-Content <run-folder>\validation_progress.log -Wait -Tail 20`. Tree progress is controlled by `estimator.training_progress_interval_trees`; set it to `0` to disable per-batch tree messages. Reports include confusion matrices, accuracy, per-class sensitivity/specificity, detailed precision/F1/balanced accuracy, equal-participant and pooled summaries, simulated contiguous-gap errors for configured classifiers, sleep episode comparisons, and MET boundary checks. Simulated-gap errors and non-wear results are validation/sensitivity summaries, not personal uncertainty intervals or wear-detection accuracy.

## Activity-Day JSON

Window metrics are available through `accelerometer_pipeline.metrics.aggregate_activity_window`, and `accelerometer_pipeline.serialization.export_activity_day` validates each document against `schemas/activity_day.schema.json` before and after writing. Both `calendar_day` and `trailing_24_hours` use actual epoch/window overlap. Outputs retain source-separated minutes, status availability, category-implied MET bounds, sleep episodes, and run/config/model identity; raw samples and prediction-coverage fields are excluded.

## Pipeline and App

`validate-config`, `audit-data`, `nonwear-sensitivity`, `evaluate-validation`, and `export-activity-days` are runnable. Epoch aggregation and activity-day JSON metrics/export are available through `accelerometer_pipeline.features`, `accelerometer_pipeline.metrics`, and `accelerometer_pipeline.serialization`. A completed 10-participant JSON export is under `outputs/activity_day_runs/20261107_152630_587774_10trees/`. The Streamlit UI accepts one schema-validated calendar-day JSON file at a time. It shows participant/date, a source-separated activity table with Duration or category-implied MET-hour bounds, and an interactive time-of-day timeline. The existing Ollama/local deterministic chat remains below the main widgets; data availability and sleep/bout panels are omitted from this UI. Trailing-24-hour JSON is not displayed by this UI. Start it with:

```powershell
streamlit run src/accelerometer_app/ui.py
```

For local chat inference, install Ollama and pull the configured model with `ollama pull qwen3:4b`. No hosted API or key is used. Select one calendar-day JSON file from the completed export run in the app; do not upload Parquet samples or expose them through a public server.

Generate activity-day JSON sequentially from the authorized Parquet files with:

```powershell
accelerometer-pipeline export-activity-days --input-dir Data --output-dir outputs/activity_day_runs --pipeline-config configs/pipeline.yaml
```

The private snapshot includes 31 generated activity-day JSON files for all ten participants, plus run metadata, in `outputs/activity_day_runs/20261107_152630_587774_10trees/`. Upload one `*_calendar_day_*.json` file from its `activity_days/participants/` folders. The `*_trailing_24_hours_*.json` exports remain available for other uses but are not accepted by this UI. Model estimates and SD_VM non-wear candidates are not ground truth.

Run the command above to regenerate the files from the included Parquet data. Each new export gets a unique directory with `run_metadata.json` and `export_progress.log`; new outputs remain local and ignored by Git unless explicitly added.

## Local Chatbot

Install Ollama for Windows, then download the pinned model once:

```powershell
ollama pull qwen3:4b
ollama list
```

The app checks that Ollama is running and the model is available. If not, supported metric questions use a deterministic JSON-backed fallback; unsupported or insufficient-data questions receive a limitation response. Activity values are calculated in Python, not generated by the model.

## Tests and Validation Outputs

Run tests from the project root:

```powershell
python -m pytest
```

Validation tables/figures and methods/caveats are delivered under `reports/`. App screenshots or an optional screen recording of at most two minutes are placed under `artifacts/demo/`.
