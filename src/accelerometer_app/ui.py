"""Single-screen activity feedback UI backed only by validated JSON documents."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from accelerometer_app.chat import ChatService
from accelerometer_app.chat.providers import OllamaProvider, RuleBasedProvider
from accelerometer_app.data_loader import ActivityDayFile, load_activity_documents, window_option_label
from accelerometer_pipeline.config import ConfigError, load_app_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ACTIVITY_LABELS = (
    ("sleep", "Sleep"),
    ("sedentary", "Sedentary"),
    ("light", "Light"),
    ("moderate_vigorous", "Moderate-to-vigorous"),
)
SOURCE_LABELS = (
    ("reference_labeled", "reference_labeled_minutes", "Reference-labeled"),
    ("estimated_unlabeled", "estimated_unlabeled_minutes", "Estimated unlabeled"),
    ("combined_daily_estimate", "combined_daily_estimate_minutes", "Combined estimate"),
)
AVAILABILITY_LABELS = (
    ("recorded", "Recorded"),
    ("sensor_valid", "Sensor-valid"),
    ("reference_labeled", "Reference-labeled"),
    ("valid_unlabeled", "Valid unlabeled"),
    ("estimated_unlabeled", "Estimated unlabeled"),
    ("invalid_or_gap", "Invalid / gap"),
    ("nonwear_candidate", "Non-wear candidate"),
    ("nonwear_or_sleep_ambiguous", "Sleep / non-wear ambiguous"),
)


def _format_minutes(value: object) -> str:
    try:
        return f"{float(value):.1f} min"
    except (TypeError, ValueError):
        return "Unavailable"


def _load_system_prompt() -> str:
    prompt_path = PROJECT_ROOT / "configs" / "activity_feedback_system.txt"
    try:
        return prompt_path.read_text(encoding="utf-8")
    except OSError:
        return "Use only the supplied activity metrics. Do not invent values or give medical advice."


def _make_chat_service(app_config: Any) -> ChatService:
    fallback = RuleBasedProvider()
    if app_config.llm.provider == "rule_based":
        return ChatService(fallback, fallback)
    provider = OllamaProvider(app_config.llm, _load_system_prompt())
    return ChatService(provider, fallback)


def _select_document(documents: list[ActivityDayFile], app_config: Any) -> ActivityDayFile | None:
    participant_ids = sorted({item.document["participant_id"] for item in documents})
    if not participant_ids:
        return None

    selector_columns = st.columns([1, 1, 2])
    with selector_columns[0]:
        participant_id = st.selectbox("Participant", participant_ids)

    participant_documents = [
        item for item in documents if item.document["participant_id"] == participant_id
    ]
    available_modes = [
        mode
        for mode in app_config.app.allowed_window_modes
        if any(item.document["window"]["mode"] == mode for item in participant_documents)
    ]
    if not available_modes:
        st.warning("No saved windows are available for this participant.")
        return None
    mode_default = (
        app_config.app.default_window_mode
        if app_config.app.default_window_mode in available_modes
        else available_modes[0]
    )
    with selector_columns[1]:
        mode = st.radio(
            "Window mode",
            available_modes,
            index=available_modes.index(mode_default),
            horizontal=True,
            format_func=lambda value: "Calendar day" if value == "calendar_day" else "Trailing 24 hours",
        )

    mode_documents = [
        item for item in participant_documents if item.document["window"]["mode"] == mode
    ]
    with selector_columns[2]:
        selected_index = st.selectbox(
            "Saved window",
            range(len(mode_documents)),
            format_func=lambda index: window_option_label(mode_documents[index]),
        )
    return mode_documents[selected_index]


def _render_metrics(document: dict[str, Any]) -> None:
    st.subheader("Activity minutes")
    columns = st.columns(3)
    for column, (source_key, minutes_key, source_label) in zip(columns, SOURCE_LABELS):
        with column:
            st.markdown(f"**{source_label}**")
            source = document[minutes_key]
            for activity_key, activity_label in ACTIVITY_LABELS:
                st.metric(activity_label, _format_minutes(source[activity_key]))
            if source_key == "reference_labeled":
                st.caption("Observed reference labels; mixed epochs are apportioned by sample share.")
            elif source_key == "estimated_unlabeled":
                st.caption("Model estimates for eligible unlabeled sensor-valid time only.")
            else:
                st.caption("Reference plus estimated time; not observed ground truth.")


def _render_availability(document: dict[str, Any]) -> None:
    st.subheader("Data availability")
    availability = document["data_availability_minutes"]
    columns = st.columns(4)
    for index, (key, label) in enumerate(AVAILABILITY_LABELS):
        with columns[index % 4]:
            st.metric(label, _format_minutes(availability[key]))
    st.caption(
        "Recorded = sensor-valid + invalid/gap; sensor-valid = reference-labeled + valid-unlabeled; "
        "valid-unlabeled = estimated + non-wear candidate + ambiguous."
    )


def _render_met(document: dict[str, Any]) -> None:
    st.subheader("Category-implied MET-minute bounds")
    rows = []
    labels = {
        "sedentary": "Sedentary (<1.5 MET)",
        "light": "Light (1.5 to <3 MET)",
        "moderate_vigorous": "Moderate-to-vigorous (>=3 MET)",
    }
    for category, label in labels.items():
        row: dict[str, str] = {"Category": label}
        for source_key, _, source_label in SOURCE_LABELS:
            bounds = document["met_minute_summaries"][source_key]["categories"][category]
            lower = float(bounds["met_minutes_lower"])
            upper = bounds["met_minutes_upper_exclusive"]
            upper_text = "no finite upper bound" if upper is None else f"<{float(upper):.1f}"
            row[source_label] = f">={lower:.1f}, {upper_text} MET-min"
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    st.caption("These are category-implied bounds, not measured continuous MET values or calories.")


def _render_episodes(document: dict[str, Any]) -> None:
    st.subheader("Sleep episodes")
    episodes = document["sleep_episodes"]
    if episodes:
        st.dataframe(pd.DataFrame(episodes), hide_index=True, use_container_width=True)
    else:
        st.caption("No sleep episodes are recorded in this window.")
    bouts = document["sedentary_bouts"]
    with st.expander(f"Sedentary bouts ({len(bouts)})"):
        if bouts:
            st.dataframe(pd.DataFrame(bouts), hide_index=True, use_container_width=True)
        else:
            st.caption("No sedentary bouts are recorded in this window.")


def _render_chat(document: dict[str, Any], app_config: Any) -> None:
    st.subheader("Ask about this window")
    service = _make_chat_service(app_config)
    health = service.health_check()
    if health.available:
        if health.provider == "ollama":
            st.caption(f"Local Ollama ready: {health.model}")
        else:
            st.caption("Deterministic local responder ready.")
    else:
        st.caption("Ollama unavailable; deterministic local answers remain available.")

    window = document["window"]
    chat_key = (
        f"chat_{document['metadata']['run_id']}_{document['participant_id']}_"
        f"{window['mode']}_{window['start_local']}_{window['end_local']}"
    )
    active_key = st.session_state.get("active_chat_key")
    if active_key != chat_key:
        st.session_state["active_chat_key"] = chat_key
        st.session_state["chat_messages"] = []

    for message in st.session_state.get("chat_messages", []):
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message["role"] == "assistant" and message.get("source"):
                st.caption(message["source"])

    question = st.chat_input("Ask about sleep, activity, MET bounds, or data availability")
    if question:
        reply = service.respond(question, document)
        messages = st.session_state.setdefault("chat_messages", [])
        messages.extend(
            [
                {"role": "user", "content": question},
                {
                    "role": "assistant",
                    "content": reply.text,
                    "source": "Deterministic fallback" if reply.used_fallback else "Local Ollama",
                },
            ]
        )
        st.session_state["chat_messages"] = messages[-20:]
        st.rerun()


def main() -> None:
    st.set_page_config(page_title="Activity Feedback", layout="wide")
    st.title("Activity Feedback")
    st.caption("Research prototype · participant-local time · point estimates with explicit data availability")

    try:
        app_config = load_app_config(PROJECT_ROOT / "configs" / "app.yaml")
    except ConfigError as error:
        st.error(f"App configuration error: {error}")
        st.stop()

    uploaded_files = st.file_uploader(
        "Load validated activity-day JSON files",
        type=["json"],
        accept_multiple_files=True,
    )
    if not uploaded_files:
        st.info("Upload one or more files exported with the activity-day JSON schema to view their metrics.")
        st.stop()

    documents, issues = load_activity_documents(
        [(uploaded.name, uploaded.getvalue()) for uploaded in uploaded_files]
    )
    for issue in issues:
        st.warning(issue)
    if not documents:
        st.error("No valid activity-day documents were loaded.")
        st.stop()

    selected_file = _select_document(documents, app_config)
    if selected_file is None:
        st.stop()
    document = selected_file.document
    window = document["window"]
    if window["partial_window"]:
        st.warning("This selected window is partial. Metrics use only recorded overlap; no duration is extrapolated.")
    st.caption(
        f"{window['start_local']} to {window['end_local']} · "
        f"run {document['metadata']['run_id']} · "
        f"{document['metadata']['model']['model']}"
    )

    _render_metrics(document)
    st.divider()
    _render_availability(document)
    st.divider()
    _render_met(document)
    st.divider()
    _render_episodes(document)
    st.divider()
    _render_chat(document, app_config)


if __name__ == "__main__":
    main()