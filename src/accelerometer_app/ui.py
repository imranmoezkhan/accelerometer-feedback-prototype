"""Single-screen activity feedback UI backed only by validated JSON documents."""

from __future__ import annotations

from hashlib import sha256
from datetime import datetime, timedelta
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from accelerometer_app.chat import ChatService
from accelerometer_app.chat.providers import OllamaProvider, RuleBasedProvider
from accelerometer_app.data_loader import load_activity_documents
from accelerometer_pipeline.config import ConfigError, load_app_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TABLE_ACTIVITY_KEYS = ("sleep", "sedentary", "light", "moderate_vigorous")
TABLE_ACTIVITY_LABELS = {
    "sleep": "sleep",
    "sedentary": "sedentary",
    "light": "light",
    "moderate_vigorous": "moderate-vigorous",
}
TIMELINE_ACTIVITY_LABELS = {
    "sleep": "sleep",
    "sedentary": "sedentary",
    "light": "light",
    "moderate_vigorous": "moderate-to-vigorous",
}
TIMELINE_CATEGORIES = (
    "sleep",
    "sedentary",
    "light",
    "moderate-to-vigorous",
    "unlabelled",
    "non-wear",
)
TIMELINE_COLORS = {
    "sleep": "#7F789C",
    "sedentary": "#39847D",
    "light": "#8DAF45",
    "moderate-to-vigorous": "#D58642",
    "unlabelled": "#AEB5B5",
    "non-wear": "#596166",
}


def _rounded_hours(minutes: float) -> Decimal:
    return (Decimal(str(minutes)) / Decimal("60")).quantize(
        Decimal("0.1"), rounding=ROUND_HALF_UP
    )


def _format_hours(minutes: float) -> str:
    return f"{_rounded_hours(minutes):.1f} h"


def _met_hour_bounds(bounds: dict[str, Any]) -> tuple[Decimal, Decimal | None]:
    lower = _rounded_hours(float(bounds["met_minutes_lower"]))
    upper = bounds["met_minutes_upper_exclusive"]
    if upper is None:
        return lower, None
    return lower, _rounded_hours(float(upper))


def _format_met_hour_value(value: Decimal) -> str:
    return "0" if value == 0 else f"{value:.1f}"


def _format_met_hour_values(
    lower: Decimal | None,
    upper: Decimal | None,
) -> str:
    if lower is None and upper is not None:
        return f"<{_format_met_hour_value(upper)} MET-h"
    if lower is not None and upper is None:
        return f">{_format_met_hour_value(lower)} MET-h"
    if lower is None or upper is None:
        return "N/A"
    return f"{_format_met_hour_value(lower)}-{_format_met_hour_value(upper)} MET-h"


def _format_met_bounds(bounds: dict[str, Any]) -> str:
    return _format_met_hour_values(*_met_hour_bounds(bounds))


def _add_met_bounds(left: dict[str, Any], right: dict[str, Any]) -> str:
    left_lower, left_upper = _met_hour_bounds(left)
    right_lower, right_upper = _met_hour_bounds(right)
    lower = None if left_lower is None or right_lower is None else left_lower + right_lower
    upper = None if left_upper is None or right_upper is None else left_upper + right_upper
    return _format_met_hour_values(lower, upper)


def _activity_metric_rows(document: dict[str, Any], mode: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    value_column = "Duration" if mode == "Duration" else "Mobile Equivalent of Task"
    if mode == "Duration":
        reference = document["reference_labeled_minutes"]
        estimated = document["estimated_unlabeled_minutes"]
        for key in TABLE_ACTIVITY_KEYS:
            reference_value = float(reference[key])
            estimated_value = float(estimated[key])
            reference_hours = _rounded_hours(reference_value)
            estimated_hours = _rounded_hours(estimated_value)
            rows.append(
                {
                    "Activity": TABLE_ACTIVITY_LABELS[key],
                    value_column: _format_hours(reference_value),
                    "Estimated*": _format_hours(estimated_value),
                    "Total": f"{reference_hours + estimated_hours:.1f} h",
                }
            )
        return rows

    summaries = document["met_minute_summaries"]
    for key in TABLE_ACTIVITY_KEYS:
        if key == "sleep":
            rows.append(
                {
                    "Activity": TABLE_ACTIVITY_LABELS[key],
                    value_column: "N/A",
                    "Estimated*": "N/A",
                    "Total": "N/A",
                }
            )
            continue
        reference = summaries["reference_labeled"]["categories"][key]
        estimated = summaries["estimated_unlabeled"]["categories"][key]
        rows.append(
            {
                "Activity": TABLE_ACTIVITY_LABELS[key],
                value_column: _format_met_bounds(reference),
                "Estimated*": _format_met_bounds(estimated),
                "Total": _add_met_bounds(reference, estimated),
            }
        )
    return rows


def _unlabelled_hours_caption(document: dict[str, Any]) -> str:
    hours = _format_hours(
        float(document["data_availability_minutes"]["valid_unlabeled"])
    ).removesuffix(" h")
    return f"* Estimated from {hours} hours of unlabelled data"


def _local_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value).replace(tzinfo=None)


def _timeline_spans(
    document: dict[str, Any],
    *,
    estimated_activity: bool,
    estimated_nonwear: bool,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for epoch in document["epoch_summaries"]:
        status = epoch["status"]
        if status in {"invalid_or_gap", "nonwear_or_sleep_ambiguous"}:
            continue

        source: str
        if status == "reference_labeled":
            category = TIMELINE_ACTIVITY_LABELS.get(epoch["reference_label"])
            source = "Reference-labeled"
            if category is None:
                category = "unlabelled"
                source = "Unlabelled"
        elif status == "estimated_unlabeled":
            estimated_category = TIMELINE_ACTIVITY_LABELS.get(epoch["estimated_state"])
            if estimated_activity and estimated_category is not None:
                category = estimated_category
                source = "Estimated activity"
            else:
                category = "unlabelled"
                source = "Unlabelled"
        elif status == "nonwear_candidate":
            if estimated_nonwear:
                category = "non-wear"
                source = "SD_VM non-wear candidate"
            else:
                category = "unlabelled"
                source = "SD_VM non-wear candidate"
        else:
            continue

        start = _local_datetime(epoch["epoch_start_local"])
        end = _local_datetime(epoch["epoch_end_local"])
        candidates.append(
            {
                "category": category,
                "source": source,
                "start_local": start,
                "end_local": end,
                "duration_minutes": (end - start).total_seconds() / 60.0,
            }
        )

    spans: list[dict[str, Any]] = []
    for candidate in sorted(candidates, key=lambda span: span["start_local"]):
        if (
            spans
            and spans[-1]["category"] == candidate["category"]
            and spans[-1]["source"] == candidate["source"]
            and spans[-1]["end_local"] == candidate["start_local"]
        ):
            spans[-1]["end_local"] = candidate["end_local"]
            spans[-1]["duration_minutes"] += candidate["duration_minutes"]
        else:
            spans.append(candidate)
    return spans


def _format_interval_duration(minutes: float) -> str:
    seconds = round(minutes * 60.0)
    hours, seconds = divmod(seconds, 3600)
    whole_minutes, seconds = divmod(seconds, 60)
    parts = []
    if hours:
        parts.append(f"{hours} h")
    if whole_minutes:
        parts.append(f"{whole_minutes} min")
    if seconds or not parts:
        parts.append(f"{seconds} s")
    return " ".join(parts)


def _timeline_chart(
    spans: list[dict[str, Any]],
    selected_date: str,
    time_format: str,
    *,
    include_nonwear: bool,
    document_identity: str | None = None,
) -> go.Figure:

    categories = list(TIMELINE_CATEGORIES[:4])
    if any(span["category"] == "unlabelled" for span in spans):
        categories.append("unlabelled")
    if include_nonwear:
        categories.append("non-wear")

    day_start = datetime.fromisoformat(f"{selected_date}T00:00:00")
    day_end = day_start + timedelta(days=1)
    tick_values = [day_start.replace(hour=hour) for hour in range(0, 24, 2)]
    tick_values.append(day_start.replace(hour=23, minute=59))
    tick_format = "%H:%M" if time_format == "24-hour" else "%I:%M %p"
    tick_text = [value.strftime(tick_format).lstrip("0") if time_format == "12-hour" else value.strftime(tick_format) for value in tick_values]

    colors = [
        "#70797C" if span["source"] == "SD_VM non-wear candidate" and span["category"] == "unlabelled"
        else TIMELINE_COLORS[span["category"]]
        for span in spans
    ]
    pattern_shapes = ["/" if span["source"] == "Estimated activity" else "" for span in spans]
    pattern_foregrounds = [
        "#111111" if span["source"] == "Estimated activity" else color
        for span, color in zip(spans, colors)
    ]
    durations_ms = [
        (span["end_local"] - span["start_local"]).total_seconds() * 1000.0
        for span in spans
    ]
    customdata = [
        [
            span["source"],
            span["start_local"].strftime("%H:%M:%S"),
            span["end_local"].strftime("%H:%M:%S"),
            _format_interval_duration(float(span["duration_minutes"])),
        ]
        for span in spans
    ]

    figure = go.Figure()
    figure.add_trace(
        go.Bar(
            x=durations_ms,
            base=[span["start_local"] for span in spans],
            y=[span["category"] for span in spans],
            orientation="h",
            width=0.68,
            name="Activity intervals",
            marker={
                "color": colors,
                "line": {"color": "rgba(0,0,0,0)", "width": 0},
                "pattern": {
                    "shape": pattern_shapes,
                    "fillmode": "overlay",
                    "bgcolor": colors,
                    "fgcolor": pattern_foregrounds,
                    "size": 7,
                    "solidity": 0.18,
                },
            },
            customdata=customdata,
            hovertemplate=(
                "Activity: %{y}<br>Source: %{customdata[0]}<br>"
                "Start: %{customdata[1]}<br>End: %{customdata[2]}<br>"
                "Duration: %{customdata[3]}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=300,
        margin={"l": 145, "r": 12, "t": 8, "b": 60},
        showlegend=False,
        barmode="overlay",
        bargap=0.32,
        hovermode="closest",
        xaxis={
            "type": "date",
            "range": [day_start, day_end],
            "tickmode": "array",
            "tickvals": tick_values,
            "ticktext": tick_text,
            "tickangle": -30,
            "title": None,
            "showgrid": True,
            "gridcolor": "#E3E7E6",
            "zeroline": False,
            "fixedrange": True,
        },
        yaxis={
            "type": "category",
            "categoryorder": "array",
            "categoryarray": categories,
            "title": None,
            "fixedrange": True,
        },
        uirevision=document_identity or selected_date,
    )
    return figure


def _render_activity_table(document: dict[str, Any]) -> None:
    title_column, selector_column = st.columns([3, 1])
    with title_column:
        st.subheader("Participant activity metrics")
    with selector_column:
        mode = st.selectbox(
            "Activity metric",
            ("Duration", "MET"),
            label_visibility="collapsed",
            key="activity_metric_mode",
        )
    value_column = "Duration" if mode == "Duration" else "Mobile Equivalent of Task"
    st.dataframe(
        pd.DataFrame(_activity_metric_rows(document, mode)),
        hide_index=True,
        width="stretch",
        column_config={
            "Activity": st.column_config.TextColumn("Activity", width="medium"),
            value_column: st.column_config.TextColumn(
                value_column,
                width="large" if mode == "MET" else "medium",
            ),
            "Estimated*": st.column_config.TextColumn("Estimated*", width="medium"),
            "Total": st.column_config.TextColumn("Total", width="medium"),
        },
    )
    st.caption(_unlabelled_hours_caption(document))


def _render_timeline(
    document: dict[str, Any],
    selected_date: str,
    document_identity: str,
) -> None:
    graph_column, controls_column = st.columns([6, 1])
    with controls_column:
        estimated_activity = st.checkbox(
            "estimated activity", value=False, key="estimated_activity"
        )
        estimated_nonwear = st.checkbox(
            "estimated non-wear", value=False, key="estimated_nonwear"
        )
    with graph_column:
        chart_placeholder = st.empty()
        time_format = st.segmented_control(
            "Time format",
            options=("24-hour", "12-hour"),
            default="24-hour",
            key="timeline_time_format",
        )
        spans = _timeline_spans(
            document,
            estimated_activity=estimated_activity,
            estimated_nonwear=estimated_nonwear,
        )
        chart = _timeline_chart(
            spans,
            selected_date,
            time_format or "24-hour",
            include_nonwear=estimated_nonwear,
            document_identity=document_identity,
        )
        chart_placeholder.plotly_chart(
            chart,
            width="stretch",
            config={"displayModeBar": False},
            key=f"activity_timeline_{document_identity[:16]}",
        )
    st.caption(
        "Estimated activity bars use diagonal hatching; reference labels are solid. Non-wear bars are SD_VM candidates, not confirmed labels."
    )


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

    uploaded_file = st.file_uploader(
        "Choose a calendar-day activity JSON file",
        type=["json"],
    )
    if uploaded_file is None:
        st.info("Select one calendar-day JSON file to view its metrics and timeline.")
        st.stop()

    uploaded_contents = uploaded_file.getvalue()
    document_identity = sha256(uploaded_contents).hexdigest()
    documents, issues = load_activity_documents([(uploaded_file.name, uploaded_contents)])
    for issue in issues:
        st.error(issue)
    if not documents:
        st.stop()

    document = documents[0].document
    window = document["window"]
    if window["mode"] != "calendar_day":
        st.error("This screen accepts calendar-day JSON only. Select an export with window.mode set to calendar_day.")
        st.stop()

    if st.session_state.get("timeline_document_identity") != document_identity:
        st.session_state["estimated_activity"] = False
        st.session_state["estimated_nonwear"] = False
        st.session_state["timeline_document_identity"] = document_identity

    selected_date = window.get("selected_date") or window["start_local"][:10]
    heading_columns = st.columns([1, 1])
    with heading_columns[0]:
        st.subheader(f"Participant: {document['participant_id']}")
    with heading_columns[1]:
        st.subheader(f"Date: {selected_date}")
    if window["partial_window"]:
        st.warning("This selected window is partial. Metrics use only recorded overlap; no duration is extrapolated.")
    st.caption(
        f"{window['start_local']} to {window['end_local']} · "
        f"run {document['metadata']['run_id']} · "
        f"{document['metadata']['model']['model']}"
    )

    _render_activity_table(document)
    st.divider()
    _render_timeline(document, selected_date, document_identity)
    st.divider()
    _render_chat(document, app_config)


if __name__ == "__main__":
    main()