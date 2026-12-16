"""
app.py — VF Analyst Clinical Dashboard  v3.0
==============================================
UX/UI Refinement pass:
  - Top-of-page case navigator with Prev/Next buttons
  - Enriched case header card (duration, alarm summary, time range)
  - All charts: larger fonts, proper axis labels with units, titles
  - Consistent color semantics: blue=measurement, red=alarm, green=ok
  - Clinical interpretation note above every chart
  - Overview tab restructured: critical KPIs → trend sparklines → table
  - Vital Trends: sensible defaults (flow+pressure), alarm shading bands
  - Alarm tab: timeline as primary view, details in expander
  - No functional/data-processing changes from v2
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os
import streamlit as st

# Base font size in px (browser default 16). Larger on the Raspberry monitor.
# Override with the environment variable VF_FONT_PX.
try:
    UI_FONT_PX = int(os.environ.get("VF_FONT_PX", "19"))
except ValueError:
    UI_FONT_PX = 19

from config import MEASUREMENT_COLS, DISPLAY_LABELS
from data_loader import load_csv
from data_cleaning import clean, compute_summary
from data_model import VFDatabase
from ml_model import VFModel
from clinical_rules import run_all_rules, SEVERITY_COLORS, RuleResult
import plot_prep as pp
import risk_index as ri

# Fallback keeps the app alive if an OLD clinical_rules.py is still deployed.
TH = ri.TH
from hl7_fhir import (
    session_to_fhir_bundle_json, measurements_to_hl7, get_mdc_nomenclature_table,
)
from data_receiver import (
    start_live_receiver, start_simulated_receiver, start_usb_watcher,
    start_serial_receiver, get_live_receiver,
    get_live_buffer, get_usb_watcher, LiveBuffer,
)
import vf_serial as vser

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="VF Analyst · Clinical Dashboard",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)
logging.basicConfig(level=logging.WARNING, stream=sys.stdout)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Design tokens  (single source of truth for all colours & chart styling)
# ─────────────────────────────────────────────────────────────────────────────

C = {
    # Brand — MC3 VitalFlow™ device colour language
    "primary":    "#1C1C1E",   # near-black housing
    "accent":     "#00BCD4",   # cyan (screen metric colour)
    "accent_fill":"rgba(0,188,212,0.10)",

    # Semantic
    "alarm":      "#FF3B30",   # device alarm red
    "alarm_fill": "rgba(255,59,48,0.10)",
    "warn":       "#FF9500",   # amber warning
    "ok":         "#00C853",   # device green (status bar)

    # Layout
    "subtle":     "#546E7A",   # blue-grey secondary text
    "grid":       "#ECEFF1",   # very light blue-grey gridlines
    "border":     "#CFD8DC",   # cool grey borders
    "bg_card":    "#F5F7F8",   # off-white card bg
}

# Distinct colours for multi-session overlays — blue first, then diverging
SESSION_COLORS = ["#00BCD4", "#00C853", "#7C4DFF", "#FF9500", "#FF3B30"]

# Shared chart layout — applied to every figure via _base_fig()
# Larger fonts, more breathing room, clean white background
CHART_FONT = dict(family="'Inter', 'DM Sans', 'Segoe UI', Arial, sans-serif", size=14, color=C["primary"])
CHART_BASE = dict(
    plot_bgcolor="white",
    paper_bgcolor="white",
    font=CHART_FONT,
    title_font=dict(family="'Inter', 'DM Sans', 'Segoe UI', Arial, sans-serif", size=16, color=C["primary"]),
    margin=dict(l=60, r=40, t=60, b=60),
    legend=dict(
        orientation="h",
        y=-0.18, x=0,
        font=dict(size=13),
        bgcolor="rgba(0,0,0,0)",
        bordercolor="rgba(0,0,0,0)",
    ),
)

# Safe minimal style applied to ALL figures (including px.imshow, px.box etc.)
# Do NOT add font/title_font here — px figures manage those internally.
CHART_BASE_SUB = dict(
    plot_bgcolor="white",
    paper_bgcolor="white",
    margin=dict(l=60, r=40, t=60, b=60),
)

MAX_COMPARE = 5

# Clinical labels for chart Y-axes (include units explicitly)
YAXIS_LABELS: dict[str, str] = {
    "flow_rate_lpm":       "Blood Flow (L/min)",
    "pump_speed_rpm":      "Pump Speed (RPM)",
    "pressure_pre_mmhg":   "Pressure — Pre-oxygenator (mmHg)",
    "pressure_post_mmhg":  "Pressure — Post-oxygenator (mmHg)",
    "pressure_delta_mmhg": "Oxygenator ΔPressure (mmHg)",
    "sat_pre_pct":         "Pre-oxygenator SatO₂ (%)",
    "sat_post_pct":        "Post-oxygenator SatO₂ (%)",
    "temp_post_c":         "Post-oxygenator Temperature (°C)",
}

# Default parameters shown in Vital Trends (most clinically relevant first)
DEFAULT_TREND_PARAMS = ["flow_rate_lpm", "pressure_delta_mmhg", "sat_pre_pct", "pump_speed_rpm"]


# ─────────────────────────────────────────────────────────────────────────────
# CSS  — refined for clarity, readability, and clinical tone
# ─────────────────────────────────────────────────────────────────────────────

def _inject_css() -> None:
    st.markdown(f"""
<style>
/* Global typography (system fonts: works offline on the Raspberry) */
html {{ font-size: {UI_FONT_PX}px; }}
html, body, [class*="css"] {{
    font-family: 'Inter', 'Noto Sans', 'DejaVu Sans', 'Segoe UI', Arial,
                 'Noto Color Emoji', 'Apple Color Emoji', sans-serif;
}}

/* ── Buttons: high contrast, large touch/click target ── */
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-secondary"] {{
    min-height: 3.1rem; font-size: 1.05rem; font-weight: 700;
    border-radius: 10px; border: 2px solid #00796B !important;
}}
button[data-testid="stBaseButton-primary"] {{
    background: #00796B !important; color: #FFFFFF !important;
}}
button[data-testid="stBaseButton-primary"] * {{ color: #FFFFFF !important; }}
button[data-testid="stBaseButton-secondary"] {{
    background: #FFFFFF !important; color: #004D40 !important;
}}
button[data-testid="stBaseButton-secondary"] * {{ color: #004D40 !important; }}
button[data-testid="stBaseButton-primary"]:hover,
button[data-testid="stBaseButton-secondary"]:hover {{
    background: #B2DFDB !important; border-color: #004D40 !important;
}}
button[data-testid="stBaseButton-primary"]:hover * {{ color: #004D40 !important; }}
/* sidebar buttons: white fill + dark text (readable on the dark sidebar) */
[data-testid="stSidebar"] button,
[data-testid="stSidebar"] .stButton > button,
[data-testid="stSidebar"] [data-testid^="stBaseButton"] {{
    background: #FFFFFF !important; border: 2px solid #00BCD4 !important;
    min-height: 3rem; font-weight: 700;
}}
[data-testid="stSidebar"] button *,
[data-testid="stSidebar"] .stButton > button *,
[data-testid="stSidebar"] [data-testid^="stBaseButton"] * {{
    color: #1C1C1E !important; -webkit-text-fill-color: #1C1C1E !important;
    font-size: 1.05rem !important; font-weight: 700 !important;
}}
[data-testid="stSidebar"] button:hover {{ background: #B2EBF2 !important; }}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {{
    background-color: {C['primary']};
}}
section[data-testid="stSidebar"] * {{ color: #ECF0F1 !important; }}
section[data-testid="stSidebar"] hr {{ border-color: {C['accent']} !important; opacity:0.35; }}
section[data-testid="stSidebar"] .stFileUploader label,
section[data-testid="stSidebar"] .stSelectbox label {{
    font-size: 0.78rem; letter-spacing: 0.05em; text-transform: uppercase;
    color: #BDC3C7 !important;
}}


/* sidebar form widgets: white fill + dark text (selectbox, multiselect, inputs, uploader) */
section[data-testid="stSidebar"] [data-baseweb="select"] > div,
section[data-testid="stSidebar"] [data-baseweb="input"],
section[data-testid="stSidebar"] [data-baseweb="base-input"],
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] textarea {{
    background: #FFFFFF !important; border-color: #00BCD4 !important;
}}
section[data-testid="stSidebar"] [data-baseweb="select"] *,
section[data-testid="stSidebar"] [data-baseweb="input"] *,
section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] textarea {{
    color: #1C1C1E !important; -webkit-text-fill-color: #1C1C1E !important;
    font-weight: 600;
}}
section[data-testid="stSidebar"] [data-baseweb="select"] svg {{ fill: #1C1C1E !important; }}
section[data-testid="stSidebar"] [data-baseweb="tag"] {{ background: #B2EBF2 !important; }}
section[data-testid="stSidebar"] [data-testid="stFileUploaderFile"] * ,
section[data-testid="stSidebar"] [data-testid="stFileUploaderFileName"],
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {{
    color: #1C1C1E !important; -webkit-text-fill-color: #1C1C1E !important;
}}
/* dropdown option lists (rendered outside the sidebar) */
[data-baseweb="popover"] [role="option"], [data-baseweb="popover"] li {{
    color: #1C1C1E !important; background: #FFFFFF !important;
}}
[data-baseweb="popover"] [role="option"]:hover, [data-baseweb="popover"] [aria-selected="true"] {{
    background: #B2EBF2 !important;
}}

section[data-testid="stSidebar"] [data-testid^="stAlert"] {{
    background: #E0F7FA !important; border: 1px solid #00BCD4 !important;
}}
section[data-testid="stSidebar"] [data-testid^="stAlert"] * {{
    color: #1C1C1E !important; font-weight: 600;
}}

/* ── Tab bar ── */
.stTabs [data-baseweb="tab-list"] {{
    gap: 2px;
    border-bottom: 2px solid {C['border']};
    margin-bottom: 8px;
}}
.stTabs [data-baseweb="tab"] {{
    font-size: 0.88rem; font-weight: 500;
    color: {C['subtle']}; padding: 9px 20px;
    border-radius: 6px 6px 0 0;
    transition: background 0.15s;
}}
.stTabs [aria-selected="true"] {{
    background: #E0F7FA; color: {C['primary']} !important;
    font-weight: 700; border-bottom: 3px solid {C['accent']};
}}

/* ── KPI metric cards ── */
div[data-testid="metric-container"] {{
    background: {C['bg_card']};
    border: 1px solid {C['border']};
    border-radius: 12px;
    padding: 18px 20px 12px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
}}
div[data-testid="metric-container"] label {{
    font-size: 0.70rem !important;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: {C['subtle']} !important;
    font-weight: 600;
}}
div[data-testid="metric-container"] [data-testid="stMetricValue"] {{
    font-size: 2.1rem !important;
    font-weight: 700;
    color: {C['primary']} !important;
    line-height: 1.1;
}}
div[data-testid="metric-container"] [data-testid="stMetricDelta"] {{
    font-size: 0.82rem !important;
}}

/* ── Case header card ── */
.case-header {{
    background: linear-gradient(135deg, {C['primary']} 0%, #00BCD4 100%);
    border-radius: 14px;
    padding: 20px 28px;
    margin-bottom: 24px;
    color: white;
}}
.case-header-title {{
    font-size: 1.5rem;
    font-weight: 700;
    color: white;
    margin: 0 0 4px 0;
    letter-spacing: -0.01em;
}}
.case-header-sub {{
    font-size: 0.88rem;
    color: rgba(255,255,255,0.75);
    margin: 0;
}}

/* ── Case navigator (top of page) ── */
.nav-bar {{
    background: {C['bg_card']};
    border: 1px solid {C['border']};
    border-radius: 10px;
    padding: 10px 18px;
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 16px;
}}

/* ── Alarm badges ── */
.alarm-badge {{
    display: inline-flex; align-items: center; gap: 5px;
    background: #FADBD8; color: {C['alarm']};
    border: 1px solid #E74C3C;
    border-radius: 20px; padding: 3px 12px;
    font-size: 0.82rem; font-weight: 700;
}}
.ok-badge {{
    display: inline-flex; align-items: center; gap: 5px;
    background: #D5F5E3; color: {C['ok']};
    border: 1px solid #27AE60;
    border-radius: 20px; padding: 3px 12px;
    font-size: 0.82rem; font-weight: 700;
}}
.info-pill {{
    display: inline-flex; align-items: center; gap: 4px;
    background: rgba(255,255,255,0.15);
    border-radius: 20px; padding: 3px 10px;
    font-size: 0.80rem; color: rgba(255,255,255,0.9);
}}

/* ── Chart interpretation note ── */
.chart-note {{
    background: #E0F7FA;
    border-left: 4px solid {C['accent']};
    padding: 9px 14px;
    border-radius: 0 8px 8px 0;
    font-size: 0.87rem;
    color: {C['primary']};
    margin-bottom: 12px;
    line-height: 1.55;
}}

/* ── Section headers ── */
h1 {{ color: {C['primary']}; font-size: 1.7rem; font-weight: 700; }}
h2 {{
    color: {C['primary']}; font-size: 1.25rem; font-weight: 600;
    border-bottom: 1px solid {C['border']};
    padding-bottom: 6px; margin-top: 1.5rem; margin-bottom: 0.8rem;
}}
h3 {{ color: {C['accent']}; font-size: 1.05rem; font-weight: 600; }}

/* ── Alarm highlight row in tables ── */
.alarm-row {{ background-color: #FADBD8 !important; }}

/* ── Expander polish ── */
details > summary {{
    font-size: 0.88rem; color: {C['subtle']};
    letter-spacing: 0.02em; cursor: pointer;
}}

/* ── Risk level colors ── */
.risk-high     {{ color: {C['alarm']}; font-weight: 700; }}
.risk-moderate {{ color: {C['warn']};  font-weight: 700; }}
.risk-low      {{ color: {C['ok']};    font-weight: 700; }}

/* ── Divider ── */
.section-divider {{
    border: none; border-top: 1px solid {C['border']};
    margin: 1.5rem 0;
}}
</style>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

def _note(text: str) -> None:
    """Render a clinical interpretation note above a chart."""
    st.markdown(f'<div class="chart-note">ℹ️&nbsp; {text}</div>', unsafe_allow_html=True)


def _alarm_rate(n: int, total: int) -> str:
    return f"{n / total * 100:.1f}%" if total > 0 else "—"


def _session_label(row: pd.Series) -> str:
    return f"Case {row['case_id']}  ·  {row['filename']}"


def _base_fig(title: str = "", xaxis_title: str = "Time", yaxis_title: str = "", **kw) -> go.Figure:
    """
    Every chart in the app goes through this constructor.
    Guarantees: consistent font sizes, axis labels, grid style, margins.
    """
    fig = go.Figure()
    layout = {
        **CHART_BASE,
        "title": dict(text=title, font=dict(size=17, color=C["primary"]), x=0, xanchor="left"),
        "xaxis": dict(
            title=dict(text=xaxis_title, font=dict(size=14), standoff=12),
            showgrid=True, gridcolor=C["grid"], gridwidth=1,
            zeroline=False, tickfont=dict(size=13),
        ),
        "yaxis": dict(
            title=dict(text=yaxis_title, font=dict(size=14), standoff=12),
            showgrid=True, gridcolor=C["grid"], gridwidth=1,
            zeroline=False, tickfont=dict(size=13),
        ),
        **kw,
    }
    fig.update_layout(**layout)
    return fig


def _measurement_trace(fig, x, y, name: str, color: str = None, row=None, col=None) -> None:
    """Add a styled measurement line trace. Blue = measurement (always)."""
    kwargs = dict(
        x=x, y=y, mode="lines", name=name,
        line=dict(width=2.2, color=color or C["accent"]),
        connectgaps=False,
    )
    if row is not None:
        fig.add_trace(go.Scatter(**kwargs), row=row, col=col)
    else:
        fig.add_trace(go.Scatter(**kwargs))


def _alarm_trace(fig, x, y, name: str = "Alarm active", show_legend: bool = True,
                 row=None, col=None) -> None:
    """Add a styled alarm marker trace. Red = alarms (always)."""
    kwargs = dict(
        x=x, y=y, mode="markers", name=name,
        marker=dict(
            color=C["alarm"], size=7,
            symbol="circle", line=dict(width=1.5, color="white"),
        ),
        showlegend=show_legend,
    )
    if row is not None:
        fig.add_trace(go.Scatter(**kwargs), row=row, col=col)
    else:
        fig.add_trace(go.Scatter(**kwargs))


# ─────────────────────────────────────────────────────────────────────────────
# Database & state
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource
def _get_db() -> VFDatabase:
    # On the Raspberry Pi VF_DB_PATH points to a file so data survives reboots.
    return VFDatabase(os.environ.get("VF_DB_PATH", ":memory:"))


@st.cache_resource
def _start_usb_once(watch_dir: str):
    return start_usb_watcher(_get_db(), watch_dir=watch_dir)


def _ensure_usb_watcher() -> None:
    """Start the USB auto-import watcher once per process if VF_USB_WATCH_DIR is set."""
    watch_dir = os.environ.get("VF_USB_WATCH_DIR", "").strip()
    if watch_dir:
        try:
            _start_usb_once(watch_dir)
        except Exception as exc:
            st.session_state["usb_watch_error"] = str(exc)


def _init_state() -> None:
    defaults = {
        "db":                _get_db(),
        "active_session":    None,
        "selected_sessions": [],
        "vf_model":          None,
        "model_trained":     False,
        "pred_result":       None,
        "loaded_filenames":  set(),   # tracks filenames already ingested this session
        "live_mode":         False,   # True when live TCP or simulation is active
        "live_session_id":   None,    # session_id of the active live stream
        "app_mode":          None,    # "csv" | "live" | None (not chosen yet)
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar  (upload + comparison session selector + filters)
# ─────────────────────────────────────────────────────────────────────────────

def _render_sidebar(db: VFDatabase) -> tuple[Optional[int], list[int], dict]:
    with st.sidebar:
        st.markdown("""
<div style="text-align:center;padding:18px 0 10px;">
  <span style="font-size:2.2rem;">🫀</span><br>
  <span style="font-size:1.2rem;font-weight:700;letter-spacing:.08em;">VF ANALYST</span><br>
  <span style="font-size:.70rem;opacity:.55;letter-spacing:.10em;color:#00BCD4;">ECMO · PERFUSION · VAD</span>
</div>""", unsafe_allow_html=True)
        st.divider()

        # ── Upload ──────────────────────────────────────────────────────────
        st.markdown("**Upload Examination Files**")
        st.caption("Upload one or more CSV files from the device.")
        uploaded_files = st.file_uploader(
            "Drop files here", type=["csv"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        if uploaded_files:
            for f in uploaded_files:
                _process_upload(db, f)

        # ── Sessions ────────────────────────────────────────────────────────
        st.divider()
        sessions_df = db.get_sessions()
        if sessions_df.empty:
            st.info("No files loaded yet.")
            return None, [], {}

        id_to_row = {int(r["session_id"]): r for _, r in sessions_df.iterrows()}
        all_ids   = list(id_to_row.keys())

        # Validate: if stored session no longer exists (e.g. page reload),
        # fall back to first — but NEVER auto-switch just because a new file
        # was uploaded.
        if st.session_state.active_session not in all_ids:
            st.session_state.active_session = all_ids[0]

        # Active session selector — shows the user's current selection.
        # Changing this dropdown immediately updates the dashboard.
        st.markdown("**Active Case**")
        active_id = st.selectbox(
            "Active session",
            options=all_ids,
            format_func=lambda k: _session_label(id_to_row[k]),
            index=all_ids.index(st.session_state.active_session),
            label_visibility="collapsed",
            key="sidebar_active_sel",
        )
        # Write back only if the user explicitly changed the dropdown
        if active_id != st.session_state.active_session:
            st.session_state.active_session = active_id

        # Comparison sessions
        st.divider()
        st.markdown("**Cases for Comparison**")
        st.caption(f"Up to {MAX_COMPARE} cases — used in Comparison & Cohort tabs.")
        prev_sel = [i for i in st.session_state.selected_sessions if i in all_ids]
        selected_ids = st.multiselect(
            "Compare", options=all_ids,
            default=prev_sel or all_ids[:min(2, len(all_ids))],
            format_func=lambda k: _session_label(id_to_row[k]),
            max_selections=MAX_COMPARE,
            label_visibility="collapsed",
        )
        st.session_state.selected_sessions = selected_ids

        # ── Filters ─────────────────────────────────────────────────────────
        filters: dict = {}
        meas_df = db.get_measurements(active_id)

        if "timestamp" in meas_df.columns and meas_df["timestamp"].notna().any():
            st.divider()
            st.markdown("**Time Window**")
            t_min = meas_df["timestamp"].min().to_pydatetime()
            t_max = meas_df["timestamp"].max().to_pydatetime()
            time_range = st.slider(
                "Time", min_value=t_min, max_value=t_max,
                value=(t_min, t_max), format="DD/MM HH:mm",
                label_visibility="collapsed",
            )
            filters["time_range"] = time_range

        if "alarm_active" in meas_df.columns:
            st.divider()
            filters["alarm_only"] = st.toggle(
                "Alarm periods only", value=False,
                help="Show only time points with an active alarm.",
            )

        st.divider()
        st.markdown(
            f'<div style="font-size:.73rem;opacity:.55;line-height:1.9;">'
            f'📁 {len(all_ids)} case(s) loaded</div>',
            unsafe_allow_html=True,
        )
        st.divider()
        if st.button("⟵ Change mode", use_container_width=True,
                     key="btn_change_mode_csv",
                     help="Return to home screen to switch to Live mode"):
            st.session_state.app_mode  = None
            st.session_state.live_mode = False
            st.rerun()

    return active_id, selected_ids, filters


def _process_upload(db: VFDatabase, uploaded) -> None:
    # Guard 1: fast in-memory check (avoids DB query on every Streamlit rerun)
    if uploaded.name in st.session_state.loaded_filenames:
        return

    # Guard 2: DB-level check (handles page reload where session state is lost)
    sessions_df = db.get_sessions()
    if not sessions_df.empty and uploaded.name in sessions_df["filename"].values:
        st.session_state.loaded_filenames.add(uploaded.name)
        return

    # Remember if the user already had a case open before this upload.
    # If yes, we preserve their selection after the upload completes.
    had_active = st.session_state.active_session is not None

    with st.sidebar:
        with st.status(f"Loading {uploaded.name}…", expanded=False) as status:
            try:
                raw_df, warnings = load_csv(uploaded)
                clean_df, provenance = clean(raw_df)
                ts_ok      = "timestamp" in clean_df.columns and clean_df["timestamp"].notna().any()
                time_start = str(clean_df["timestamp"].min()) if ts_ok else None
                time_end   = str(clean_df["timestamp"].max()) if ts_ok else None
                case_id    = clean_df["case_id"].iloc[0] if "case_id" in clean_df.columns else "unknown"
                sid = db.insert_session(
                    case_id=case_id, filename=uploaded.name,
                    row_count=len(clean_df),
                    time_start=time_start, time_end=time_end,
                    provenance=provenance,
                )
                db.insert_measurements(clean_df, sid)
                db.insert_alarm_events(clean_df, sid)

                # Only auto-switch to the new file on the very first upload.
                # After that the user controls navigation themselves.
                if not had_active:
                    st.session_state.active_session = sid

                # Record as loaded so re-runs don't re-ingest
                st.session_state.loaded_filenames.add(uploaded.name)

                for w in warnings:
                    st.warning(w)
                status.update(label=f"✅ {uploaded.name}", state="complete")
            except Exception as exc:
                status.update(label=f"❌ {uploaded.name}", state="error")
                st.error(str(exc))


# ─────────────────────────────────────────────────────────────────────────────
# Landing page
# ─────────────────────────────────────────────────────────────────────────────

def _render_landing() -> None:
    """
    Mode-picker home screen.
    The user chooses CSV upload or Live streaming before anything else loads.
    The choice is stored in st.session_state.app_mode and persists for the
    entire browser session — the user can reset it from the sidebar.
    """
    # ── Branding header ───────────────────────────────────────────────────────
    st.markdown("""
<div style="text-align:center;padding:48px 0 32px;">
  <div style="font-size:3rem;margin-bottom:10px;">🫀</div>
  <div style="font-size:2rem;font-weight:700;color:#1C1C1E;letter-spacing:-.01em;">
    VF Analyst
  </div>
  <div style="font-size:1rem;color:#546E7A;margin-top:6px;">
    Clinical dashboard for ECMO &amp; VAD perfusion monitoring
  </div>
</div>""", unsafe_allow_html=True)

    # ── Mode selection cards ───────────────────────────────────────────────────
    st.markdown(
        "<h2 style='text-align:center;font-size:1.15rem;color:#546E7A;"
        "font-weight:500;margin-bottom:24px;border:none;'>"
        "How would you like to work today?</h2>",
        unsafe_allow_html=True,
    )

    col_csv, col_gap, col_live = st.columns([5, 1, 5])

    # ── Card: CSV / USB ───────────────────────────────────────────────────────
    with col_csv:
        st.markdown("""
<div style="border:1.5px solid #CBD3DA;border-radius:16px;padding:28px 28px 20px;
            background:#F5F7F8;height:100%;min-height:300px;">
  <div style="font-size:2.4rem;margin-bottom:12px;">📂</div>
  <div style="font-size:1.15rem;font-weight:700;color:#1C1C1E;margin-bottom:8px;">
    Upload CSV File
  </div>
  <div style="font-size:1rem;color:#37474F;line-height:1.7;margin-bottom:20px;">
    Analyse a session log exported from the ECMO device via USB stick.
    Supports multiple files, case comparison, cohort analysis,
    and retrospective risk prediction.
  </div>
  <div style="font-size:.95rem;color:#00695C;font-weight:600;">
    ✓ Full retrospective analysis<br>
    ✓ Multi-case comparison<br>
    ✓ Works without the device connected<br>
    ✓ USB auto-ingestion on Raspberry Pi
  </div>
</div>""", unsafe_allow_html=True)
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        if st.button("📂 Open CSV Mode", use_container_width=True,
                     type="primary", key="btn_csv"):
            st.session_state.app_mode = "csv"
            st.rerun()

    # ── Card: Live / RJ45 ─────────────────────────────────────────────────────
    with col_live:
        st.markdown("""
<div style="border:1.5px solid #00BCD4;border-radius:16px;padding:28px 28px 20px;
            background:#E0F7FA;height:100%;min-height:300px;">
  <div style="font-size:2.4rem;margin-bottom:12px;">📡</div>
  <div style="font-size:1.15rem;font-weight:700;color:#1C1C1E;margin-bottom:8px;">
    Live Monitoring
  </div>
  <div style="font-size:1rem;color:#37474F;line-height:1.7;margin-bottom:20px;">
    Connect to the VitalFlow console through its serial data port (RJ45 → RS232 → USB) and monitor data in real time.
    Clinical alerts fire automatically as data arrives.
    Also supports simulation mode for demo without a device.
  </div>
  <div style="font-size:.95rem;color:#00695C;font-weight:600;">
    ✓ Real-time clinical alerts<br>
    ✓ Live trends on second monitor<br>
    ✓ Simulation mode (no device needed)<br>
    ✓ Auto-reconnect on network loss
  </div>
</div>""", unsafe_allow_html=True)
        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        if st.button("📡 Open Live Mode", use_container_width=True,
                     type="secondary", key="btn_live"):
            st.session_state.app_mode = "live"
            st.rerun()

    # ── Footer ────────────────────────────────────────────────────────────────
    st.markdown(
        "<p style='text-align:center;color:#78909C;font-size:.85rem;margin-top:36px;'>"
        "Compatible with Medtronic · Xenios · Maquet · Getinge device exports"
        "</p>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# TOP CASE NAVIGATOR  (NEW in v3 — sits above all tabs)
# ─────────────────────────────────────────────────────────────────────────────

def _render_case_navigator(
    db: VFDatabase,
    active_id: int,
    sessions_df: pd.DataFrame,
    all_ids: list[int],
) -> int:
    """
    Displays a slim read-only header bar showing the active case number,
    its position in the loaded list, duration, and alarm status.
    Navigation is done exclusively via the sidebar dropdown.
    """
    id_to_row   = {int(r["session_id"]): r for _, r in sessions_df.iterrows()}
    current_idx = all_ids.index(active_id) if active_id in all_ids else 0
    current_row = id_to_row[active_id]

    meas_df     = db.get_measurements(active_id)
    alarm_count = int(meas_df["alarm_active"].sum()) if "alarm_active" in meas_df.columns else 0
    total       = len(meas_df)

    dur_txt = "—"
    if "timestamp" in meas_df.columns and meas_df["timestamp"].notna().any():
        delta   = meas_df["timestamp"].max() - meas_df["timestamp"].min()
        dur_txt = f"{int(delta.total_seconds() / 60)} min"

    if alarm_count > 0:
        badge = (
            f'<span class="alarm-badge">⚠ {alarm_count:,} alarms '
            f'({_alarm_rate(alarm_count, total)})</span>'
        )
    else:
        badge = '<span class="ok-badge">✓ No alarms</span>'

    st.markdown(
        f'''<div style="display:flex;align-items:center;gap:18px;
                      padding:10px 20px;margin-bottom:14px;
                      background:{C["bg_card"]};border:1px solid {C["border"]};
                      border-radius:10px;">
          <span style="font-size:1.1rem;font-weight:700;color:{C["primary"]};">
            Case {current_row["case_id"]}
          </span>
          <span style="font-size:.82rem;color:{C["subtle"]};">
            {current_idx + 1} of {len(all_ids)} cases
          </span>
          <span style="font-size:.82rem;color:{C["subtle"]};">⏱ {dur_txt}</span>
          {badge}
        </div>''',
        unsafe_allow_html=True,
    )

    return active_id



# ─────────────────────────────────────────────────────────────────────────────
# CASE HEADER CARD  (NEW in v3 — replaces old inline header)
# ─────────────────────────────────────────────────────────────────────────────

def _render_case_header(
    meas_df: pd.DataFrame,
    srow: pd.Series,
    alarm_count: int,
) -> None:
    """
    Full-width navy gradient card showing:
    Case ID  |  filename  |  time range  |  duration  |  alarm summary
    """
    case_id  = srow["case_id"]
    filename = srow["filename"]

    # Time range
    time_start = time_end = dur_txt = "—"
    if "timestamp" in meas_df.columns and meas_df["timestamp"].notna().any():
        ts_min  = meas_df["timestamp"].min()
        ts_max  = meas_df["timestamp"].max()
        time_start = ts_min.strftime("%d %b %Y  %H:%M")
        time_end   = ts_max.strftime("%H:%M")
        dur_min    = int((ts_max - ts_min).total_seconds() / 60)
        dur_txt    = f"{dur_min} min"

    total = len(meas_df)
    alarm_pct = _alarm_rate(alarm_count, total)

    if alarm_count > 0:
        alarm_html = (
            f'<span class="info-pill" style="background:rgba(192,57,43,0.25);color:#FADBD8;">'
            f'⚠ {alarm_count:,} alarms · {alarm_pct}</span>'
        )
    else:
        alarm_html = (
            '<span class="info-pill" style="background:rgba(39,174,96,0.25);color:#D5F5E3;">'
            '✓ No alarms</span>'
        )

    st.markdown(f"""
<div class="case-header">
  <div style="display:flex;align-items:flex-start;justify-content:space-between;flex-wrap:wrap;gap:10px;">
    <div>
      <p class="case-header-title">Case {case_id} — ECMO Session</p>
      <p class="case-header-sub">{filename}</p>
    </div>
    <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;">
      <span class="info-pill">📅 {time_start} – {time_end}</span>
      <span class="info-pill">⏱ {dur_txt}</span>
      <span class="info-pill">📊 {total:,} records</span>
      {alarm_html}
    </div>
  </div>
</div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main dashboard router
# ─────────────────────────────────────────────────────────────────────────────

def _render_dashboard(
    db: VFDatabase,
    active_id: int,
    selected_ids: list[int],
    filters: dict,
) -> None:
    sessions_df = db.get_sessions()
    all_ids     = list(sessions_df["session_id"].astype(int))

    # ── Top case navigator ────────────────────────────────────────────────────
    active_id = _render_case_navigator(db, active_id, sessions_df, all_ids)

    # Load data for the active session
    meas_df  = db.get_measurements(active_id)
    alarm_df = db.get_alarm_events(active_id)

    # Apply filters
    if "time_range" in filters and "timestamp" in meas_df.columns:
        t0, t1 = filters["time_range"]
        meas_df = meas_df[
            (meas_df["timestamp"] >= pd.Timestamp(t0)) &
            (meas_df["timestamp"] <= pd.Timestamp(t1))
        ]
        if not alarm_df.empty:
            ts = pd.to_datetime(alarm_df["timestamp"], errors="coerce")
            alarm_df = alarm_df[(ts >= pd.Timestamp(t0)) & (ts <= pd.Timestamp(t1))]
    if filters.get("alarm_only") and "alarm_active" in meas_df.columns:
        meas_df = meas_df[meas_df["alarm_active"] == 1]

    # ── Case header card ──────────────────────────────────────────────────────
    srow        = sessions_df[sessions_df["session_id"] == active_id].iloc[0]
    alarm_count = int(meas_df["alarm_active"].sum()) if "alarm_active" in meas_df.columns else 0
    _render_case_header(meas_df, srow, alarm_count)

    # ── Cockpit: the three risks on one screen ────────────────────────────────
    _cockpit(meas_df, "cp", live=False)
    st.divider()
    if not st.toggle("Show advanced analysis (all tabs)", key="show_adv"):
        return

    # ── Tabs ──────────────────────────────────────────────────────────────────
    (tab_ov, tab_tr, tab_dist,
     tab_al, tab_ew, tab_cmp, tab_coh,
     tab_risk, tab_audit) = st.tabs([
        "📋 Overview",
        "📈 Vital Trends",
        "📊 Distributions",
        "🚨 Alarms",
        "⚕️ Early Warning",
        "⚖️ Comparison",
        "🏥 Cohort",
        "🧠 Risk Prediction",
        "🔍 Data Audit",
    ])

    with tab_ov:    _tab_overview(meas_df, alarm_df)
    with tab_tr:    _tab_trends(meas_df, alarm_df)
    with tab_dist:  _tab_distributions(meas_df)
    with tab_al:    _tab_alarms(alarm_df, meas_df)
    with tab_ew:    _tab_early_warning(meas_df)
    with tab_cmp:   _tab_compare(db, selected_ids, sessions_df)
    with tab_coh:   _tab_cohort(db, selected_ids, sessions_df)
    with tab_risk:  _tab_risk(db, selected_ids, active_id, sessions_df)
    with tab_audit: _tab_audit(db, active_id)


# ─────────────────────────────────────────────────────────────────────────────
# Live mode: dedicated sidebar + full-screen live page
# ─────────────────────────────────────────────────────────────────────────────

def _render_sidebar_live(db: VFDatabase) -> None:
    """Minimal sidebar for Live mode — connection controls only."""
    with st.sidebar:
        st.markdown("""
<div style="text-align:center;padding:16px 0 8px;">
  <span style="font-size:2rem;">📡</span><br>
  <span style="font-size:1.1rem;font-weight:700;letter-spacing:.06em;">LIVE MODE</span><br>
  <span style="font-size:.70rem;opacity:.55;letter-spacing:.08em;">MEDTRONIC · ECMO · VAD</span>
</div>""", unsafe_allow_html=True)
        st.divider()

        buf = get_live_buffer()
        if buf:
            st.success(f"● Stream active — {buf.row_count:,} records")
        else:
            st.info("Stream not started yet.")

        st.divider()
        st.caption("Use the main panel to configure the connection.")
        st.divider()
        if st.button("⟵ Change mode", use_container_width=True,
                     key="btn_change_mode_live",
                     help="Return to home screen"):
            st.session_state.app_mode  = None
            st.session_state.live_mode = False
            st.rerun()


def _render_live_page(db: VFDatabase) -> None:
    """
    Dedicated full-page live monitoring view.
    Shown when the user selects Live mode from the home screen.
    Wraps _tab_live_monitor() with a page header.
    """
    st.markdown("""
<div style="display:flex;align-items:center;gap:14px;padding:4px 0 20px;
            border-bottom:2px solid #CBD3DA;margin-bottom:20px;">
  <span style="font-size:1.6rem;">📡</span>
  <div>
    <div style="font-size:1.4rem;font-weight:700;color:#1C1C1E;">Live Monitor</div>
    <div style="font-size:.85rem;color:#546E7A;">Real-time data from the VitalFlow console serial port (RJ45 → RS232 → USB)</div>
  </div>
</div>""", unsafe_allow_html=True)

    _tab_live_monitor(db)


# ─────────────────────────────────────────────────────────────────────────────
# Tab: Live Monitor  (NEW — real-time data via TCP/RJ45 or simulation)
# ─────────────────────────────────────────────────────────────────────────────

def _serial_status_panel(rx) -> None:
    """Health of the serial link: one banner always, details in an expander."""
    s = rx.status()
    age_b, age_f = s["seconds_since_bytes"], s["seconds_since_frame"]
    up = time.time() - rx.started_at
    rejected = sum(s["rejected"].values())

    if not s["connected"]:
        level, text = "err", f"Serial port not open — {s['error'] or 'waiting…'}"
    elif s["bytes_rx"] == 0 and up > 5:
        level, text = "warn", ("Port open but no bytes received. Check: Data streaming ON in the "
                               "console (Menu → Advanced settings → Data Export) · cable chain RJ45→RS232 + null-modem + USB adapter · "
                               "cables fully inserted · correct port selected.")
    elif s["frames_ok"] == 0 and up > 5:
        level, text = "warn", ("Bytes are arriving but no valid message was decoded "
                               f"({s['bytes_rx']:,} bytes, {rejected} rejected). "
                               "Check the baud rate (115200) and send the raw recording for analysis.")
    elif age_f is not None and age_f > 10:
        level, text = "warn", f"No message for {age_f:.0f} s — console stopped streaming or cable disconnected."
    elif s["frames_ok"] > 0:
        level, text = "ok", f"Receiving data — {s['frames_ok']:,} messages decoded, last {age_f or 0:.0f} s ago."
    else:
        level, text = "info", "Waiting for the first message…"
    colors = {"ok": ("#E8F5E9", "#66BB6A", "#1B5E20"), "info": ("#E3F2FD", "#64B5F6", "#0D47A1"),
              "warn": ("#FFF8E1", "#FFB300", "#5D4037"), "err": ("#FFEBEE", "#EF5350", "#B71C1C")}
    bg, bd, fg = colors[level]
    st.markdown(f'<div style="background:{bg};border:1.5px solid {bd};border-radius:10px;'
                f'padding:10px 16px;margin:6px 0 10px;color:{fg};font-weight:600;">{text}</div>',
                unsafe_allow_html=True)
    if s["crc_mode"] == "unverified":
        st.warning("CRC32 could not be verified (the algorithm in the console document is not "
                   "specified). Frames are accepted on structure only; compare with the USB export.")

    with st.expander("Serial link details", expanded=level in ("warn", "err")):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Messages OK", f"{s['frames_ok']:,}")
        c2.metric("Rejected", f"{rejected:,}")
        c3.metric("Bytes received", f"{s['bytes_rx']:,}")
        c4.metric("Rows stored", f"{s['rows_pushed']:,}")
        st.caption(
            f"Port {s['port']} · {s['baudrate']} baud 8N1 · CRC: {s['crc_mode']}"
            f"{' (' + s['crc_variant'] + ')' if s['crc_variant'] else ''} · numbers: {s['byte_order']} · "
            f"messages {s['msg_counts'] or '—'} · resyncs {s['resyncs']} · "
            f"time fallbacks {s['ts_fallbacks']}")
        if s["rejected"]:
            st.caption(f"Rejected by reason: {s['rejected']}")
        if s["alarm_texts"]:
            st.caption(f"'Overall alarm status' values seen: {s['alarm_texts']}")
        if s["rawlog"]:
            st.caption(f"Raw recording: {s['rawlog']}")


def _console_info_panel(rx) -> None:
    """Device information and alarm limits sent by the console (messages B–E)."""
    s = rx.status()
    m = s["meta"]
    if not any(k in m for k in "BCDE"):
        return
    with st.expander("Console information (from the data stream)", expanded=False):
        b, d, e, a = m.get("B", {}), m.get("D", {}), m.get("E", {}), m.get("A", {})
        info = {
            "Console S/N": b.get("deviceId"), "GUI software": b.get("guiSwVersion"),
            "System controller": b.get("scSwVersion"), "Motor controller": b.get("mcSwVersion"),
            "Oxygenator connected": b.get("oxyConnected"), "Oxygenator ID": b.get("oxyId"),
            "Case number": e.get("caseNumber"), "Battery 1": e.get("batteryHealth1"),
            "Battery 2": e.get("batteryHealth2"), "Bubble alarm": d.get("bubbleAlarmActive"),
            "Technical fault": d.get("technicalFault") or "none",
            "System issue": e.get("systemIssue") or "none",
            "Mains power": a.get("powerAttached"), "Mute": a.get("muteActive"),
            "Override": a.get("overrideActive"),
        }
        st.dataframe(pd.DataFrame({"Item": list(info), "Value": [("—" if v is None else str(v)) for v in info.values()]}),
                     hide_index=True, use_container_width=True)
        c = m.get("C", {})
        lim = [
            ("Flow (L/min)", b.get("flowLimitLow"), b.get("flowLimitHigh")),
            ("Pre-oxygenator pressure (mmHg)", c.get("pressureInLimitLow"), c.get("pressureInLimitHigh")),
            ("Post-oxygenator pressure (mmHg)", c.get("pressureOutLimitLow"), c.get("pressureOutLimitHigh")),
            ("Delta pressure (mmHg)", c.get("pressureDeltaLimitLow"), c.get("pressureDeltaLimitHigh")),
            ("Pre-oxygenator saturation", c.get("so2InLimitLow"), c.get("so2InLimitHigh")),
            ("Post-oxygenator saturation", c.get("so2OutLimitLow"), None),
            ("Outlet temperature (°C)", d.get("temperatureOutLimitLow"), d.get("temperatureOutLimitHigh")),
        ]
        st.markdown("**Alarm limits set on the console** (A = auto, D = disabled)")
        st.dataframe(pd.DataFrame(lim, columns=["Parameter", "Low", "High"]).fillna("—"),
                     hide_index=True, use_container_width=True)
        if s["events"]:
            st.markdown("**Recent status changes**")
            ev = [{"Time": datetime.fromtimestamp(t).strftime("%H:%M:%S"), "Item": n,
                   "From": str(o), "To": str(v)} for t, n, o, v in reversed(s["events"][-15:])]
            st.dataframe(pd.DataFrame(ev), hide_index=True, use_container_width=True)


def _tab_live_monitor(db: VFDatabase) -> None:
    """
    Full live monitoring page.
    TCP/IP mode: connects to VitalFlow device via RJ45.
    Simulation mode: realistic ECMO data stream (no device needed).
    Includes step-by-step connection wizard and cable-check diagnostics.
    """
    import time as _time

    buf        = get_live_buffer()
    is_running = buf is not None

    if not is_running:
        # ── Connection setup wizard ───────────────────────────────────────────
        st.markdown("### Connection Setup")

        _ports = vser.list_serial_ports()
        _usb = [d for d, _ in _ports if any(t in d for t in ("USB", "ACM", "usb"))]
        mode = st.radio(
            "Select data source",
            options=["simulation", "serial", "tcp_live"],
            index=1 if _usb else 0,
            format_func=lambda x: {
                "simulation": "🟢 Simulation (demo — no device needed)",
                "serial":     "🔵 VitalFlow console — serial cable (RJ45 → RS232 → USB)",
                "tcp_live":   "🌐 Network gateway (HL7 / JSON over TCP) — advanced",
            }[x],
            horizontal=True,
            key="live_src_radio",
        )

        serial_port, serial_baud = "", 115200
        if mode == "serial":
            st.markdown("#### Before connecting — follow these steps")
            st.markdown("""
<div style="background:#FFF8E1;border:1px solid #FFD54F;border-radius:10px;
            padding:16px 20px;margin-bottom:16px;">
  <div style="font-weight:700;color:#5D4037;margin-bottom:10px;font-size:1.05rem;">
    🔌 Connection checklist (VitalFlow IFU, Appendix B)
  </div>
  <ol style="color:#4E342E;line-height:2.1;margin:0;">
    <li>On the console: <strong>Menu → Advanced settings → Data Export</strong>
        (service passcode required) and switch <strong>Data streaming ON</strong>.</li>
    <li>Plug an <strong>RJ45-to-RS232 cable</strong> into the console RJ45 data port
        (the side USB port of the console is only for USB flash drives — do not use it).</li>
    <li>Add a <strong>null-modem adapter</strong> (skip it only if already built into a cable).</li>
    <li>Connect an <strong>RS232-to-USB adapter</strong> to a USB port of this computer.</li>
    <li>Select the port below. Fixed settings: <strong>115200 baud, 8 data bits,
        no parity, 1 stop bit, no flow control</strong>.</li>
  </ol>
</div>""", unsafe_allow_html=True)
            if _ports:
                labels = {d: f"{d} — {desc}" if desc and desc != "n/a" else d for d, desc in _ports}
                options = [d for d, _ in _ports]
                serial_port = st.selectbox(
                    "Serial port", options, format_func=lambda d: labels[d],
                    index=options.index(_usb[0]) if _usb else 0, key="live_serial_port")
            else:
                st.warning("No serial port detected. Plug in the RS232-to-USB adapter, "
                           "then press the button below to search again.")
                serial_port = st.text_input("Serial port (manual)", value="/dev/ttyUSB0",
                                            key="live_serial_port_manual")
            with st.expander("Advanced"):
                serial_baud = st.number_input("Baud rate", value=115200, step=1,
                                              min_value=1200, key="live_serial_baud",
                                              help="The console uses 115200.")
            st.caption("This program only listens: it never sends anything to the console. "
                       "A raw copy of every received byte is saved in the data folder "
                       "for later checking.")
            device_ip, device_port = "", 0
        elif mode == "tcp_live":
            st.markdown("#### Before connecting — follow these steps")
            st.markdown("""
<div style="background:#FFF8E1;border:1px solid #FFD54F;border-radius:10px;
            padding:16px 20px;margin-bottom:16px;">
  <div style="font-weight:600;color:#5D4037;margin-bottom:10px;">
    🔌 Physical connection checklist
  </div>
  <ol style="color:#4E342E;line-height:2.2;margin:0;font-size:.93rem;">
    <li>Use this option <strong>only</strong> if a gateway or converter publishes the
        console data on the network (HL7 over MLLP, or JSON lines over TCP).</li>
    <li>The VitalFlow console itself has <strong>no Ethernet port</strong>:
        its RJ45 data port is a serial port — use the serial option instead.</li>
    <li>Enter the <strong>IP address and port</strong> of the gateway below.</li>
    <li>Make sure both devices are on the <strong>same network</strong>.</li>
  </ol>
</div>""", unsafe_allow_html=True)

            col_ip, col_port = st.columns([3, 1])
            with col_ip:
                device_ip = st.text_input(
                    "VitalFlow IP address",
                    value=st.session_state.get("last_device_ip", "192.168.1.100"),
                    placeholder="e.g. 192.168.1.100",
                    key="live_ip_input",
                    help="Address of the gateway that publishes the data.",
                )
            with col_port:
                device_port = st.number_input(
                    "Port", value=8080, min_value=1, max_value=65535,
                    key="live_port_input",
                    help="Default: 8080. Check the gateway documentation.",
                )
        else:
            device_ip, device_port = "127.0.0.1", 0
            st.info(
                "Simulation mode generates realistic ECMO data at 1 reading/second. "
                "A gradual pressure rise will trigger the oxygenator thrombosis alert "
                "after ~20 minutes — ideal for testing alerts without a real device."
            )

        # ── Show last connection error ─────────────────────────────────────────
        last_err = st.session_state.get("live_last_error", "")
        if last_err:
            st.markdown(f"""
<div style="background:#FFEBEE;border:1px solid #EF9A9A;border-radius:10px;
            padding:12px 18px;margin-bottom:12px;">
  <strong style="color:#B71C1C;">❌ Connection failed</strong><br>
  <span style="font-size:.88rem;color:#C62828;font-family:monospace;">{last_err}</span><br>
  <span style="font-size:.82rem;color:#7F8C8D;margin-top:4px;display:block;">
    Common causes: wrong IP · device off · cable not connected · firewall blocking port
  </span>
</div>""", unsafe_allow_html=True)

        # ── Start button ──────────────────────────────────────────────────────
        if st.button("▶ Start Live Stream", type="primary",
                     use_container_width=True, key="btn_start_live"):
            st.session_state.live_last_error = ""
            with st.spinner("Starting simulation…" if mode == "simulation" else "Connecting…"):
                try:
                    if mode == "simulation":
                        start_simulated_receiver(db)
                        st.session_state.live_mode = True
                    elif mode == "serial":
                        if not serial_port:
                            raise ValueError("No serial port selected.")
                        start_serial_receiver(db, serial_port, int(serial_baud))
                        st.session_state.live_mode = True
                    else:
                        st.session_state["last_device_ip"] = device_ip
                        start_live_receiver(db, host=device_ip, port=int(device_port))
                        st.session_state.live_mode = True
                except Exception as exc:
                    err = str(exc)
                    if mode == "serial":
                        msg = (f"Cannot start the serial receiver on {serial_port}: {err}. "
                               "Check that the adapter is plugged in and that no other "
                               "program is using the port.")
                    elif "Connection refused" in err:
                        msg = (f"Connection refused at {device_ip}:{device_port}. "
                               "Device reachable but not accepting connections. "
                               "Check port number or device network settings.")
                    elif "timed out" in err or "No route" in err:
                        msg = (f"Cannot reach {device_ip}. "
                               "Check: Is the cable connected? "
                               "Is the IP address correct? "
                               "Are both devices on the same network?")
                    elif "Name or service not known" in err:
                        msg = "Hostname not found. Use an IP address (e.g. 192.168.1.100)."
                    else:
                        msg = err
                    st.session_state.live_last_error = msg
                    st.rerun()
                    return
            st.rerun()
        return

    # ── Stream running — live display ─────────────────────────────────────────
    status_col, stop_col = st.columns([5, 1])
    with status_col:
        rx    = get_live_receiver()
        kind  = ("serial" if isinstance(rx, vser.SerialReceiver)
                 else "sim" if rx.__class__.__name__ == "SimulatedReceiver" else "tcp")
        label = {"sim": "🟢 Simulation active",
                 "serial": "🔵 VitalFlow console — serial link",
                 "tcp": "🌐 Network gateway"}[kind]
        st.markdown(
            f'<div style="background:#E0F7FA;border:1px solid #00BCD4;border-radius:8px;'
            f'padding:8px 16px;font-size:.9rem;font-weight:600;color:#006064;">'
            f'{label} — {buf.row_count:,} records received</div>',
            unsafe_allow_html=True,
        )
    with stop_col:
        if st.button("⏹ Stop", use_container_width=True, key="btn_stop_live"):
            from data_receiver import stop_live_receiver
            stop_live_receiver()
            st.session_state.live_mode = False
            import data_receiver as _dr
            _dr._tcp_receiver = None
            _dr._live_buffer  = None
            _dr._tcp_stop_event = None
            st.rerun()

    refresh_sec = st.select_slider(
        "Auto-refresh", options=[1, 2, 3, 5, 10], value=3,
        format_func=lambda x: f"Every {x}s", key="live_refresh_sel",
    )

    if kind == "serial":
        _serial_status_panel(rx)

    live_df = buf.get_dataframe(last_n=14400)
    if live_df.empty:
        st.info("⏳ Waiting for first data packet…")
        _time.sleep(1)
        st.rerun()
        return

    _cockpit(live_df, "lv", live=True)
    with st.expander("Current readings", expanded=False):
        _kpi_row(live_df, "Current Readings")
    if kind == "serial":
        _console_info_panel(rx)

    # Safe auto-rerun
    _time.sleep(refresh_sec)
    st.rerun()


# ─────────────────────────────────────────────────────────────────────────────
# SHARED RENDERING  — used by BOTH the CSV dashboard and the Live monitor
# so the same data always produces the same picture and the same alerts.
# ─────────────────────────────────────────────────────────────────────────────

SEV_SORT = {"CRITICAL": 0, "HIGH": 1, "MODERATE": 2, "LOW": 3}
SEV_ICON = {"CRITICAL": "🔴", "HIGH": "🟠", "MODERATE": "🟡", "LOW": "🔵"}
SEV_BG   = {"CRITICAL": "#FFEBEE", "HIGH": "#FFF3E0", "MODERATE": "#FFFDE7", "LOW": "#E3F2FD"}
SEV_BDR  = {"CRITICAL": "#EF9A9A", "HIGH": "#FFCC80", "MODERATE": "#FFF176", "LOW": "#90CAF9"}


def _gap_axes(fig, recs: list, rows: int) -> None:
    """Collapse the empty time between recordings and mark where each one starts."""
    if len(recs) < 2:
        return
    fmt = "%Y-%m-%d %H:%M:%S.%f"
    breaks = [
        dict(bounds=[s.strftime(fmt), e.strftime(fmt)], pattern="")
        for s, e in pp.gap_bounds(recs)
    ]
    fig.update_xaxes(rangebreaks=breaks)
    for rec in recs[1:]:
        for r in range(1, rows + 1):
            fig.add_vline(x=rec["start"].strftime(fmt), line_width=1,
                          line_dash="dot", line_color=C["subtle"], row=r, col=1)


def _trend_figure(df: pd.DataFrame, cols: list, row_h: int = 210) -> go.Figure:
    """
    One figure for every source: a line per parameter (no dots) and, underneath,
    a single strip showing when a device alarm was active.
    """
    d = pp.prepare_timeseries(df)
    recs = pp.find_recordings(d)
    d = pp.insert_gap_breaks(d)
    has_alarm = "alarm_active" in d.columns and (d["alarm_active"].fillna(0) > 0).any()
    n = len(cols)
    rows = n + (1 if has_alarm else 0)
    titles = [YAXIS_LABELS.get(c, DISPLAY_LABELS.get(c, c)) for c in cols]
    heights = [1.0] * n
    if has_alarm:
        titles.append("Device alarm")
        heights.append(0.25)
    fig = make_subplots(
        rows=rows, cols=1, shared_xaxes=True, row_heights=heights,
        subplot_titles=titles, vertical_spacing=max(0.04, min(0.10, 0.45 / rows)),
    )
    for ann in fig.layout.annotations:
        ann.font = dict(size=14, color=C["primary"])
        ann.x = 0
        ann.xanchor = "left"

    for i, col in enumerate(cols, start=1):
        y = d[col]
        _measurement_trace(fig, d["timestamp"], y, name=DISPLAY_LABELS.get(col, col),
                           row=i, col=1)
        # A recording with a single sample would draw nothing: show only those.
        lone = y.notna() & y.shift(1).isna() & y.shift(-1).isna()
        if lone.any():
            fig.add_trace(go.Scatter(
                x=d.loc[lone, "timestamp"], y=y[lone], mode="markers",
                marker=dict(size=5, color=C["accent"]), showlegend=False,
                hoverinfo="skip"), row=i, col=1)
        fig.update_yaxes(showgrid=True, gridcolor=C["grid"], tickfont=dict(size=12),
                         row=i, col=1)

    if has_alarm:
        fig.add_trace(go.Scatter(
            x=d["timestamp"], y=d["alarm_active"].fillna(0).clip(0, 1),
            mode="lines", line=dict(width=0, shape="hv"), fill="tozeroy",
            fillcolor=C["alarm"], name="Device alarm active", showlegend=False,
        ), row=rows, col=1)
        fig.update_yaxes(range=[0, 1], showticklabels=False, showgrid=False,
                         row=rows, col=1)

    fig.update_xaxes(showgrid=True, gridcolor=C["grid"], tickfont=dict(size=12))
    fig.update_xaxes(title_text="Time", row=rows, col=1)
    _gap_axes(fig, recs, rows)
    fig.update_layout(**CHART_BASE_SUB, height=max(260, row_h * n + (70 if has_alarm else 0) + 70),
                      showlegend=False, hovermode="x unified")
    return fig


def _trend_controls(df: pd.DataFrame, key: str, live: bool = False) -> pd.DataFrame:
    """Recording + time-window selectors (identical options for CSV and Live)."""
    d = pp.prepare_timeseries(df)
    if d.empty:
        return d
    recs = pp.find_recordings(d)
    c1, c2 = st.columns(2)
    one_rec = len(recs) == 1
    if len(recs) > 1:
        labels = ["All recordings"] + [pp.recording_label(i, r) for i, r in enumerate(recs)]
        with c1:
            pick = st.selectbox("Recording", labels, key=key + "_rec",
                                help="A log with pauses is split into continuous recordings. "
                                     "The empty time between them is not drawn.")
        if pick != "All recordings":
            r = recs[labels.index(pick) - 1]
            d = d[(d["timestamp"] >= r["start"]) & (d["timestamp"] <= r["end"])]
            one_rec = True
    if one_rec:
        span = (d["timestamp"].max() - d["timestamp"].min()).total_seconds()
        opts = pp.window_options(span, live)
        with c2:
            names = [o[0] for o in opts]
            default = 0 if live else len(names) - 1
            label = st.selectbox("Time window", names, index=default, key=key + "_win")
        d = pp.apply_window(d, dict(opts)[label])
    return d



def _plot(fig, key: str | None = None) -> None:
    """st.plotly_chart with a guaranteed-unique element key (avoids DuplicateElementId)."""
    n = st.session_state.get("_plot_ctr", 0) + 1
    st.session_state["_plot_ctr"] = n
    st.plotly_chart(fig, use_container_width=True, key=f"plot_{n}" if key is None else f"{key}_{n}")

def _trend_section(df: pd.DataFrame, cols: list, key: str, live: bool = False,
                   row_h: int = 210) -> None:
    view = _trend_controls(df, key, live)
    cols = [c for c in cols if c in view.columns and view[c].notna().any()]
    if view.empty or not cols:
        st.info("No data to plot in this selection.")
        return
    _plot(_trend_figure(view, cols, row_h))


def _run_rules(df: pd.DataFrame, save_kwargs: Optional[dict] = None):
    """Rules always see 1 sample/min, whatever the source (see plot_prep.normalize_rate)."""
    return run_all_rules(pp.normalize_rate(df), save_kwargs=save_kwargs)


def _kpi_row(df: pd.DataFrame, heading: str) -> None:
    """Latest values with the SAME limits (clinical_rules.THRESHOLDS) for CSV and Live."""
    d = pp.prepare_timeseries(df)
    if d.empty:
        return
    last = d.iloc[-1]
    st.markdown(f"### {heading}")
    st.caption(f"Latest sample: {last['timestamp']:%d %b %Y %H:%M:%S}")
    k = st.columns(4)

    def _one(w, label, col, unit, fmt, hi=None, lo=None):
        try:
            val = float(last.get(col))
        except (TypeError, ValueError):
            val = float("nan")
        if val != val:
            w.metric(label, "—")
            return
        delta, dc = None, "off"
        if hi is not None and val > hi:
            delta, dc = f"above {hi:g} {unit}", "inverse"
        elif lo is not None and val < lo:
            delta, dc = f"below {lo:g} {unit}", "inverse"
        w.metric(label, f"{val:{fmt}} {unit}", delta=delta, delta_color=dc)

    _one(k[0], "Blood Flow", "flow_rate_lpm", "L/min", ".2f", lo=TH["flow_low_lpm"])
    _one(k[1], "ΔPressure", "pressure_delta_mmhg", "mmHg", ".1f", hi=TH["delta_high_mmhg"])
    _one(k[2], "Post-oxy SatO₂", "sat_post_pct", "%", ".1f", lo=TH["sat_post_low_pct"])
    _one(k[3], "Pump Speed", "pump_speed_rpm", "RPM", ".0f")


def _alert_cards(enriched: pd.DataFrame, summaries: list, scope: str) -> None:
    """Rule cards: ACTIVE NOW / last seen, severity, events. Same for CSV and Live."""
    fired = sorted([s for s in summaries if s["events"] > 0],
                   key=lambda s: SEV_SORT.get(s["severity"], 9))
    clear = [s for s in summaries if s["events"] == 0]
    if not fired:
        st.success("✅ No clinical rule fired in this " + scope + ".")
    for s in fired:
        col = "alert_" + s["rule"]
        sev = s["severity"]
        color = SEVERITY_COLORS.get(sev, "#888")
        status = "—"
        now = False
        if col in enriched.columns and "timestamp" in enriched.columns:
            mask = enriched[col].fillna(False).astype(bool)
            now = bool(mask.iloc[-1])
            if mask.any():
                status = "ACTIVE NOW" if now else "last seen " + enriched.loc[mask, "timestamp"].max().strftime("%d %b %H:%M")
        weight = "800" if now else "600"
        pct = min(max(float(s["rate_pct"]), 0.0), 100.0)
        html = (
            '<div style="background:' + SEV_BG.get(sev, "#F5F5F5") + ';border:1px solid '
            + SEV_BDR.get(sev, "#ddd") + ';border-radius:10px;padding:10px 16px;margin-bottom:8px;">'
            + SEV_ICON.get(sev, "") + ' <strong style="color:' + color + ';">' + s["label"] + '</strong>'
            + '<span style="float:right;font-size:.78rem;color:' + color + ';font-weight:' + weight
            + ';border:1px solid ' + color + ';border-radius:20px;padding:1px 8px;">'
            + sev + ' · ' + status + '</span><br>'
            + '<span style="font-size:.85rem;color:#546E7A;">' + s["description"] + '</span><br>'
            + '<span style="font-size:.78rem;color:#78909C;">' + f"{s['events']:,} events · {pct:.1f}% of {scope}"
            + ' · 📖 ' + s["reference"] + '</span>'
            + '<div style="height:4px;background:#ECEFF1;border-radius:2px;margin-top:6px;">'
            + '<div style="height:4px;width:' + f"{pct:.1f}" + '%;background:' + color + ';border-radius:2px;"></div></div>'
            + '</div>'
        )
        st.markdown(html, unsafe_allow_html=True)
    if clear:
        with st.expander(f"✅ {len(clear)} rules with no events (all clear)", expanded=False):
            for s in clear:
                st.markdown(SEV_ICON.get(s["severity"], "⚪") + " **" + s["label"] + "** — "
                            + s["description"])


LEVEL_COL = {"LOW": "#2E7D32", "MODERATE": "#EF6C00", "HIGH": "#C62828",
             "BASELINE": "#546E7A", "n/a": "#90A4AE", "OFF": "#90A4AE"}
LEVEL_BG = {"LOW": "#E8F5E9", "MODERATE": "#FFF3E0", "HIGH": "#FFEBEE",
            "BASELINE": "#ECEFF1", "n/a": "#F5F5F5", "OFF": "#F5F5F5"}
TREND_ARROW = {"rising": "▲ rising", "falling": "▼ falling", "steady": "→ steady"}


def _risk_card(w, title: str, big: str, lvl: str, line1: str, line2: str) -> None:
    col = LEVEL_COL.get(lvl, "#546E7A")
    html = (
        '<div style="background:' + LEVEL_BG.get(lvl, "#F5F5F5") + ';border:2px solid ' + col
        + ';border-radius:14px;padding:14px 16px;min-height:160px;margin-bottom:4px;">'
        + '<div style="font-size:.85rem;font-weight:700;color:#37474F;">' + title + '</div>'
        + '<div style="font-size:2.1rem;font-weight:800;color:' + col + ';line-height:1.15;">' + big + '</div>'
        + '<div style="font-size:.95rem;font-weight:700;color:' + col + ';">' + lvl + '</div>'
        + '<div style="font-size:.80rem;color:#455A64;margin-top:4px;">' + line1 + '</div>'
        + '<div style="font-size:.74rem;color:#78909C;">' + line2 + '</div></div>'
    )
    w.markdown(html, unsafe_allow_html=True)


def _chip(w, title: str, lvl: str, detail: str) -> None:
    col = LEVEL_COL.get(lvl, "#546E7A")
    w.markdown(
        '<div style="border-left:6px solid ' + col + ';background:' + LEVEL_BG.get(lvl, "#F5F5F5")
        + ';border-radius:8px;padding:8px 10px;min-height:78px;">'
        + '<div style="font-size:.72rem;color:#546E7A;font-weight:700;">' + title + '</div>'
        + '<div style="font-size:1.05rem;font-weight:800;color:' + col + ';">' + lvl + '</div>'
        + '<div style="font-size:.72rem;color:#607D8B;">' + detail + '</div></div>',
        unsafe_allow_html=True)


def _cockpit(df: pd.DataFrame, key: str, live: bool = False) -> None:
    """ONE screen for CSV and Live: three risks, status, one chart."""
    norm = pp.normalize_rate(df)
    if norm.empty or len(norm) < 15:
        st.info("Waiting for enough data (about 15 minutes of device log)…")
        return
    res = ri.assess(norm)

    # Demo / bench circuits (water, room temperature, odd saturations) make the
    # physiological checks meaningless: let the user switch them off (auto-detected).
    run = norm["pump_speed_rpm"].fillna(0) > ri.TH["pump_idle_rpm"] if "pump_speed_rpm" in norm.columns else None
    temps = norm["temp_post_c"][run] if (run is not None and "temp_post_c" in norm.columns) else pd.Series(dtype=float)
    auto_bench = bool(len(temps.dropna()) > 5 and temps.median() < 30.0)
    bench = st.toggle(
        "Demo / bench circuit: ignore temperature and saturation checks", value=auto_bench,
        key=key + "_bench",
        help="Switch on when the console runs a test loop or simulator (no patient): the "
             "temperature and post-oxygenator SatO2 values are then not physiological. "
             + ("Switched on automatically: median temperature while pumping is below 30 °C." if auto_bench else ""))
    if bench:
        for k in ("gas", "temperature"):
            res[k]["level"] = "OFF"
    clot, cav = res["clot"], res["cavitation"]
    others = [res[k] for k in ("gas", "lowflow", "instability", "temperature", "alarms")]

    # visual order: banner, three cards, indicator row, optional inputs
    banner_c = st.container()
    cards_c = st.container()
    chips_c = st.container()
    inputs_c = st.container()
    inputs_c.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)

    factors = {}
    with inputs_c.expander("🧠 Optional clinical inputs for the brain-injury estimate", expanded=False):
        st.caption("Not in the device log. Tick what applies; each factor multiplies the registry "
                   "base risk by its published odds ratio.")
        c = st.columns(3)
        keys = ["low_pp", "hemolysis", "arrest", "arrhythmia", "rrt"]
        for i, f in enumerate(keys):
            factors[f] = c[i % 3].checkbox(ri.FACTOR_LABELS[f], key=key + "_nf_" + f)
    factors["circuit_failure"] = bool(clot.get("available") and clot["level"] == "HIGH")
    neuro = ri.neuro_estimate(factors)

    # status banner: say WHICH indicators drive it
    live_ind = [r for r in [clot, cav] + others if r.get("available") and r["level"] not in ("OFF", "n/a")]
    high = [r["title"] for r in live_ind if r["level"] == "HIGH"]
    mod = [r["title"] for r in live_ind if r["level"] == "MODERATE"]
    worst = "HIGH" if high else "MODERATE" if mod else "LOW"
    if high:
        msg = "Attention – HIGH: " + ", ".join(high) + (" · MODERATE: " + ", ".join(mod) if mod else "")
    elif mod:
        msg = "Watch – MODERATE: " + ", ".join(mod)
    else:
        msg = "All indicators low"
    last_t = norm["timestamp"].iloc[-1]
    banner_c.markdown(
        '<div style="background:' + LEVEL_COL[worst] + ';color:white;border-radius:10px;'
        'padding:10px 16px;font-weight:700;margin:4px 0 14px;">' + msg
        + '<span style="float:right;font-weight:500;opacity:.9;">'
        + ("live · " if live else "file · ") + last_t.strftime("%d %b %Y %H:%M") + '</span></div>',
        unsafe_allow_html=True)

    c1, c2, c3 = cards_c.columns(3, gap="medium")

    def _sub(r):
        if live:
            return "Trend " + TREND_ARROW[r["trend"]]
        return ("Peak " + f"{r['peak']:.0f}" + " on " + r["peak_time"].strftime("%d %b %H:%M")
                + " · moderate or higher " + f"{r['pct_high']:.0f}% of the time")

    if clot.get("available"):
        _risk_card(c1, "🩸 CLOT RISK (oxygenator / circuit)", f"{clot['score']:.0f}/100", clot["level"],
                   "Main signal: " + clot["driver"], _sub(clot))
    if cav.get("available"):
        _risk_card(c2, "🌀 CAVITATION / SUCTION RISK (indirect)", f"{cav['score']:.0f}/100", cav["level"],
                   "Main signal: " + cav["driver"], _sub(cav))
    a = neuro["abi"]
    _risk_card(c3, "🧠 BRAIN-INJURY RISK (registry-based)", f"{a['p'] * 100:.0f}%", neuro["level"],
               f"Any injury (base {a['base'] * 100:.0f}%) x{a['ratio']:.1f} · haemorrhage "
               f"{neuro['ich']['p'] * 100:.1f}% (base {neuro['ich']['base'] * 100:.1f}%)"
               + (" · circuit failure counted" if factors["circuit_failure"] else ""),
               "VA-ECMO cardiogenic shock, adults. Not a stroke prediction.")

    # all other predictors of alarms: one compact, aligned traffic-light row
    chips_c.markdown('<div style="height:12px"></div>', unsafe_allow_html=True)
    for w, r in zip(chips_c.columns(len(others), gap="small"), others):
        if not r.get("available"):
            _chip(w, r["title"], "n/a", "no data in the log")
            continue
        if r["level"] == "OFF":
            _chip(w, r["title"], "OFF", "bench / demo circuit")
            continue
        _chip(w, r["title"], r["level"], (f"{r['score']:.0f}/100 · " + r["driver"]) if r["level"] != "LOW"
              else f"{r['score']:.0f}/100")

    with st.expander("ℹ️ How to read these numbers", expanded=False):
        st.markdown(
            "- **All 0-100 values** (clot, cavitation, gas exchange, low flow, flow instability, temperature, device alarms) are transparent *indices*, not probabilities: 0-33 low, "
            "34-65 moderate, 66+ high. They follow the trends described by ELSO (circuit guideline) "
            "and Zakhary et al. 2020; ELSO gives no numeric cut-offs, so the scale is heuristic and "
            "not validated.\n"
            "- **Cavitation** cannot be measured: the device log has no inlet pressure. The index "
            "uses loss of flow per RPM and unstable flow.\n"
            "- **Brain injury** cannot be computed from the device. The % starts from the ELSO-registry "
            "incidence (any ABI 11.1%, CNS ischaemia 6.2%, ICH 3.2%) and multiplies adjusted odds "
            "ratios of the factors you tick (Kalra et al., 2023 preprint, not peer reviewed). "
            "Circuit failure counts only for haemorrhage and is set automatically when the clot index is HIGH.\n"
            "- Research / demo only. Not validated for clinical decisions.")
        rows = []
        for k, v in neuro.items():
            if k == "level":
                continue
            rows.append({"Outcome": v["label"], "Registry base": f"{v['base'] * 100:.1f}%",
                         "Estimate": f"{v['p'] * 100:.1f}%"})
        st.table(pd.DataFrame(rows))

    st.markdown("#### Trends")
    _trend_section(df, DEFAULT_TREND_PARAMS, key=key + "_tr", live=live, row_h=170 if live else 190)

    # risk-over-time (file only: where was it high?)
    if not live:
        with st.expander("📈 Risk indices over time", expanded=False):
            fig = go.Figure()
            palette = ["#C62828", "#1565C0", "#2E7D32", "#6A1B9A", "#EF6C00", "#00838F", "#546E7A"]
            for (name, r), colr in zip([(v["title"], v) for v in res.values()], palette):
                if r.get("available"):
                    t = pp.insert_gap_breaks(pd.DataFrame({"timestamp": r["series_time"], "v": r["series"].values}))
                    fig.add_trace(go.Scatter(x=t["timestamp"], y=t["v"], mode="lines", name=name,
                                             line=dict(width=2, color=colr)))
            fig.add_hline(y=33, line_dash="dot", line_color="#90A4AE")
            fig.add_hline(y=66, line_dash="dot", line_color="#90A4AE")
            fig.update_layout(**CHART_BASE_SUB, height=280, yaxis=dict(range=[0, 100], title="Index 0-100"),
                              legend=dict(orientation="h", y=-0.2))
            _gap_axes(fig, pp.find_recordings(norm), 1)
            _plot(fig)

    st.markdown("#### Active alerts")
    enriched, summaries = run_all_rules(norm)
    if bench:
        summaries = [x for x in summaries if x["rule"] not in ("thermal_alert", "oxygenator_failure")]
        st.caption("Bench / demo mode: temperature and oxygenator gas-exchange rules are hidden.")
    _alert_cards(enriched, summaries, "buffer" if live else "session")


# Tab: Overview  (v3 — restructured layout, better KPIs, cleaner sparklines)
# ─────────────────────────────────────────────────────────────────────────────

def _tab_overview(meas_df: pd.DataFrame, alarm_df: pd.DataFrame) -> None:
    summary     = compute_summary(meas_df)
    alarm_count = summary.get("alarm_events", 0)
    total       = summary.get("total_records", 1)

    # ── Row 1: 4 KPI cards ────────────────────────────────────────────────────
    st.markdown("## Session at a Glance")
    k = st.columns(4)
    k[0].metric(
        "Session Duration",
        f"{int(summary['duration_minutes'])} min" if summary.get("duration_minutes") else "—",
        help="Total time from first to last recorded measurement.",
    )
    k[1].metric(
        "Total Measurements",
        f"{summary.get('total_records', 0):,}",
        help="Number of data points recorded by the device.",
    )
    k[2].metric(
        "Alarm Events",
        f"{alarm_count:,}",
        delta=f"{_alarm_rate(alarm_count, total)} of session" if alarm_count else "None recorded",
        delta_color="inverse" if alarm_count else "off",
        help="Number of time points with at least one active device alarm.",
    )
    avg_flow = summary.get("flow_rate_lpm_mean")
    k[3].metric(
        "Average Blood Flow",
        f"{avg_flow:.2f} L/min" if avg_flow else "—",
        help="Mean blood flow rate recorded over the entire session.",
    )

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Row 2: Primary vitals (same chart as Live) ────────────────────────────
    if "timestamp" in meas_df.columns and meas_df["timestamp"].notna().any():
        _kpi_row(meas_df, "Last Recorded Values")
        st.markdown("## Primary Vitals")
        _note(
            "Blood flow, oxygenator pressure difference, saturation and pump speed. "
            "The red strip underneath shows when a device alarm was active. "
            "Pauses between recordings are not drawn; a dotted line marks where a new recording starts."
        )
        _trend_section(meas_df, DEFAULT_TREND_PARAMS, key="ov", row_h=190)

    # ── Row 3: Statistics table ───────────────────────────────────────────────
    with st.expander("📋 Full Measurement Statistics Table", expanded=False):
        st.caption(
            "Mean, minimum, maximum, and standard deviation for each parameter. "
            "Data Coverage shows what fraction of records had a valid sensor signal."
        )
        stat_rows = []
        for c in MEASUREMENT_COLS:
            if c not in meas_df.columns or meas_df[c].dropna().empty:
                continue
            s = meas_df[c].dropna()
            stat_rows.append({
                "Parameter":     DISPLAY_LABELS.get(c, c),
                "Mean":          f"{s.mean():.1f}",
                "Min":           f"{s.min():.1f}",
                "Max":           f"{s.max():.1f}",
                "Std Dev":       f"{s.std():.1f}",
                "Data Coverage": f"{100 * len(s) / len(meas_df):.0f}%",
            })
        if stat_rows:
            st.dataframe(
                pd.DataFrame(stat_rows).set_index("Parameter"),
                use_container_width=True,
                height=min(80 + 38 * len(stat_rows), 420),
            )


# ─────────────────────────────────────────────────────────────────────────────
# Tab: Vital Trends  (v3 — better defaults, alarm shading, axis units)
# ─────────────────────────────────────────────────────────────────────────────

def _tab_trends(meas_df: pd.DataFrame, alarm_df: pd.DataFrame) -> None:
    st.markdown("## Vital Trends Over Time")

    if "timestamp" not in meas_df.columns or meas_df["timestamp"].isna().all():
        st.warning("No time information available for this session.")
        return

    available = [c for c in MEASUREMENT_COLS if c in meas_df.columns and meas_df[c].notna().any()]
    if not available:
        st.warning("No measurement data available.")
        return

    _note(
        "Each panel shows how a parameter changed over the session. "
        "Gaps in the line indicate periods when the sensor signal was unavailable. "
        "The red strip underneath shows when a device alarm was active."
    )

    label_to_col = {DISPLAY_LABELS.get(c, c): c for c in available}

    # Smart defaults: pick the most clinically relevant available parameters
    default_labels = [
        DISPLAY_LABELS.get(c, c) for c in DEFAULT_TREND_PARAMS if c in available
    ][:4] or list(label_to_col.keys())[:3]

    selected_labels = st.multiselect(
        "Parameters to display  (select 1–4 for best readability)",
        options=list(label_to_col.keys()),
        default=default_labels,
        help="Choose parameters to display as time-series plots.",
    )

    if not selected_labels:
        st.info("Select at least one parameter above.")
        return

    selected_cols = [label_to_col[l] for l in selected_labels]
    _trend_section(meas_df, selected_cols, key="tr")

    # Alarm limit bands — advanced, hidden by default
    with st.expander("⚙️ Advanced — Show configured alarm limit bands", expanded=False):
        st.caption(
            "Dashed red lines mark the alarm thresholds configured on the device. "
            "Readings outside these lines triggered an alarm."
        )
        _render_limits_overlay(meas_df, selected_cols)


def _render_limits_overlay(meas_df: pd.DataFrame, cols: list[str]) -> None:
    LIMIT_PAIRS = {
        "flow_rate_lpm":     ("alarm_flow_low_lpm",       "alarm_flow_high_lpm"),
        "pressure_pre_mmhg": ("alarm_pressure_pre_low",   "alarm_pressure_pre_high"),
        "pressure_post_mmhg":("alarm_pressure_post_low",  "alarm_pressure_post_high"),
        "sat_pre_pct":       ("alarm_sat_pre_low",        "alarm_sat_pre_high"),
        "temp_post_c":       ("alarm_temp_post_low",      "alarm_temp_post_high"),
    }
    for col in cols:
        if col not in LIMIT_PAIRS or col not in meas_df.columns:
            continue
        low_col, high_col = LIMIT_PAIRS[col]
        label = DISPLAY_LABELS.get(col, col)
        y_label = YAXIS_LABELS.get(col, label)

        fig = _base_fig(
            title=f"{label} — with alarm limits",
            xaxis_title="Time", yaxis_title=y_label,
            height=280,
        )
        _measurement_trace(fig, meas_df["timestamp"], meas_df[col], name="Measured")

        for lim_col, lim_name in [(low_col, "Low limit"), (high_col, "High limit")]:
            if lim_col in meas_df.columns and meas_df[lim_col].notna().any():
                lim_val = meas_df[lim_col].median()
                fig.add_hline(
                    y=lim_val, line_dash="dot",
                    line_color=C["alarm"], line_width=1.5,
                    annotation_text=f"{lim_name}: {lim_val:.1f}",
                    annotation_position="right",
                    annotation_font=dict(size=12, color=C["alarm"]),
                )
        _plot(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Tab: Distributions  (v3 — larger fonts, better axis labels)
# ─────────────────────────────────────────────────────────────────────────────

def _tab_distributions(meas_df: pd.DataFrame) -> None:
    st.markdown("## Value Distributions")
    _note(
        "These charts show how frequently each parameter was recorded at different levels "
        "during the session. The dashed line marks the session average. "
        "A narrow distribution indicates a stable, well-controlled parameter."
    )

    available = [c for c in MEASUREMENT_COLS if c in meas_df.columns and meas_df[c].notna().any()]
    if not available:
        st.warning("No measurement data available.")
        return

    c1, c2 = st.columns(2)
    for idx, col in enumerate(available):
        values = meas_df[col].dropna()
        label  = DISPLAY_LABELS.get(col, col)
        y_lbl  = YAXIS_LABELS.get(col, label)
        mean_v = values.mean()

        fig = _base_fig(
            title=f"Distribution — {label}",
            xaxis_title=y_lbl,
            yaxis_title="Number of Readings",
            height=300,
        )
        fig.add_trace(go.Histogram(
            x=values, nbinsx=30,
            marker_color=C["accent"], marker_line_color="white",
            marker_line_width=0.5, opacity=0.85,
            name=label,
        ))
        fig.add_vline(
            x=mean_v, line_dash="dash",
            line_color=C["primary"], line_width=2,
            annotation_text=f"Avg: {mean_v:.1f}",
            annotation_position="top right",
            annotation_font=dict(size=13, color=C["primary"]),
        )
        fig.update_layout(showlegend=False, margin=dict(l=55, r=20, t=55, b=60))

        (c1 if idx % 2 == 0 else c2).plotly_chart(fig, use_container_width=True)

    with st.expander("📐 Advanced — Parameter Correlation Matrix", expanded=False):
        st.caption(
            "Shows how strongly each pair of parameters moves together. "
            "Values near +1 mean they rise and fall together; near −1 means opposite; "
            "near 0 means no consistent relationship."
        )
        corr_cols = [c for c in available if meas_df[c].nunique() > 1]
        if len(corr_cols) >= 2:
            corr   = meas_df[corr_cols].corr()
            labels = [DISPLAY_LABELS.get(c, c) for c in corr_cols]
            fig_c  = px.imshow(
                corr.values, x=labels, y=labels,
                color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                text_auto=".2f", aspect="auto",
            )
            fig_c.update_layout(
                plot_bgcolor="white",
                paper_bgcolor="white",
                margin=dict(l=60, r=40, t=60, b=60),
                height=460,
            )
            fig_c.update_traces(textfont_size=12)
            _plot(fig_c)


# ─────────────────────────────────────────────────────────────────────────────
# Tab: Alarms  (v3 — timeline primary, clear markers, details in expander)
# ─────────────────────────────────────────────────────────────────────────────

def _tab_alarms(alarm_df: pd.DataFrame, meas_df: pd.DataFrame) -> None:
    st.markdown("## Alarm Review")

    alarm_count = len(alarm_df)
    total       = len(meas_df)

    if alarm_df.empty:
        st.success(
            "✅ **No alarm events were recorded** during the selected time window. "
            "All device parameters remained within configured limits."
        )
        return

    # ── KPI row ───────────────────────────────────────────────────────────────
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Alarm Events", f"{alarm_count:,}",
              help="Number of time points where at least one alarm was active.")
    k2.metric("Alarm Coverage", _alarm_rate(alarm_count, total),
              help="Fraction of the session during which an alarm was active.")
    if "alarm_type" in alarm_df.columns:
        k3.metric("Alarm Categories", alarm_df["alarm_type"].nunique())
    k4.metric("Non-alarm Periods",
              _alarm_rate(total - alarm_count, total),
              help="Fraction of the session with no active alarm.")

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Primary: alarm timeline overlaid on flow rate ─────────────────────────
    st.markdown("### Alarm Timeline")
    _note("Blood flow with the red strip showing when a device alarm was active "
          "(same chart as the Live monitor).")
    if "timestamp" in meas_df.columns and meas_df["timestamp"].notna().any():
        _trend_section(meas_df, ["flow_rate_lpm"], key="al", row_h=260)

    # ── Alarm type breakdown ──────────────────────────────────────────────────
    if "alarm_type" in alarm_df.columns:
        st.markdown("### Alarm Type Breakdown")
        _note("Total number of events per alarm category during this session.")

        counts = alarm_df["alarm_type"].value_counts().reset_index()
        counts.columns = ["alarm_type", "Events"]
        counts["Alarm Category"] = counts["alarm_type"].replace({
            "overall":   "General Alarm",
            "bubble":    "Bubble / Air Alarm",
            "technical": "Technical Fault",
        })

        fig_b = _base_fig(
            title="Alarm Events by Category",
            xaxis_title="Alarm Category",
            yaxis_title="Number of Events",
            height=300,
        )
        for i, row in counts.iterrows():
            fig_b.add_trace(go.Bar(
                x=[row["Alarm Category"]],
                y=[row["Events"]],
                text=[row["Events"]],
                textposition="outside",
                textfont=dict(size=14, color=C["primary"]),
                marker_color=C["alarm"],
                name=row["Alarm Category"],
                showlegend=False,
            ))
        fig_b.update_layout(margin=dict(l=55, r=20, t=60, b=70))
        _plot(fig_b)

    # ── Detailed log in expander ──────────────────────────────────────────────
    with st.expander("📋 Detailed Alarm Log — all events (Advanced)", expanded=False):
        st.caption("Full timestamped record of every alarm event.")
        display = alarm_df.rename(columns={
            "timestamp":   "Date & Time",
            "case_id":     "Case",
            "alarm_type":  "Alarm Category",
            "alarm_value": "Device Code",
        }, errors="ignore")
        if "Alarm Category" in display.columns:
            display["Alarm Category"] = display["Alarm Category"].replace({
                "overall": "General", "bubble": "Bubble / Air", "technical": "Technical",
            })
        st.dataframe(display, use_container_width=True, height=340)


# ─────────────────────────────────────────────────────────────────────────────
# Tab: Case Comparison  (v3 — consistent chart style, clearer overlay)
# ─────────────────────────────────────────────────────────────────────────────

def _tab_compare(
    db: VFDatabase,
    selected_ids: list[int],
    sessions_df: pd.DataFrame,
) -> None:
    st.markdown("## Case Comparison")

    if len(selected_ids) < 2:
        st.info(
            "Select at least 2 cases in the sidebar panel (under **Cases for Comparison**) "
            "to enable side-by-side analysis."
        )
        return

    _note(
        "Side-by-side comparison of key metrics and overlaid trend charts across the selected cases. "
        "Each case is shown in a distinct colour. Use the sidebar to add or remove cases."
    )

    # ── Summary table ─────────────────────────────────────────────────────────
    st.markdown("### Summary Metrics per Case")

    compare_rows = []
    for sid in selected_ids:
        srow = sessions_df[sessions_df["session_id"] == sid].iloc[0]
        mdf  = db.get_measurements(sid)
        s    = compute_summary(mdf)
        row: dict = {
            "Case":            f"Case {srow['case_id']}",
            "File":            srow["filename"],
            "Duration (min)":  s.get("duration_minutes", "—"),
            "Records":         s.get("total_records", 0),
            "Alarm Events":    s.get("alarm_events", 0),
            "Alarm Rate":      _alarm_rate(s.get("alarm_events", 0), s.get("total_records", 1)),
        }
        for col in ["flow_rate_lpm", "pressure_delta_mmhg", "sat_pre_pct", "pump_speed_rpm"]:
            mean_val = s.get(f"{col}_mean")
            row[DISPLAY_LABELS.get(col, col)] = f"{mean_val:.1f}" if mean_val else "—"
        compare_rows.append(row)

    st.dataframe(
        pd.DataFrame(compare_rows).set_index("Case"),
        use_container_width=True,
    )

    st.markdown('<hr class="section-divider">', unsafe_allow_html=True)

    # ── Overlay trend ─────────────────────────────────────────────────────────
    st.markdown("### Trend Overlay — One Parameter Across Cases")
    _note(
        "Each case is plotted in a different colour. "
        "When 'Normalize time' is on, the x-axis shows session progress (0–100%) "
        "so cases of different lengths can be compared side-by-side."
    )

    available_cols = []
    for sid in selected_ids:
        mdf = db.get_measurements(sid)
        for col in MEASUREMENT_COLS:
            if col in mdf.columns and mdf[col].notna().any() and col not in available_cols:
                available_cols.append(col)

    if not available_cols:
        st.warning("No shared measurement columns found.")
        return

    label_to_col = {DISPLAY_LABELS.get(c, c): c for c in available_cols}
    ctrl_l, ctrl_r = st.columns([3, 2])
    with ctrl_l:
        chosen_label = st.selectbox(
            "Parameter to compare", options=list(label_to_col.keys()), key="compare_param",
        )
    with ctrl_r:
        use_normalized = st.checkbox(
            "Normalize time axis (0–100%)", value=True,
            help="Aligns sessions of different lengths.",
        )

    chosen_col = label_to_col[chosen_label]
    y_lbl      = YAXIS_LABELS.get(chosen_col, chosen_label)
    x_lbl      = "Session Progress (%)" if use_normalized else "Elapsed Time (min)"

    fig = _base_fig(
        title=f"{chosen_label} — Across Cases",
        xaxis_title=x_lbl,
        yaxis_title=y_lbl,
        height=400,
    )

    for i, sid in enumerate(selected_ids):
        srow  = sessions_df[sessions_df["session_id"] == sid].iloc[0]
        mdf   = db.get_measurements(sid)
        color = SESSION_COLORS[i % len(SESSION_COLORS)]

        if chosen_col not in mdf.columns or mdf[chosen_col].isna().all():
            continue
        if "timestamp" not in mdf.columns:
            continue

        mdf       = mdf.sort_values("timestamp").dropna(subset=["timestamp"])
        elapsed   = (mdf["timestamp"] - mdf["timestamp"].min()).dt.total_seconds() / 60
        x_vals    = (elapsed / elapsed.max() * 100) if use_normalized else elapsed

        fig.add_trace(go.Scatter(
            x=x_vals, y=mdf[chosen_col],
            mode="lines", name=f"Case {srow['case_id']}",
            line=dict(width=2.2, color=color),
            connectgaps=False,
        ))

    fig.update_layout(
        legend=dict(orientation="h", y=-0.18, x=0, font=dict(size=13)),
    )
    _plot(fig)

    # ── Alarm rate bar ────────────────────────────────────────────────────────
    st.markdown("### Alarm Rate per Case")
    _note("Percentage of each session during which at least one device alarm was active.")

    alarm_rows = []
    for i, sid in enumerate(selected_ids):
        srow    = sessions_df[sessions_df["session_id"] == sid].iloc[0]
        mdf     = db.get_measurements(sid)
        n_alarm = int(mdf["alarm_active"].sum()) if "alarm_active" in mdf.columns else 0
        alarm_rows.append({
            "Case":         f"Case {srow['case_id']}",
            "Alarm Rate":   round(n_alarm / max(len(mdf), 1) * 100, 1),
            "color":        SESSION_COLORS[i % len(SESSION_COLORS)],
        })

    alarm_bar_df = pd.DataFrame(alarm_rows)
    fig_b = _base_fig(
        title="Alarm Rate Comparison",
        xaxis_title="Case",
        yaxis_title="Alarm Rate (%)",
        height=320,
        yaxis_range=[0, max(alarm_bar_df["Alarm Rate"].max() * 1.3, 10)],
    )
    for _, r in alarm_bar_df.iterrows():
        fig_b.add_trace(go.Bar(
            x=[r["Case"]], y=[r["Alarm Rate"]],
            text=[f"{r['Alarm Rate']:.1f}%"],
            textposition="outside",
            textfont=dict(size=14),
            marker_color=r["color"],
            showlegend=False,
        ))
    _plot(fig_b)


# ─────────────────────────────────────────────────────────────────────────────
# Tab: Cohort  (v3 — larger boxplot fonts, cleaner colours)
# ─────────────────────────────────────────────────────────────────────────────

def _tab_cohort(
    db: VFDatabase,
    selected_ids: list[int],
    sessions_df: pd.DataFrame,
) -> None:
    st.markdown("## Cohort Insights")

    if len(selected_ids) < 2:
        st.info("Select at least 2 cases in the sidebar to view cohort-level analysis.")
        return

    _note(
        "Aggregated view across all selected cases. "
        "The box spans the middle 50% of readings for each case. "
        "The line inside is the median. Dots outside the box are outliers."
    )

    multi_df = db.get_measurements_multi(selected_ids)
    if multi_df.empty:
        st.warning("No measurements found.")
        return

    sid_to_label = {
        int(r["session_id"]): f"Case {r['case_id']}"
        for _, r in sessions_df.iterrows()
    }
    multi_df["Case"] = multi_df["session_id"].map(sid_to_label)

    available    = [c for c in MEASUREMENT_COLS if c in multi_df.columns and multi_df[c].notna().any()]
    label_to_col = {DISPLAY_LABELS.get(c, c): c for c in available}

    st.markdown("### Parameter Distributions per Case")
    selected_params = st.multiselect(
        "Select parameters for boxplots",
        options=list(label_to_col.keys()),
        default=list(label_to_col.keys())[:3],
        key="cohort_params",
    )

    for param_label in selected_params:
        col   = label_to_col[param_label]
        y_lbl = YAXIS_LABELS.get(col, param_label)

        fig = px.box(
            multi_df.dropna(subset=[col]),
            x="Case", y=col, color="Case",
            color_discrete_sequence=SESSION_COLORS,
            labels={col: y_lbl, "Case": ""},
            points="outliers",
        )
        fig.update_layout(
            plot_bgcolor="white",
            paper_bgcolor="white",
            margin=dict(l=60, r=40, t=60, b=60),
            title=dict(text=f"{param_label} — Distribution per Case",
                       font=dict(size=16, color=C["primary"]), x=0),
            height=360,
            showlegend=False,
        )
        fig.update_xaxes(title_text="", tickfont=dict(size=14), showgrid=False)
        fig.update_yaxes(
            title_text=y_lbl, title_font=dict(size=14),
            tickfont=dict(size=13), showgrid=True, gridcolor=C["grid"],
        )
        _plot(fig)

    # Alarm frequency table + chart
    st.markdown("### Alarm Frequency Across Cases")
    _note("Total alarm events and alarm rate for each case in the cohort.")

    cohort_rows = []
    for sid in selected_ids:
        srow  = sessions_df[sessions_df["session_id"] == sid].iloc[0]
        mdf   = multi_df[multi_df["session_id"] == sid]
        n_alm = int(mdf["alarm_active"].sum()) if "alarm_active" in mdf.columns else 0
        cohort_rows.append({
            "Case":           f"Case {srow['case_id']}",
            "Total Records":  len(mdf),
            "Alarm Events":   n_alm,
            "Alarm Rate (%)": round(n_alm / max(len(mdf), 1) * 100, 1),
        })

    cohort_table = pd.DataFrame(cohort_rows).set_index("Case")
    st.dataframe(cohort_table, use_container_width=True)

    with st.expander("📊 Full Cohort Statistics Table (Advanced)", expanded=False):
        agg_rows = []
        for col in available:
            s = multi_df[col].dropna()
            if s.empty:
                continue
            agg_rows.append({
                "Parameter":     DISPLAY_LABELS.get(col, col),
                "Cohort Median": round(s.median(), 2),
                "IQR":           f"{round(s.quantile(.25), 1)} – {round(s.quantile(.75), 1)}",
                "Overall Min":   round(s.min(), 2),
                "Overall Max":   round(s.max(), 2),
                "N readings":    len(s),
            })
        if agg_rows:
            st.dataframe(pd.DataFrame(agg_rows).set_index("Parameter"),
                         use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# Tab: Early Warning  (NEW — clinical rules from clinical_rules.py)
# ─────────────────────────────────────────────────────────────────────────────

def _tab_early_warning(meas_df: pd.DataFrame) -> None:
    st.markdown("## ⚕️ Early Warning — Clinical Alert System")
    st.caption(
        "Evidence-based alert rules derived from published ECMO clinical guidelines. "
        "Each rule fires when a parameter crosses a threshold validated in peer-reviewed literature. "
        "This is a decision-support tool — all alerts must be interpreted by a qualified clinician."
    )

    if meas_df.empty:
        st.warning("No measurement data available for this session.")
        return

    # ── Run all rules ─────────────────────────────────────────────────────────
    with st.spinner("Analysing session against clinical rules…"):
        try:
            enriched_df, summaries = _run_rules(meas_df)
        except Exception as exc:
            st.error(f"Error running clinical rules: {exc}")
            return

    total_alerts = int(enriched_df["alert_any"].sum())
    total_recs   = len(enriched_df)
    n_critical   = sum(1 for s in summaries if s["severity"] == "CRITICAL" and s["events"] > 0)
    n_high       = sum(1 for s in summaries if s["severity"] == "HIGH"     and s["events"] > 0)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Alert Events",  f"{total_alerts:,}",
              help="Minutes (1 sample/min) where at least one clinical rule fired.")
    k2.metric("Alert Coverage",
              f"{total_alerts / max(total_recs,1) * 100:.1f}% of session")
    k3.metric("Critical Rules Fired", str(n_critical),
              delta="Review immediately" if n_critical > 0 else None,
              delta_color="inverse" if n_critical > 0 else "off")
    k4.metric("High Rules Fired", str(n_high))

    st.markdown("### Rule-by-Rule Results")
    _note("Same cards as the Live monitor. Rules are evaluated at 1 sample per minute.")
    _alert_cards(enriched_df, summaries, "session")

    st.markdown('<hr style="border:none;border-top:1px solid var(--border);margin:1rem 0">', unsafe_allow_html=True)

    # ── Alert timeline overlay ────────────────────────────────────────────────
    st.markdown("### Alert Timeline")
    _note(
        "Each coloured band shows when a specific rule was active. "
        "Overlapping bands indicate multiple simultaneous alerts — the most critical periods to review."
    )

    if "timestamp" not in enriched_df.columns or enriched_df["timestamp"].isna().all():
        st.warning("No timestamp data — timeline not available.")
        return

    alert_cols = [c for c in enriched_df.columns if c.startswith("alert_") and c != "alert_any"]
    if not alert_cols:
        st.info("No alert columns found.")
        return

    # Label map: alert_col → friendly name
    col_to_label = {s["rule"]: s["label"] for s in summaries}
    col_to_sev   = {s["rule"]: s["severity"] for s in summaries}

    fig = _base_fig(
        title="Clinical Alert Activity Over Time",
        xaxis_title="Date / Time",
        yaxis_title="Alert Level (0 = off, 1 = active)",
        height=60 + 80 * len(alert_cols),
    )

    rows_with_data = [c for c in alert_cols if enriched_df[c].sum() > 0]
    tl_df = pp.insert_gap_breaks(enriched_df)
    colors_cycle   = [C["alarm"], C["warn"], "#8E44AD", C["accent"], "#00BCD4", "#1E8449"]

    for i, col in enumerate(rows_with_data):
        rule_name = col.replace("alert_", "")
        label     = col_to_label.get(rule_name, col)
        color     = colors_cycle[i % len(colors_cycle)]
        fig.add_trace(go.Scatter(
            x=tl_df["timestamp"],
            y=tl_df[col].astype(float),
            mode="lines",
            name=label,
            line=dict(width=2, color=color, shape="hv"),
            fill="tozeroy",
            fillcolor=color.replace(")", ",0.12)").replace("rgb", "rgba")
                if color.startswith("rgb")
                else color + "1E",
        ))

    fig.update_layout(
        **CHART_BASE_SUB,
        legend=dict(orientation="h", y=-0.22, x=0, font=dict(size=12)),
        yaxis=dict(range=[-0.05, 1.3], tickvals=[0, 1],
                   ticktext=["Off", "Active"], tickfont=dict(size=12)),
    )
    _gap_axes(fig, pp.find_recordings(enriched_df), 1)
    _plot(fig)

    # ── Evidence & limits ─────────────────────────────────────────────────────
    with st.expander("📚 Evidence base and limits of these alerts", expanded=False):
        st.markdown(
            "- **Guidelines give trends, not numbers.** ELSO (circuit guideline) and Zakhary et al., "
            "*Crit Care* 2020 say a rising oxygenator pressure drop, or dP/flow, signals clot; they "
            "state that no cut-off defines dysfunction. The limits used here are **heuristic, "
            "configurable defaults** (`clinical_rules.THRESHOLDS`).\n"
            "- **Post-oxygenator gas exchange** is judged by PaO₂ (ELSO: > 300 mmHg at FdO₂ 1.0; "
            "< 200 suggests failure). The log only has SatO₂, so this is a coarse signal; confirm with a blood gas.\n"
            "- **Flow adequacy** is patient-specific and judged on perfusion markers (SvO₂, lactate).\n"
            "- **Pump cavitation** needs inlet pressure, which the log does not contain; the rule "
            "monitors flow per RPM instead.\n"
            "- **SAVE score removed:** it needs pre-ECMO clinical and laboratory data that the device "
            "log does not contain. Use the official calculator "
            "([save-score.com](https://www.save-score.com)).\n"
            "- Research / demo only. Not validated for clinical decisions."
        )

    # ── Full enriched data (advanced) ─────────────────────────────────────────
    with st.expander("📋 Full alert data table (Advanced)", expanded=False):
        st.caption("Raw output of all clinical rule columns merged with measurements.")
        show_cols = (
            ["timestamp"] +
            [c for c in enriched_df.columns if c.startswith("alert_")] +
            []
        )
        show_cols = [c for c in show_cols if c in enriched_df.columns]
        st.dataframe(enriched_df[show_cols], use_container_width=True, height=320)


# ─────────────────────────────────────────────────────────────────────────────
# Tab: Risk Prediction  (v3 — cleaner risk chart, same structure as v2)
# ─────────────────────────────────────────────────────────────────────────────

def _tab_risk(
    db: VFDatabase,
    selected_ids: list[int],
    active_id: int,
    sessions_df: pd.DataFrame,
) -> None:
    st.markdown("## Early Warning — Risk Prediction")
    st.caption(
        "This prototype uses a machine learning model trained on device measurements "
        "to estimate the probability of a device alarm occurring in the next few time points. "
        "It is a **decision-support aid only** — not a substitute for clinical judgment."
    )

    if not selected_ids:
        st.info("Select at least one session in the sidebar to use this module.")
        return

    # ── Training controls ─────────────────────────────────────────────────────
    st.markdown("### Step 1 — Configure and Train the Model")
    _note(
        "The model learns from the sessions you select. "
        "Using more sessions produces a more reliable model. Training typically takes 5–15 seconds."
    )

    ctrl1, ctrl2 = st.columns(2)
    with ctrl1:
        horizon = st.slider(
            "Warning horizon (minutes ahead, 1 sample = 1 min)",
            min_value=2, max_value=20, value=5, step=1,
            help="How many samples ahead the model predicts. More = earlier warning, less precision.",
        )
    with ctrl2:
        model_type = st.radio(
            "Model type",
            options=["random_forest", "logistic_regression"],
            format_func=lambda x: "Random Forest (recommended)" if x == "random_forest"
                                   else "Logistic Regression (faster)",
        )

    train_ids = st.multiselect(
        "Sessions to train on",
        options=selected_ids,
        default=selected_ids,
        format_func=lambda k: _session_label(sessions_df[sessions_df["session_id"] == k].iloc[0]),
    )

    if st.button("🧠 Train Early Warning Model", type="primary"):
        if not train_ids:
            st.error("Select at least one session for training.")
            return
        with st.spinner("Training model…"):
            try:
                sessions_data = [db.get_measurements(sid) for sid in train_ids]
                model         = VFModel(model_type=model_type, horizon=horizon)
                metrics       = model.train(sessions_data)
                st.session_state.vf_model     = model
                st.session_state.model_trained = True
                st.session_state.pred_result  = None
                st.success(
                    f"✅ Model trained. AUC **{metrics['auc']:.3f}**, average precision "
                    f"**{metrics['avg_precision']:.2f}** against a base rate of "
                    f"**{metrics['base_rate_test']:.2f}** (a useless model scores the base rate). "
                    "It forecasts a NEW device alarm, not patient outcomes."
                )
            except Exception as exc:
                st.error(f"Training failed: {exc}")
                return

    if not st.session_state.model_trained or st.session_state.vf_model is None:
        st.info("👆 Configure and train the model above to see predictions.")
        return

    model: VFModel = st.session_state.vf_model

    # ── Model performance (advanced) ──────────────────────────────────────────
    with st.expander("📈 Model Performance Details (Advanced)", expanded=False):
        m = model.metrics
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Detection Quality (AUC)", f"{m['auc']:.3f}",
                   help="1.0 = perfect, 0.5 = random. Check average precision against the base rate too. Not clinically validated.")
        mc2.metric("Training samples", f"{m['train_samples']:,}")
        mc3.metric("Test samples",     f"{m['test_samples']:,}")
        if "report" in m:
            rep  = m["report"]
            prec = rep.get("1", {}).get("precision", 0)
            rec  = rep.get("1", {}).get("recall",    0)
            f1   = rep.get("1", {}).get("f1-score",  0)
            st.markdown(
                f"Alarm detection — Precision: **{prec:.2f}** · Recall: **{rec:.2f}** · F1: **{f1:.2f}**"
            )

    # ── Feature importance ────────────────────────────────────────────────────
    st.markdown("### What Drives Alarm Risk?")
    _note(
        "The chart below shows which measurements have the most influence on the model's "
        "alarm risk estimate. Longer bars indicate a stronger early warning signal."
    )

    if model.feature_importance:
        top  = model.feature_importance[:8]
        fi_df = pd.DataFrame(top)
        fig_fi = _base_fig(
            title="Signal Importance for Alarm Prediction",
            xaxis_title="Relative Influence (%)",
            yaxis_title="",
            height=50 + 35 * len(top),
        )
        for _, r in fi_df.iterrows():
            shade = int(40 + 180 * r["importance_pct"] / 100)
            fig_fi.add_trace(go.Bar(
                x=[r["importance_pct"]],
                y=[r["label"]],
                orientation="h",
                marker_color=f"rgb(27,{shade},{min(shade+30,200)})",
                showlegend=False,
                text=[f"{r['importance_pct']:.0f}%"],
                textposition="outside",
                textfont=dict(size=13),
            ))
        fig_fi.update_layout(
            yaxis=dict(autorange="reversed", tickfont=dict(size=13)),
            xaxis=dict(range=[0, 110], tickfont=dict(size=12)),
            margin=dict(l=260, r=60, t=60, b=50),
        )
        _plot(fig_fi)

        with st.expander("💬 Clinical interpretation", expanded=True):
            st.markdown(model.explain())

    # ── Predict ───────────────────────────────────────────────────────────────
    st.markdown("### Step 2 — Generate Risk Prediction")

    p_col1, p_col2 = st.columns([3, 1])
    with p_col1:
        predict_id = st.selectbox(
            "Session to predict on",
            options=selected_ids,
            format_func=lambda k: _session_label(
                sessions_df[sessions_df["session_id"] == k].iloc[0]
            ),
            key="predict_session",
        )
    with p_col2:
        st.markdown("<br>", unsafe_allow_html=True)
        run_pred = st.button("▶ Run Prediction", type="secondary", use_container_width=True)

    if run_pred:
        with st.spinner("Running prediction…"):
            try:
                pred_df_raw = db.get_measurements(predict_id)
                pred_result = model.predict(pred_df_raw)
                st.session_state["pred_result"] = pred_result
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                return

    pred_result: Optional[pd.DataFrame] = st.session_state.get("pred_result")
    if pred_result is None:
        return

    # KPIs
    high_pct = (pred_result["risk_level"] == "High").mean() * 100
    mod_pct  = (pred_result["risk_level"] == "Moderate").mean() * 100
    mean_risk = pred_result["risk_score"].mean()

    rk1, rk2, rk3 = st.columns(3)
    rk1.metric("High-Risk Periods",     f"{high_pct:.1f}% of session",
               help="Fraction of time classified as high alarm risk.")
    rk2.metric("Moderate-Risk Periods", f"{mod_pct:.1f}%")
    rk3.metric("Mean Risk Score",       f"{mean_risk:.2f}",
               help="Average predicted alarm probability (0 = none, 1 = certain).")

    # Risk chart
    st.markdown("### Predicted Risk Over Time")
    _note(
        "The blue area shows the model's estimated alarm probability at each time point. "
        "The light red zone (above 0.66) is the high-risk region. "
        "Red triangles mark where the device actually triggered an alarm."
    )

    fig_risk = _base_fig(
        title="Predicted Alarm Risk Score",
        xaxis_title="Date / Time",
        yaxis_title="Alarm Risk (0 = low, 1 = high)",
        height=400,
        yaxis_range=[0, 1.05],
    )

    fig_risk.add_hrect(y0=0.66, y1=1.0, fillcolor=C["alarm_fill"], line_width=0,
                       annotation_text="High risk zone", annotation_position="top right",
                       annotation_font=dict(size=12, color=C["alarm"]))
    fig_risk.add_hrect(y0=0.33, y1=0.66, fillcolor="rgba(202,111,30,0.07)", line_width=0)

    fig_risk.add_trace(go.Scatter(
        x=pred_result["timestamp"], y=pred_result["risk_score"],
        mode="lines", name="Predicted risk",
        line=dict(color=C["accent"], width=2.2),
        fill="tozeroy", fillcolor=C["accent_fill"],
    ))

    if "alarm_active" in pred_result.columns:
        alm = pred_result[pred_result["alarm_active"] == 1]
        if not alm.empty:
            fig_risk.add_trace(go.Scatter(
                x=alm["timestamp"], y=alm["risk_score"],
                mode="markers", name="Actual alarm",
                marker=dict(color=C["alarm"], size=8, symbol="triangle-up",
                            line=dict(width=1.5, color="white")),
            ))

    for y_val, lbl, col in [
        (0.66, "High risk threshold",      C["alarm"]),
        (0.33, "Moderate risk threshold",  C["warn"]),
    ]:
        fig_risk.add_hline(
            y=y_val, line_dash="dot", line_color=col, line_width=1.5,
            annotation_text=lbl, annotation_position="left",
            annotation_font=dict(size=12, color=col),
        )

    fig_risk.update_layout(legend=dict(orientation="h", y=-0.22, x=0))
    _plot(fig_risk)

    # Predicted vs actual
    if "alarm_active" in pred_result.columns:
        st.markdown("### Predicted Risk vs Actual Alarms")
        _note(
            "Top panel: the model's predicted risk score over time. "
            "Bottom panel: when the device actually triggered an alarm (1 = alarm, 0 = none). "
            "Good alignment between the panels indicates the model is detecting alarm patterns early."
        )

        fig_c = make_subplots(
            rows=2, cols=1, shared_xaxes=True,
            subplot_titles=["Predicted Risk Score", "Actual Device Alarm State (0 = off, 1 = on)"],
            vertical_spacing=0.12,
        )
        for ann in fig_c.layout.annotations:
            ann.font = dict(size=15, color=C["primary"])
            ann.x    = 0; ann.xanchor = "left"

        fig_c.add_trace(go.Scatter(
            x=pred_result["timestamp"], y=pred_result["risk_score"],
            mode="lines", name="Predicted risk",
            line=dict(color=C["accent"], width=2),
            fill="tozeroy", fillcolor=C["accent_fill"],
        ), row=1, col=1)

        fig_c.add_trace(go.Scatter(
            x=pred_result["timestamp"],
            y=pred_result["alarm_active"].astype(float),
            mode="lines", name="Actual alarm",
            line=dict(color=C["alarm"], width=1.8),
            fill="tozeroy", fillcolor=C["alarm_fill"],
        ), row=2, col=1)

        fig_c.update_layout(
            **CHART_BASE_SUB,
            height=380,
            legend=dict(orientation="h", y=-0.14, x=0, font=dict(size=13)),
        )
        fig_c.update_xaxes(showgrid=True, gridcolor=C["grid"], tickfont=dict(size=12))
        fig_c.update_yaxes(showgrid=True, gridcolor=C["grid"], tickfont=dict(size=12))
        fig_c.update_xaxes(title_text="Date / Time", title_font=dict(size=13), row=2, col=1)
        _plot(fig_c)

    with st.expander("⚠️ Clinical Disclaimer", expanded=False):
        st.warning(
            "This risk prediction module is a **research prototype** and has not been validated "
            "for clinical use. All clinical decisions must remain with the responsible clinician."
        )


# ─────────────────────────────────────────────────────────────────────────────
# Tab: Data Audit  (unchanged from v2)
# ─────────────────────────────────────────────────────────────────────────────

def _tab_audit(db: VFDatabase, session_id: int) -> None:
    st.markdown("## Data Quality & Audit Trail")
    st.caption(
        "Records every transformation applied to the raw device file. For QA review."
    )

    sessions_df = db.get_sessions()
    srow = sessions_df[sessions_df["session_id"] == session_id]
    if srow.empty:
        st.warning("Session record not found.")
        return
    row = srow.iloc[0]

    st.markdown("### File Information")
    m = st.columns(3)
    m[0].info(f"**Case ID:** {row['case_id']}")
    m[1].info(f"**File:** {row['filename']}")
    m[2].info(f"**Records loaded:** {int(row['row_count']):,}")

    st.markdown("### Cleaning Steps Applied")
    try:
        prov = json.loads(row["provenance"])
    except Exception:
        st.warning("Audit data unavailable.")
        prov = {}

    step_labels = {
        "timestamp":    "🕐 Timestamp Standardisation",
        "measurements": "📏 Measurement Conversion",
        "alarm_limits": "⚙️ Alarm Limit Conversion",
        "status_flags": "🚦 Alarm Status Processing",
        "case_id":      "🔖 Case Identification",
        "dedup":        "🧹 Duplicate Removal",
        "final_shape":  "✅ Final Dataset",
    }
    step_desc = {
        "timestamp":    "Converted device timestamp to standard date/time. Sorted chronologically.",
        "measurements": "Replaced device codes ('--','Lo','Hi') with blank values. Converted to numbers.",
        "alarm_limits": "Converted alarm thresholds. Auto/Disabled limits stored as blank.",
        "status_flags": "Encoded alarm flags as true/false.",
        "case_id":      "Identified case number from file.",
        "dedup":        "Removed exact duplicate rows from USB export glitches.",
        "final_shape":  "Summary of cleaned dataset.",
    }

    for step, details in prov.items():
        with st.expander(step_labels.get(step, f"🔧 {step}"),
                         expanded=(step == "final_shape")):
            if step in step_desc:
                st.caption(step_desc[step])
            if isinstance(details, dict):
                clean_d = {k: v for k, v in details.items() if not isinstance(v, dict)}
                if clean_d:
                    st.json(clean_d)
                if step == "measurements":
                    rows = []
                    for col, col_data in details.items():
                        if isinstance(col_data, dict) and "sentinel_count" in col_data:
                            rows.append({
                                "Parameter":             DISPLAY_LABELS.get(col, col),
                                "Unavailable readings":  col_data["sentinel_count"],
                                "Total missing":         col_data.get("total_nan_after", "—"),
                            })
                    if rows:
                        st.dataframe(pd.DataFrame(rows).set_index("Parameter"),
                                     use_container_width=True)
            else:
                st.write(details)

    with st.expander("🗂️ Raw Session Record (for technical review)", expanded=False):
        st.json(dict(row))

    _render_interop_export(db, session_id, row)


def _render_interop_export(db: VFDatabase, session_id: int, row: pd.Series) -> None:
    """HL7 v2 / FHIR R4 / IEEE 11073 export of the active session (read-only)."""
    st.markdown("### Interoperability Export (HL7 · FHIR · IEEE 11073)")
    _note(
        "Exports the active session in standard formats for exchange with hospital "
        "information systems. Output is for research/demonstration: parameter codes "
        "marked PROVISIONAL must be verified against IEEE 11073-10101 and LOINC "
        "before any real HIS/EHR integration."
    )

    meas = db.get_measurements(session_id)
    if meas.empty:
        st.info("No measurements available for this session.")
        return

    c1, c2 = st.columns(2)
    with c1:
        patient_id = st.text_input(
            "Patient identifier (pseudonymised)", value="PSEUDO-001",
            key="interop_patient_id",
            help="Use a pseudonymised ID. Do not enter real patient names.",
        )
    with c2:
        max_rows = st.number_input(
            "Time points to export", min_value=1, max_value=2000, value=200,
            step=50, key="interop_max_rows",
            help="FHIR bundles above ~1 MB may be rejected by servers.",
        )

    case = str(row.get("case_id", session_id))
    hl7_text = measurements_to_hl7(meas, patient_id=patient_id,
                                   session_id=str(session_id),
                                   max_rows=int(min(max_rows, 500)))
    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "⬇ FHIR R4 Bundle (.json)",
            data=session_to_fhir_bundle_json(row, meas, patient_id=patient_id,
                                             max_rows=int(max_rows)),
            file_name=f"case_{case}_fhir_bundle.json",
            mime="application/fhir+json",
            use_container_width=True, key="dl_fhir",
        )
    with d2:
        st.download_button(
            "⬇ HL7 v2.9 ORU^R01 (.hl7)",
            data=hl7_text.replace('\\n\\n---\\n\\n', ""),
            file_name=f"case_{case}_oru.hl7",
            mime="text/plain",
            use_container_width=True, key="dl_hl7",
        )

    with st.expander("📖 Parameter nomenclature (IEEE 11073 / LOINC)", expanded=False):
        st.dataframe(get_mdc_nomenclature_table(), use_container_width=True, hide_index=True)

    with st.expander("👁 Preview first HL7 message", expanded=False):
        first = hl7_text.split('\\n\\n---\\n\\n')[0]
        st.code(first.replace("\r", "\n"), language="text")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    st.session_state["_plot_ctr"] = 0
    _inject_css()
    _init_state()
    db = st.session_state.db
    _ensure_usb_watcher()

    app_mode = st.session_state.get("app_mode")  # "csv" | "live" | None

    # ── No mode chosen yet → show mode picker ────────────────────────────────
    if app_mode is None:
        _render_landing()
        return

    # ── Sidebar: add a "Change mode" button at the bottom ────────────────────
    with st.sidebar:
        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
        if st.button("⟵ Change mode", use_container_width=True,
                     key="btn_change_mode",
                     help="Return to the home screen to switch between CSV and Live"):
            st.session_state.app_mode = None
            # Reset live session but keep loaded CSV sessions
            st.session_state.live_mode = False
            st.rerun()

    # ── Route to correct entry point ──────────────────────────────────────────
    if app_mode == "live":
        # Live mode: sidebar only shows minimal controls, main content = live tab
        _render_sidebar_live(db)
        _render_live_page(db)
        return

    # CSV mode: full sidebar + dashboard
    active_id, selected_ids, filters = _render_sidebar(db)

    usb = get_usb_watcher()
    if usb is not None and usb.is_alive():
        with st.sidebar:
            st.caption(f"🔌 USB auto-import attivo · {usb.files_ingested} file importati")
            if st.button("↻ Controlla chiavetta", use_container_width=True, key="btn_usb_refresh"):
                st.rerun()

    if active_id is None:
        # CSV mode but no file loaded yet — show upload prompt
        st.markdown("""
<div style="max-width:520px;margin:60px auto;text-align:center;">
  <div style="font-size:2.5rem;margin-bottom:12px;">📂</div>
  <h2 style="font-size:1.3rem;margin-bottom:8px;">No files loaded yet</h2>
  <p style="color:#546E7A;font-size:.95rem;">
    Use the <strong>Upload Examination Files</strong> panel on the left
    to load one or more CSV files from the ECMO device.
  </p>
</div>""", unsafe_allow_html=True)
        return

    _render_dashboard(db, active_id, selected_ids, filters)


if __name__ == "__main__":
    main()
