"""Streamlit dashboard scaffold for the AmeriSave AI demo.

Example:
    streamlit run apps/ui/Home.py
"""
from typing import Dict
import os

import streamlit as st


def get_environment_settings() -> Dict[str, str]:
    """Return deterministic environment settings for display."""
    return {
        "LLM_MODEL": os.getenv("LLM_MODEL", "gpt-5-codex"),
        "LLM_TEMPERATURE": os.getenv("LLM_TEMPERATURE", "0.2"),
    }


def render_dashboard() -> None:
    """Render the Streamlit dashboard with placeholder metrics."""
    st.set_page_config(page_title="AmeriSave AI Dashboard (Scaffold)", layout="wide")
    st.title("AmeriSave AI Dashboard (Scaffold)")

    col_ready, col_touches = st.columns(2)
    with col_ready:
        st.metric(label="AUS-ready %", value="82.5")
    with col_touches:
        st.metric(label="Touches per File", value="3.0")

    st.subheader("Runtime Environment")
    env_settings = get_environment_settings()
    st.json(env_settings)

    st.subheader("Quick Links")
    st.markdown("[API Docs](http://localhost:8000/docs)")
    st.markdown("[Health Check](http://localhost:8000/healthz)")


if __name__ == "__main__":
    render_dashboard()
