"""Unified Streamlit entry point for the SMART-HEAT applications.

Run with:
    streamlit run demo_app.py
"""

from pathlib import Path

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent

pages = {
    "SMART-HEAT": [
        st.Page(
            PROJECT_ROOT / "app.py",
            title="Heat Treatment Optimizer",
            icon=":material/model_training:",
            url_path="optimizer",
            default=True,
        ),
        st.Page(
            PROJECT_ROOT / "data_collection_app.py",
            title="Data Acquisition",
            icon=":material/sensors:",
            url_path="data-acquisition",
        ),
    ]
}

navigation = st.navigation(pages, position="sidebar", expanded=True)
navigation.run()
