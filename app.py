"""Streamlit interface for the Medical Document RAG Assistant.

Usage: streamlit run app.py

This file sets up the navigation and the parts shared by every page.
The pages themselves are in app_pages/.
"""

import streamlit as st

from src.config import ROOT
from src.ui import components, state

st.set_page_config(
    page_title="MedLens | Clinical Document Intelligence",
    page_icon=str(ROOT / "assets" / "favicon.svg"),
    layout="wide",
    initial_sidebar_state="auto",
)

pages = {
    "Workspace": [
        st.Page(state.PAGES["overview"], title="Overview", icon=":material/space_dashboard:", default=True),
        st.Page(state.PAGES["assistant"], title="Assistant", icon=":material/forum:"),
        st.Page(state.PAGES["documents"], title="Documents", icon=":material/folder_open:"),
        st.Page(state.PAGES["retrieval"], title="Retrieval insights", icon=":material/query_stats:"),
    ],
    "About": [
        st.Page(state.PAGES["system"], title="System", icon=":material/tune:"),
    ],
}

state.init()
components.load_styles()
st.logo(str(ROOT / "assets" / "logo.svg"), icon_image=str(ROOT / "assets" / "logo_mark.svg"), size="large")
page = st.navigation(pages, position="sidebar")
components.render_rail_status()
page.run()
components.render_rail_footer()
