"""Entry point: page config, Apple-inspired theme, language switch, and native multipage navigation."""

import json
import sys
from pathlib import Path

import joblib
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import i18n
from app.admin import render_admin
from app.home import render_home
from app.i18n import t
from src.arabic import load_stopwords
from src.data import ROOT, load_config

st.set_page_config(page_title="Arabic Sentiment", page_icon="🤖", layout="wide")

lang = i18n.get_lang()
direction = i18n.direction()
align = "right" if direction == "rtl" else "left"

st.markdown(
    f"""
<style>
html, body, [class*="css"] {{
  font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", "Segoe UI", Roboto, Arial, sans-serif; }}
.stApp {{ direction: {direction}; }}
.stApp p, .stApp label, .stApp span {{ text-align: {align}; }}
h1, h2, h3 {{ font-weight: 600; letter-spacing: -0.01em; color: #1d1d1f; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{
  border-radius: 18px !important; box-shadow: 0 1px 3px rgba(0,0,0,0.06), 0 8px 24px rgba(0,0,0,0.04);
  transition: box-shadow 0.2s ease; }}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {{
  box-shadow: 0 2px 6px rgba(0,0,0,0.08), 0 12px 32px rgba(0,0,0,0.06); }}
.stButton > button, div[data-testid="stDownloadButton"] > button {{
  border-radius: 980px; border: none; background: #0071e3; color: white; font-weight: 500;
  transition: background 0.2s ease, transform 0.1s ease; padding: 0.5rem 1.2rem; }}
.stButton > button:hover, div[data-testid="stDownloadButton"] > button:hover {{
  background: #0077ed; transform: translateY(-1px); }}
div[data-testid="stTextArea"] textarea, div[data-testid="stTextInput"] input {{
  direction: {direction}; border-radius: 12px !important; border: 1px solid #d2d2d7 !important; }}
div[data-testid="stFileUploaderDropzone"] {{ border-radius: 12px !important; border: 1px dashed #d2d2d7 !important; }}
hr {{ border-color: #d2d2d7; }}
.app-footer {{ text-align: center; color: #86868b; font-size: 0.85rem; padding: 2rem 0 0.5rem 0; }}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    config = load_config()
    model_path = ROOT / config["model_file"]
    dialect_sources = "none"
    summary_path = ROOT / "results" / "dialect_augment_results.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        adopted = summary.get("adopted_version", "v2" if summary.get("adopted_for_app") else "v1")
        if adopted == "v3":
            model_path = ROOT / config["model_dialect_v2_file"]
            dialect_sources = "mac_darjasense"
        elif adopted == "v2":
            model_path = ROOT / config["model_dialect_file"]
            dialect_sources = "mac"
    bundle = joblib.load(model_path)
    return bundle["pipeline"], bundle["setup"], load_stopwords(), dialect_sources


pipeline, setup, stopwords, dialect_sources = load_model()

top_l, top_r = st.columns([5, 1])
with top_l:
    st.markdown(
        f"**🤖 {t('app.name')}** &nbsp;·&nbsp; <span style='color:#86868b'>{t('app.tagline')}</span>",
        unsafe_allow_html=True,
    )
with top_r:
    if st.button(t("lang.switch_to"), width="stretch"):
        i18n.set_lang("en" if lang == "ar" else "ar")
        st.rerun()


def _home():
    render_home(pipeline, setup, stopwords, dialect_sources)


pages = [
    st.Page(_home, title=t("nav.home"), icon="🏠", default=True),
    st.Page(render_admin, title=t("nav.admin"), icon="🛠️"),
]
st.navigation(pages, position="top").run()

st.markdown(f"<div class='app-footer'>{t('footer.text')}</div>", unsafe_allow_html=True)
