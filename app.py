from pathlib import Path

import streamlit as st

from agroguard.database import AgroDatabase
from agroguard.product_ui import (
    render_account,
    render_assistant,
    render_briefings,
    render_help,
    render_home,
    render_insights,
    render_library,
    render_sidebar,
)

ROOT = Path(__file__).resolve().parent

st.set_page_config(
    page_title="AgroGuard AI",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={},
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,560;9..144,650&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --ink: #14241c;
        --muted: #5d6f64;
        --line: #e3ebe4;
        --paper: #f3f6f1;
        --card: #ffffff;
        --forest: #143026;
        --leaf: #1f6b45;
        --gold: #c6a15b;
        --alert: #8d3b2b;
        --watch: #8a6230;
    }

    html, body, [class*="css"] {
        font-family: Manrope, "Segoe UI", sans-serif;
    }

    .stApp {
        background:
            radial-gradient(920px 420px at 100% -8%, rgba(31, 107, 69, 0.08), transparent 55%),
            var(--paper);
        color: var(--ink);
    }

    #MainMenu, footer, [data-testid="stToolbar"],
    [data-testid="stDecoration"], [data-testid="stStatusWidget"],
    [data-testid="stMainMenuButton"], [data-testid="stBaseButton-header"],
    [data-testid="stSidebarCollapseButton"], [data-testid="stExpandSidebarButton"] {
        display: none !important;
        visibility: hidden !important;
    }

    header[data-testid="stHeader"] {
        background: transparent;
        height: 0;
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #10241c 0%, #0c1b15 100%);
        border-right: 0;
        transform: none !important;
        min-width: 272px !important;
        width: 272px !important;
        visibility: visible !important;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.35rem;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        display: none;
    }

    [data-testid="stSidebar"] [role="radiogroup"] {
        gap: 0.15rem;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label {
        border-radius: 12px;
        padding: 0.72rem 0.9rem;
        margin: 0.12rem 0;
        color: #d7e4db;
        font-weight: 650;
        letter-spacing: -0.01em;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(255, 255, 255, 0.06);
        color: white;
    }

    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: rgba(198, 161, 91, 0.16);
        color: #f8f4ea;
        box-shadow: inset 3px 0 0 var(--gold);
    }

    [data-testid="stSidebar"] [role="radiogroup"] label > div > div:first-child,
    [data-testid="stSidebar"] [role="radiogroup"] input {
        display: none !important;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdown"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdown"] span,
    [data-testid="stSidebar"] [data-testid="stMarkdown"] strong,
    [data-testid="stSidebar"] [data-testid="stMarkdown"] em {
        color: inherit;
    }

    .block-container {
        max-width: 1080px;
        padding-top: 1.6rem;
        padding-bottom: 4rem;
    }

    h1, h2, h3 {
        font-family: Fraunces, Georgia, serif;
        color: var(--ink);
        letter-spacing: -0.03em;
    }

    .ag-brand {
        display: flex;
        align-items: center;
        gap: 12px;
        padding: 0 0.35rem 1.3rem;
    }

    .ag-mark {
        display: grid;
        place-items: center;
        width: 42px;
        height: 42px;
        border-radius: 12px;
        background: #eaf5e9;
        font-size: 1.35rem;
        line-height: 1;
    }

    .ag-brand strong {
        display: block;
        color: #f7f4ee !important;
        font-family: Fraunces, Georgia, serif;
        font-size: 1.25rem;
        font-weight: 560;
        line-height: 1.1;
    }

    .ag-brand span {
        color: #b7c7bb !important;
        font-size: 0.78rem;
        letter-spacing: 0.04em;
    }

    .ag-profile {
        display: flex;
        gap: 10px;
        align-items: center;
        margin-top: 1.6rem;
        padding: 0.85rem 0.7rem;
        border-top: 1px solid rgba(255,255,255,0.08);
    }

    .ag-avatar {
        display: grid;
        place-items: center;
        width: 36px;
        height: 36px;
        border-radius: 50%;
        background: #e7d7a8;
        color: #143026;
        font-weight: 800;
    }

    .ag-profile strong {
        display: block;
        color: #f7f4ee !important;
        font-size: 0.92rem;
    }

    .ag-profile em {
        color: #b7c7bb !important;
        font-style: normal;
        font-size: 0.78rem;
    }

    .ag-side-note {
        margin: 0.2rem 0.4rem 0.6rem;
        color: #8ea497 !important;
        font-size: 0.78rem;
        line-height: 1.45;
    }

    .ag-hero, .ag-page, .ag-stat, .ag-action, .ag-advice, .ag-note, .ag-empty, .ag-narrative {
        background: var(--card);
        border: 1px solid var(--line);
        box-shadow: 0 16px 40px rgba(20, 48, 38, 0.05);
    }

    .ag-hero {
        display: grid;
        grid-template-columns: 1.4fr 0.8fr;
        gap: 28px;
        border-radius: 28px;
        padding: 36px 38px;
        margin-bottom: 18px;
        background:
            linear-gradient(135deg, rgba(20, 48, 38, 0.96), rgba(31, 107, 69, 0.88)),
            var(--forest);
        color: white;
        border: 0;
    }

    .ag-hero h1, .ag-hero p, .ag-kicker {
        color: white;
    }

    .ag-hero h1 {
        margin: 6px 0 8px;
        font-size: 3rem;
        font-weight: 560;
        color: white !important;
    }

    .ag-hero p, .ag-page p, .ag-narrative p, .ag-action p, .ag-advice p, .ag-note p, .ag-empty p {
        margin: 0;
        line-height: 1.6;
    }

    .ag-hero p {
        max-width: 460px;
        color: #e7f2ea;
        font-size: 1.05rem;
    }

    .ag-kicker {
        margin: 0 0 6px;
        font-size: 0.75rem;
        font-weight: 800;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: var(--leaf);
    }

    .ag-hero .ag-kicker { color: #e7d7a8; }

    .ag-hero-status {
        align-self: end;
        padding: 18px 18px 16px;
        border-radius: 18px;
        background: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.12);
    }

    .ag-hero-status span {
        display: inline-block;
        margin-bottom: 8px;
        padding: 4px 9px;
        border-radius: 999px;
        background: rgba(231, 215, 168, 0.18);
        color: #f3e7c4;
        font-size: 0.75rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }

    .ag-hero-status strong {
        display: block;
        color: white;
        font-weight: 600;
        line-height: 1.45;
    }

    .ag-page {
        border-radius: 24px;
        padding: 28px 30px 24px;
        margin-bottom: 18px;
    }

    .ag-page h1 {
        margin: 0 0 8px;
        font-size: 2.5rem;
        font-weight: 560;
    }

    .ag-page p { color: var(--muted); max-width: 640px; }

    .ag-stat, .ag-action, .ag-note, .ag-empty, .ag-narrative, .ag-advice {
        border-radius: 18px;
        padding: 18px 18px 16px;
    }

    .ag-stat span, .ag-note span, .ag-advice span {
        display: block;
        color: var(--muted);
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.08em;
        text-transform: uppercase;
    }

    .ag-stat strong {
        display: block;
        margin: 8px 0 4px;
        color: var(--forest);
        font-family: Fraunces, Georgia, serif;
        font-size: 2.2rem;
        font-weight: 560;
        letter-spacing: -0.03em;
    }

    .ag-stat p, .ag-action p, .ag-empty p { color: var(--muted); }

    .ag-section {
        margin: 22px 0 10px;
        color: var(--forest);
        font-weight: 800;
        letter-spacing: -0.02em;
    }

    .ag-action h3, .ag-empty h3 {
        margin: 0 0 6px;
        font-size: 1.35rem;
    }

    .ag-action { min-height: 132px; }

    .ag-narrative p + p, .ag-advice p + p, .ag-note p + p { margin-top: 8px; }
    .ag-narrative p, .ag-advice p, .ag-note p { color: var(--ink); }

    .ag-advice-alert { border-left: 4px solid var(--alert); }
    .ag-advice-watch { border-left: 4px solid var(--gold); }
    .ag-advice-steady { border-left: 4px solid var(--leaf); }
    .ag-advice, .ag-note, .ag-empty, .ag-narrative { margin-bottom: 12px; }

    [data-testid="stMain"] [role="radiogroup"] {
        gap: 0.45rem;
        margin: 0.2rem 0 0.8rem;
    }

    [data-testid="stMain"] [role="radiogroup"] label > div > div:first-child,
    [data-testid="stMain"] [role="radiogroup"] input {
        display: none !important;
    }

    [data-testid="stMain"] [role="radiogroup"] label {
        background: white !important;
        border: 1px solid var(--line) !important;
        border-radius: 999px !important;
        padding: 0.42rem 0.95rem !important;
        font-weight: 700;
    }

    [data-testid="stMain"] [role="radiogroup"] label:has(input:checked) {
        background: var(--forest) !important;
        border-color: var(--forest) !important;
        color: white !important;
    }

    [data-testid="stMain"] [role="radiogroup"] label:has(input:checked) p {
        color: white !important;
    }

    .stTextInput input, .stNumberInput input, .stSelectbox [data-baseweb="select"] > div {
        border-radius: 14px !important;
        border-color: var(--line) !important;
        background: white;
    }

    .stTextInput input {
        min-height: 52px;
        font-size: 1rem;
    }

    [class*="st-key-home_assistant_search"] [data-testid="InputInstructions"] {
        display: none !important;
        height: 0 !important;
        margin: 0 !important;
        overflow: hidden !important;
    }

    .stButton > button, .stDownloadButton > button, .stFormSubmitButton > button {
        border-radius: 12px;
        font-weight: 700;
        min-height: 44px;
    }

    [data-testid="stBaseButton-secondary"] {
        background: white !important;
        color: var(--forest) !important;
        border: 1px solid #d5e0d8 !important;
    }

    [data-testid="stBaseButton-secondary"]:hover {
        background: #f4faf6 !important;
        border-color: var(--leaf) !important;
        color: var(--forest) !important;
    }

    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-primaryFormSubmit"] {
        background: var(--forest) !important;
        color: white !important;
        border: 1px solid var(--forest) !important;
    }

    [data-testid="stBaseButton-primary"]:hover,
    [data-testid="stBaseButton-primaryFormSubmit"]:hover {
        background: var(--leaf) !important;
        border-color: var(--leaf) !important;
        color: white !important;
    }

    .ag-chat {
        display: flex;
        flex-direction: column;
        gap: 16px;
        width: 100%;
        margin: 0.15rem 0 0.35rem;
    }

    .ag-turn {
        display: flex;
        align-items: flex-end;
        gap: 10px;
    }

    .ag-turn-user { justify-content: flex-end; }

    .ag-who {
        display: grid;
        place-items: center;
        width: 34px;
        height: 34px;
        border-radius: 50%;
        background: #eaf5e9;
        flex: none;
        font-size: 1.05rem;
        line-height: 1;
    }

    .ag-reply { max-width: min(86%, 620px); }

    .ag-speaker {
        display: block;
        margin: 0 0 4px 2px;
        color: var(--muted);
        font-size: 0.75rem;
        font-weight: 650;
        letter-spacing: 0.01em;
    }

    .ag-bubble {
        padding: 11px 15px;
        border-radius: 18px;
        line-height: 1.55;
        font-size: 0.98rem;
        overflow-wrap: anywhere;
    }

    .ag-turn-user .ag-bubble {
        max-width: min(78%, 520px);
        background: var(--forest);
        color: #f7f4ee;
        border-bottom-right-radius: 6px;
    }

    .ag-turn-assistant .ag-bubble {
        background: white;
        color: var(--ink);
        border: 1px solid var(--line);
        border-bottom-left-radius: 6px;
        box-shadow: 0 8px 22px rgba(20, 48, 38, 0.05);
    }

    .ag-bubble a { color: var(--leaf); text-decoration: underline; }
    .ag-turn-user .ag-bubble a { color: #d9f3e4; }

    [data-testid="stChatMessage"] {
        background: white;
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 0.35rem 0.85rem;
        margin-bottom: 0.7rem;
        box-shadow: 0 10px 24px rgba(20, 48, 38, 0.04);
    }

    [data-testid="stChatMessage"] [data-testid*="Avatar"],
    [data-testid="stChatMessage"] [data-testid*="avatar"] {
        display: none !important;
    }

    [data-testid="stChatInput"] {
        padding-bottom: 0.4rem;
    }

    [data-testid="stExpander"] {
        background: white;
        border: 1px solid var(--line);
        border-radius: 16px;
    }

    [data-testid="stAlert"] {
        border-radius: 14px;
        border: 1px solid var(--line);
    }

    [data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 14px;
        overflow: hidden;
    }

    @media (max-width: 900px) {
        .ag-hero { grid-template-columns: 1fr; padding: 26px 22px; }
        .ag-hero h1, .ag-page h1 { font-size: 2.15rem; }
        .block-container { padding-top: 1rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

DATABASE = AgroDatabase(ROOT / "data" / "agroguard.db")
page = render_sidebar(DATABASE)

if page == "Home":
    render_home(ROOT, DATABASE)
elif page == "Assistant":
    render_assistant(ROOT, DATABASE)
elif page == "Insights":
    render_insights(ROOT, DATABASE)
elif page == "Briefings":
    render_briefings(DATABASE)
elif page == "Library":
    render_library(DATABASE)
elif page == "Account":
    render_account(DATABASE)
elif page == "Help":
    render_help()
