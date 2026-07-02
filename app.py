"""
AI Predictive Trend Intelligence System
Intelligent Market Forecasting and Opportunity Detection Platform
"""

import json
import time
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from agents import (
    INDUSTRIES,
    MarketIntelligenceAgent,
    generate_comparison_pdf,
    generate_pdf_report,
)

# ─── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="📈 AI Trend Intelligence",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- THEME CONFIGURATION --------------------------------------------------------
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = True

st.session_state.dark_mode = st.sidebar.toggle("?? Toggle Dark/Light Mode", value=st.session_state.dark_mode)

if st.session_state.dark_mode:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
        html, body, [class*="css"] { font-family: 'Outfit', sans-serif; }
        .stApp { background: radial-gradient(circle at 10% 20%, #0b0f19 0%, #111827 90%); color: #e2e8f0; }
        [data-testid="stSidebar"] { background: rgba(17, 24, 39, 0.6) !important; backdrop-filter: blur(12px) !important; border-right: 1px solid rgba(255, 255, 255, 0.08); }
        [data-testid="stSidebar"] label, [data-testid="stSidebar"] p, [data-testid="stSidebar"] span { color: #cbd5e1 !important; }
        [data-testid="stSidebar"] div[data-baseweb="select"] > div { background: rgba(255, 255, 255, 0.05) !important; border: 1px solid rgba(255, 255, 255, 0.1) !important; border-radius: 12px !important; color: #f8fafc !important; }
        div[data-baseweb="popover"] > div { background: #111827 !important; border: 1px solid rgba(255,255,255,0.1) !important; border-radius: 12px !important; overflow: hidden; }
        ul[role="listbox"] { background: #111827 !important; padding: 4px; }
        ul[role="listbox"] li { color: #e2e8f0 !important; border-radius: 8px; margin: 2px 0; }
        ul[role="listbox"] li:hover { background: rgba(255,255,255,0.1) !important; color: #ffffff !important; }
        .metric-card { background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.05); border-radius: 14px; padding: 20px; text-align: center; backdrop-filter: blur(10px); box-shadow: 0 4px 30px rgba(0, 0, 0, 0.1); transition: transform 0.3s, border-color 0.3s; }
        .metric-card:hover { transform: translateY(-5px); border-color: rgba(99,102,241,0.5); }
        .metric-card .label { font-size: 11px; text-transform: uppercase; letter-spacing: 1.5px; color: #94a3b8; }
        .metric-card .value { font-size: 30px; font-weight: 700; color: #818cf8; font-family: 'JetBrains Mono', monospace; }
        .section-header { font-size: 20px; font-weight: 700; color: #818cf8; border-bottom: 1px solid rgba(255,255,255,0.1); padding-bottom: 8px; margin-bottom: 16px; text-shadow: 0 2px 4px rgba(0,0,0,0.3); }
        .info-card { background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.08); border-radius: 12px; padding: 16px; margin-bottom: 12px; color: #cbd5e1; backdrop-filter: blur(8px); }
        .info-card strong { color: #a5b4fc; }
        .swot-s { background: rgba(34, 197, 94, 0.1); border: 1px solid rgba(34, 197, 94, 0.2); border-radius: 12px; padding: 16px; color: #e2e8f0; }
        .swot-w { background: rgba(239, 68, 68, 0.1); border: 1px solid rgba(239, 68, 68, 0.2); border-radius: 12px; padding: 16px; color: #e2e8f0; }
        .swot-o { background: rgba(59, 130, 246, 0.1); border: 1px solid rgba(59, 130, 246, 0.2); border-radius: 12px; padding: 16px; color: #e2e8f0; }
        .swot-t { background: rgba(245, 158, 11, 0.1); border: 1px solid rgba(245, 158, 11, 0.2); border-radius: 12px; padding: 16px; color: #e2e8f0; }
        .swot-title { font-weight: 700; font-size: 13px; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 10px; color: #cbd5e1;}
        .swot-item { font-size: 13px; color: #94a3b8; padding: 4px 0; border-bottom: 1px solid rgba(255,255,255,0.05); }
        .hero-banner { background: linear-gradient(135deg, rgba(30,30,40,0.6) 0%, rgba(20,20,30,0.8) 100%); border: 1px solid rgba(255,255,255,0.1); border-radius: 24px; padding: 48px 40px; margin-bottom: 32px; text-align: center; backdrop-filter: blur(16px); box-shadow: 0 16px 40px rgba(0,0,0,0.3); position: relative; overflow: hidden; }
        .hero-banner::before { content: ''; position: absolute; top: 0; left: 0; right: 0; height: 4px; background: linear-gradient(90deg, #6366f1, #a855f7, #ec4899); }
        .hero-title { font-size: 42px; font-weight: 800; background: linear-gradient(to right, #818cf8, #c084fc, #f472b6); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 12px; letter-spacing: -0.5px; }
        .hero-subtitle { font-size: 15px; color: #94a3b8; letter-spacing: 2px; text-transform: uppercase; font-weight: 500; }
        .hero-tag { display: inline-block; background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.15); border-radius: 20px; padding: 6px 16px; font-size: 12px; color: #f8fafc; margin: 6px; letter-spacing: 1px; font-weight: 600; box-shadow: 0 4px 12px rgba(0,0,0,0.1); transition: transform 0.2s, background 0.2s; }
        .hero-tag:hover { background: rgba(255,255,255,0.12); transform: translateY(-2px); }
        .stButton > button { background: linear-gradient(135deg, #6366f1, #8b5cf6) !important; border: none !important; border-radius: 10px !important; color: white !important; font-weight: 600 !important; box-shadow: 0 4px 15px rgba(99,102,241,0.3) !important; }
        .comp-table { width: 100%; border-collapse: collapse; font-size: 13px; }
        .comp-table th { background: rgba(255,255,255,0.05); color: #818cf8; border-bottom: 1px solid rgba(255,255,255,0.1); padding: 10px 14px; text-align: left; font-weight: 600; }
        .comp-table td { border-bottom: 1px solid rgba(255,255,255,0.05); color: #cbd5e1; padding: 10px 14px; }
        .comp-table tr:hover td { background: rgba(255,255,255,0.02); }
        .rec-invest { background: rgba(16, 185, 129, 0.15); border: 1px solid #10b981; color: #34d399; border-radius: 10px; padding: 12px 24px; font-size: 18px; font-weight: 700; text-align: center; letter-spacing: 2px; }
        .rec-watchlist { background: rgba(245, 158, 11, 0.15); border: 1px solid #f59e0b; color: #fbbf24; border-radius: 10px; padding: 12px 24px; font-size: 18px; font-weight: 700; text-align: center; letter-spacing: 2px; }
        .rec-avoid { background: rgba(239, 68, 68, 0.15); border: 1px solid #ef4444; color: #f87171; border-radius: 10px; padding: 12px 24px; font-size: 18px; font-weight: 700; text-align: center; letter-spacing: 2px; }
        .chat-user { background: rgba(99, 102, 241, 0.15); border: 1px solid rgba(99, 102, 241, 0.3); border-radius: 14px 14px 2px 14px; padding: 12px 16px; text-align: right; color: #e2e8f0; margin: 8px 0; font-size: 13px;}
        .chat-ai { background: rgba(255, 255, 255, 0.03); border: 1px solid rgba(255, 255, 255, 0.08); border-radius: 2px 14px 14px 14px; padding: 12px 16px; color: #e2e8f0; margin: 8px 0; font-size: 13px; line-height: 1.7;}
        .bullet-item { background: rgba(255,255,255,0.02); border-left: 3px solid #818cf8; padding: 8px 14px; margin: 6px 0; border-radius: 0 8px 8px 0; font-size: 13px; color: #cbd5e1; }
        .score-bar-container { margin: 8px 0; }
        .score-bar-label { font-size: 12px; color: #94a3b8; display: flex; justify-content: space-between; margin-bottom: 4px; }
        .score-bar-bg { background: rgba(255,255,255,0.1); border-radius: 6px; height: 8px; overflow: hidden; border: 1px solid rgba(255,255,255,0.05); }
        .score-bar-fill { height: 100%; border-radius: 6px; transition: width 0.4s ease; }
        .stTabs [data-baseweb="tab-list"] { background: rgba(255,255,255,0.05); border-radius: 12px; padding: 4px; gap: 4px; border: 1px solid rgba(255,255,255,0.1); }
        .stTabs [data-baseweb="tab"] { background: transparent; color: #94a3b8; border-radius: 9px; font-size: 13px; font-weight: 500; }
        .stTabs [aria-selected="true"] { background: rgba(255,255,255,0.1) !important; color: #818cf8 !important; font-weight: 600 !important; }
        .stTextInput input, .stSelectbox select, .stTextArea textarea { background: rgba(255,255,255,0.05) !important; border: 1px solid rgba(255,255,255,0.1) !important; border-radius: 10px !important; color: #e2e8f0 !important; }
        .stTextInput input:focus, .stTextArea textarea:focus { border-color: #818cf8 !important; box-shadow: 0 0 0 3px rgba(99,102,241,0.2) !important; }
        div[data-testid="stExpander"] { background: rgba(255,255,255,0.02); border: 1px solid rgba(255,255,255,0.08); border-radius: 12px; }
        hr { border-color: rgba(255,255,255,0.1) !important; }
        ::-webkit-scrollbar { width: 6px; }
        ::-webkit-scrollbar-track { background: #0b0f19; }
        ::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.2); border-radius: 6px; }
        ::-webkit-scrollbar-thumb:hover { background: rgba(255,255,255,0.3); }
        </style>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
        html, body, [class*="css"] { font-family: 'Outfit', sans-serif; }
        .stApp { background: linear-gradient(135deg, #f8fafc 0%, #e2e8f0 100%); color: #1e293b; }
        [data-testid="stSidebar"] { background: rgba(255, 255, 255, 0.8) !important; backdrop-filter: blur(12px) !important; border-right: 1px solid rgba(0, 0, 0, 0.05); }
        [data-testid="stSidebar"] label, [data-testid="stSidebar"] p, [data-testid="stSidebar"] span { color: #334155 !important; }
        [data-testid="stSidebar"] div[data-baseweb="select"] > div { background: rgba(255, 255, 255, 1) !important; border: 1px solid rgba(0, 0, 0, 0.1) !important; border-radius: 12px !important; color: #0f172a !important; }
        div[data-baseweb="popover"] > div { background: #ffffff !important; border: 1px solid rgba(0,0,0,0.1) !important; border-radius: 12px !important; overflow: hidden; box-shadow: 0 4px 20px rgba(0,0,0,0.08); }
        ul[role="listbox"] { background: #ffffff !important; padding: 4px; }
        ul[role="listbox"] li { color: #0f172a !important; border-radius: 8px; margin: 2px 0; }
        ul[role="listbox"] li:hover { background: #f1f5f9 !important; color: #4338ca !important; }
        .metric-card { background: rgba(255,255,255,0.9); border: 1px solid rgba(0,0,0,0.05); border-radius: 14px; padding: 20px; text-align: center; box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05); transition: transform 0.3s, box-shadow 0.3s; }
        .metric-card:hover { transform: translateY(-5px); box-shadow: 0 10px 25px rgba(99,102,241,0.2); }
        .metric-card .label { font-size: 11px; text-transform: uppercase; letter-spacing: 1.5px; color: #64748b; }
        .metric-card .value { font-size: 30px; font-weight: 700; color: #4f46e5; font-family: 'JetBrains Mono', monospace; }
        .section-header { font-size: 20px; font-weight: 700; color: #4338ca; border-bottom: 2px solid rgba(99,102,241,0.2); padding-bottom: 8px; margin-bottom: 16px; }
        .info-card { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px; margin-bottom: 12px; color: #334155; box-shadow: 0 2px 5px rgba(0,0,0,0.02); }
        .info-card strong { color: #4f46e5; }
        .swot-s { background: #f0fdf4; border: 1px solid #86efac; border-radius: 12px; padding: 16px; color: #166534; }
        .swot-w { background: #fef2f2; border: 1px solid #fca5a5; border-radius: 12px; padding: 16px; color: #991b1b; }
        .swot-o { background: #eff6ff; border: 1px solid #93c5fd; border-radius: 12px; padding: 16px; color: #1e40af; }
        .swot-t { background: #fffbeb; border: 1px solid #fcd34d; border-radius: 12px; padding: 16px; color: #92400e; }
        .swot-title { font-weight: 700; font-size: 13px; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 10px; color: #1e293b;}
        .swot-item { font-size: 13px; color: #374151; padding: 4px 0; border-bottom: 1px solid rgba(0,0,0,0.05); }
        .hero-banner { background: linear-gradient(135deg, #ffffff 0%, #f8fafc 100%); border: 1px solid rgba(99,102,241,0.15); border-radius: 24px; padding: 48px 40px; margin-bottom: 32px; text-align: center; box-shadow: 0 12px 36px rgba(99,102,241,0.08), inset 0 0 0 1px rgba(255,255,255,0.8); position: relative; overflow: hidden; }
        .hero-banner::before { content: ''; position: absolute; top: 0; left: 0; right: 0; height: 4px; background: linear-gradient(90deg, #4338ca, #7e22ce, #ec4899); }
        .hero-title { font-size: 42px; font-weight: 800; background: linear-gradient(to right, #4338ca, #7e22ce, #ec4899); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 12px; letter-spacing: -0.5px; }
        .hero-subtitle { font-size: 15px; color: #475569; letter-spacing: 2px; text-transform: uppercase; font-weight: 500; }
        .hero-tag { display: inline-block; background: #ffffff; border: 1px solid #c7d2fe; border-radius: 20px; padding: 6px 16px; font-size: 12px; color: #4338ca; margin: 6px; letter-spacing: 1px; font-weight: 600; box-shadow: 0 4px 12px rgba(99,102,241,0.08); transition: transform 0.2s, box-shadow 0.2s; }
        .hero-tag:hover { box-shadow: 0 6px 16px rgba(99,102,241,0.12); transform: translateY(-2px); }
        .stButton > button { background: linear-gradient(135deg, #4f46e5, #6366f1) !important; border: none !important; border-radius: 10px !important; color: white !important; font-weight: 600 !important; box-shadow: 0 4px 15px rgba(99,102,241,0.2) !important; }
        .comp-table { width: 100%; border-collapse: collapse; font-size: 13px; }
        .comp-table th { background: #eef2ff; color: #4338ca; border-bottom: 2px solid #c7d2fe; padding: 10px 14px; text-align: left; font-weight: 600; }
        .comp-table td { border-bottom: 1px solid #f1f5f9; color: #334155; padding: 10px 14px; }
        .comp-table tr:hover td { background: #f8faff; }
        .rec-invest { background: #d1fae5; border: 1px solid #34d399; color: #065f46; border-radius: 10px; padding: 12px 24px; font-size: 18px; font-weight: 700; text-align: center; letter-spacing: 2px; }
        .rec-watchlist { background: #fef3c7; border: 1px solid #f59e0b; color: #92400e; border-radius: 10px; padding: 12px 24px; font-size: 18px; font-weight: 700; text-align: center; letter-spacing: 2px; }
        .rec-avoid { background: #fee2e2; border: 1px solid #f87171; color: #991b1b; border-radius: 10px; padding: 12px 24px; font-size: 18px; font-weight: 700; text-align: center; letter-spacing: 2px; }
        .chat-user { background: #e0e7ff; border: 1px solid #c7d2fe; border-radius: 14px 14px 2px 14px; padding: 12px 16px; text-align: right; color: #3730a3; margin: 8px 0; font-size: 13px; }
        .chat-ai { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 2px 14px 14px 14px; padding: 12px 16px; color: #1e293b; margin: 8px 0; font-size: 13px; line-height: 1.7; box-shadow: 0 2px 8px rgba(0,0,0,0.06); }
        .bullet-item { background: #f8faff; border-left: 3px solid #6366f1; padding: 8px 14px; margin: 6px 0; border-radius: 0 8px 8px 0; font-size: 13px; color: #374151; box-shadow: 0 1px 4px rgba(99,102,241,0.06); }
        .score-bar-container { margin: 8px 0; }
        .score-bar-label { font-size: 12px; color: #6b7280; display: flex; justify-content: space-between; margin-bottom: 4px; }
        .score-bar-bg { background: #f1f5f9; border-radius: 6px; height: 8px; overflow: hidden; border: 1px solid #e2e8f0; }
        .score-bar-fill { height: 100%; border-radius: 6px; transition: width 0.4s ease; }
        .stTabs [data-baseweb="tab-list"] { background: #f1f5f9; border-radius: 12px; padding: 4px; gap: 4px; border: 1px solid #e2e8f0; }
        .stTabs [data-baseweb="tab"] { background: transparent; color: #6b7280; border-radius: 9px; font-size: 13px; font-weight: 500; }
        .stTabs [aria-selected="true"] { background: #ffffff !important; color: #4338ca !important; box-shadow: 0 1px 6px rgba(99,102,241,0.15) !important; font-weight: 600 !important; }
        .stTextInput input, .stSelectbox select, .stTextArea textarea { background: #ffffff !important; border: 1px solid #d1d5db !important; border-radius: 10px !important; color: #1e293b !important; }
        .stTextInput input:focus, .stTextArea textarea:focus { border-color: #6366f1 !important; box-shadow: 0 0 0 3px rgba(99,102,241,0.12) !important; }
        div[data-testid="stExpander"] { background: #ffffff; border: 1px solid #e5e7eb; border-radius: 12px; box-shadow: 0 1px 6px rgba(0,0,0,0.05); }
        hr { border-color: #e5e7eb !important; }
        ::-webkit-scrollbar { width: 6px; }
        ::-webkit-scrollbar-track { background: #f1f5f9; }
        ::-webkit-scrollbar-thumb { background: #c7d2fe; border-radius: 6px; }
        ::-webkit-scrollbar-thumb:hover { background: #818cf8; }
        </style>
        """,
        unsafe_allow_html=True,
    )
# ─── SESSION STATE ────────────────────────────────────────────────────────────
if "agent" not in st.session_state:
    st.session_state.agent = MarketIntelligenceAgent()
if "company_data" not in st.session_state:
    st.session_state.company_data = None
if "industry_data" not in st.session_state:
    st.session_state.industry_data = None
if "comparison_data" not in st.session_state:
    st.session_state.comparison_data = None
if "forecast_data" not in st.session_state:
    st.session_state.forecast_data = None
if "portfolio_data" not in st.session_state:
    st.session_state.portfolio_data = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "active_tab" not in st.session_state:
    st.session_state.active_tab = "Company Analysis"

agent: MarketIntelligenceAgent = st.session_state.agent

# ─── HELPER FUNCTIONS ─────────────────────────────────────────────────────────

def _score_color(score: int) -> str:
    if score >= 70:
        return "#16a34a"
    elif score >= 45:
        return "#d97706"
    return "#dc2626"


def _risk_color(score: int) -> str:
    if score >= 65:
        return "#dc2626"
    elif score >= 40:
        return "#d97706"
    return "#16a34a"


def render_score_bar(label: str, value: int, is_risk: bool = False) -> None:
    color = _risk_color(value) if is_risk else _score_color(value)
    st.markdown(
        f"""
<div class="score-bar-container">
    <div class="score-bar-label"><span>{label}</span><span style="color:{color};font-weight:700">{value}/100</span></div>
    <div class="score-bar-bg"><div class="score-bar-fill" style="width:{value}%;background:{color};"></div></div>
</div>""",
        unsafe_allow_html=True,
    )


def render_bullet(text: str, color: str = "#6366f1") -> None:
    st.markdown(
        f'<div class="bullet-item" style="border-left-color:{color};">{text}</div>',
        unsafe_allow_html=True,
    )


def render_rec_badge(rec: str) -> None:
    icons = {"INVEST": "🟢", "WATCHLIST": "🟡", "AVOID": "🔴"}
    css_class = f"rec-{rec.lower()}"
    st.markdown(
        f'<div class="{css_class}">{icons.get(rec,"⚪")} {rec}</div>',
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, sub: str = "", color: str = "#4f46e5") -> None:
    st.markdown(
        f"""
<div class="metric-card">
    <div class="label">{label}</div>
    <div class="value" style="color:{color};">{value}</div>
    <div class="sub">{sub}</div>
</div>""",
        unsafe_allow_html=True,
    )


def radar_chart(scores: Dict, title: str = "Score Radar") -> go.Figure:
    labels = list(scores.keys())
    values = [scores[k] for k in labels]
    labels_fmt = [l.replace("_", " ").title() for l in labels]
    fig = go.Figure(
        go.Scatterpolar(
            r=values + [values[0]],
            theta=labels_fmt + [labels_fmt[0]],
            fill="toself",
            fillcolor="rgba(99,102,241,0.12)",
            line=dict(color="#6366f1", width=2),
            marker=dict(color="#4f46e5", size=6),
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(color="#94a3b8", size=14)),
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0, 100], tickfont=dict(color="#9ca3af", size=9), gridcolor="rgba(255,255,255,0.1)"),
            angularaxis=dict(tickfont=dict(color="#94a3b8", size=10), gridcolor="rgba(255,255,255,0.1)"),
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=50, b=20, l=30, r=30),
        height=320,
    )
    return fig


def gauge_chart(value: int, title: str, color: str = "#6366f1") -> go.Figure:
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": title, "font": {"color": "#6b7280", "size": 12}},
            number={"font": {"color": "#1e1b4b", "size": 28}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#d1d5db", "tickfont": {"color": "#9ca3af", "size": 9}},
                "bar": {"color": color},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 1,
                "bordercolor": "#e0e7ff",
                "steps": [
                    {"range": [0, 40], "color": "rgba(239,68,68,0.08)"},
                    {"range": [40, 70], "color": "rgba(245,158,11,0.08)"},
                    {"range": [70, 100], "color": "rgba(22,163,74,0.08)"},
                ],
            },
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(t=30, b=10, l=15, r=15),
        height=220,
        font=dict(color="#94a3b8"),
    )
    return fig


def bar_comparison_chart(comp_data: Dict) -> go.Figure:
    scores_a = comp_data.get("scores", {}).get("company_a", {})
    scores_b = comp_data.get("scores", {}).get("company_b", {})
    co_a = comp_data.get("company_a", "Company A")
    co_b = comp_data.get("company_b", "Company B")
    metrics = ["trend_score", "risk_score", "market_strength_score", "opportunity_score", "innovation_score", "esg_score"]
    labels = [m.replace("_", " ").title() for m in metrics]
    vals_a = [scores_a.get(m, 0) for m in metrics]
    vals_b = [scores_b.get(m, 0) for m in metrics]
    fig = go.Figure()
    fig.add_trace(go.Bar(name=co_a, x=labels, y=vals_a, marker_color="#6366f1", marker_line_color="rgba(0,0,0,0)", opacity=0.85))
    fig.add_trace(go.Bar(name=co_b, x=labels, y=vals_b, marker_color="#10b981", marker_line_color="rgba(0,0,0,0)", opacity=0.85))
    fig.update_layout(
        barmode="group",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8", size=11),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#94a3b8")),
        xaxis=dict(gridcolor="rgba(255,255,255,0.06)", tickfont=dict(size=10)),
        yaxis=dict(range=[0, 110], gridcolor="rgba(255,255,255,0.08)"),
        margin=dict(t=20, b=20, l=20, r=20),
        height=320,
    )
    return fig


def sentiment_pie(label: str, confidence: int) -> go.Figure:
    sent_colors = {"Positive": "#16a34a", "Neutral": "#d97706", "Negative": "#dc2626"}
    color = sent_colors.get(label, "#6b7280")
    fig = go.Figure(
        go.Pie(
            labels=[label, "Remaining"],
            values=[confidence, 100 - confidence],
            hole=0.72,
            marker=dict(colors=[color, "rgba(241,245,249,0.9)"], line=dict(width=0)),
            textinfo="none",
            hoverinfo="none",
        )
    )
    fig.add_annotation(
        text=f"<b>{label}</b>",
        x=0.5, y=0.55, showarrow=False,
        font=dict(color=color, size=14),
    )
    fig.add_annotation(
        text=f"{confidence}%",
        x=0.5, y=0.38, showarrow=False,
        font=dict(color="#1e293b", size=20, family="JetBrains Mono"),
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        margin=dict(t=10, b=10, l=10, r=10),
        height=220,
    )
    return fig


def waterfall_scores(scores: Dict, title: str = "Score Breakdown") -> go.Figure:
    labels = [k.replace("_", " ").title() for k in scores.keys()]
    values = list(scores.values())
    colors = [_score_color(v) for v in values]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            marker_line_color="rgba(0,0,0,0)",
            text=[f"{v}" for v in values],
            textposition="outside",
            textfont=dict(color="#94a3b8", size=11),
            opacity=0.85,
        )
    )
    fig.update_layout(
        title=dict(text=title, font=dict(color="#94a3b8", size=13)),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8"),
        yaxis=dict(range=[0, 115], gridcolor="rgba(255,255,255,0.08)"),
        xaxis=dict(gridcolor="rgba(255,255,255,0.05)"),
        margin=dict(t=40, b=20, l=20, r=20),
        height=280,
    )
    return fig


# ─── SIDEBAR ─────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown(
        """
<div style="text-align:center;padding:16px 0 8px 0;">
    <div style="font-size:32px;margin-bottom:6px;">📈</div>
    <div style="font-size:15px;font-weight:700;color:#4338ca;letter-spacing:0.5px;">AI Trend Intelligence</div>
    <div style="font-size:10px;color:#9ca3af;letter-spacing:1.5px;text-transform:uppercase;margin-top:4px;">Market Intelligence Platform</div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.divider()

    nav_options = [
        "🏠 Overview",
        "🔍 Company Analysis",
        "🏭 Industry Intelligence",
        "⚔️ Competitor Comparison",
        "📅 Market Forecast",
        "💼 Portfolio Analyzer",
        "👾 AI Chat Assistant",
        "📰 Market Brief",
        "📄 Report Generator",
    ]
    selected_nav = st.selectbox("Navigation", nav_options, label_visibility="collapsed")

    st.divider()

    # API status indicator removed


# ─── HERO HEADER ─────────────────────────────────────────────────────────────

st.markdown(
    """
<div class="hero-banner">
    <div class="hero-title">AI Predictive Trend Intelligence System</div>
    <div class="hero-subtitle">Intelligent Market Forecasting and Opportunity Detection Platform</div>
</div>
""",
    unsafe_allow_html=True,
)

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1: OVERVIEW DASHBOARD
# ═══════════════════════════════════════════════════════════════════════════════

if "Overview" in selected_nav:
    st.markdown('<div class="section-header">📊 Platform Overview</div>', unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("🏢 Companies Analyzed", str(len([x for x in [st.session_state.company_data, st.session_state.comparison_data] if x])), "Sessions", "#6366f1")
    with col2:
        render_metric_card("👾 AI Model", "LLaMA 3.3", "70B Parameters", "#7c3aed")
    with col3:
        render_metric_card("🏭 Industries", "7", "Sectors Covered", "#0891b2")
    with col4:
        render_metric_card("🔬 Analysis Modes", "8", "Intelligence Types", "#d97706")

    st.markdown("<br>", unsafe_allow_html=True)

    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.markdown('<div class="section-header">⚡ Platform Capabilities</div>', unsafe_allow_html=True)
        capabilities = [
            ("🔍", "Company Research Engine", "Deep-dive company intelligence with market position, trends, and business signals"),
            ("📰", "News Intelligence", "AI-synthesized market news, movement insights, and strategic business updates"),
            ("🧠", "Sentiment Analysis", "Positive/Neutral/Negative classification with investor confidence scoring"),
            ("📊", "SWOT Generator", "Dynamic AI-powered Strengths, Weaknesses, Opportunities, Threats analysis"),
            ("📈", "Trend Score Engine", "Composite scoring using sentiment, growth indicators, and market signals"),
            ("⚠️", "Risk Assessment", "Investment safety scoring and business risk quantification"),
            ("🎯", "Strategic Finder", "INVEST / WATCHLIST / AVOID recommendations with AI reasoning"),
            ("👾", "Explainable AI", "Transparent decision rationale and key factor breakdown"),
        ]
        for icon, title, desc in capabilities:
            st.markdown(
                f'<div class="info-card"><strong>{icon} {title}</strong><br><span style="color:#9ca3af;font-size:12px;">{desc}</span></div>',
                unsafe_allow_html=True,
            )

    with col_b:
        st.markdown('<div class="section-header">🚀 Quick Start</div>', unsafe_allow_html=True)
        st.markdown(
            """
<div class="info-card">
<strong>🎉 Getting Started</strong><br><br>
1️⃣ Select a module from the sidebar navigation<br>
2️⃣ Enter a company name or select an industry<br>
3️⃣ Click Analyze to run the AI intelligence engine<br>
4️⃣ Explore scores, charts, SWOT, and recommendations<br>
5️⃣ Download professional PDF reports for presentations<br><br>
<strong>🛠️ Supported Analyses:</strong><br>
Company deep-dives • Industry briefings • Competitor battles • Market forecasts • Portfolio analysis • AI chat assistant
</div>
""",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="section-header">🏭 Supported Industries</div>', unsafe_allow_html=True)
        for ind in INDUSTRIES:
            st.markdown(f'<div class="bullet-item">🏷️ {ind}</div>', unsafe_allow_html=True)

        if st.session_state.company_data:
            cd = st.session_state.company_data
            st.markdown('<div class="section-header" style="margin-top:16px;">📌 Last Analysis Snapshot</div>', unsafe_allow_html=True)
            render_rec_badge(cd.get("recommendation", "WATCHLIST"))
            st.markdown(f'<div class="info-card"><strong>{cd.get("company","")}</strong> — {cd.get("industry","")}</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2: COMPANY ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════════

elif "Company Analysis" in selected_nav:
    st.markdown('<div class="section-header">🔍 Company Research Engine</div>', unsafe_allow_html=True)

    with st.container():
        col1, col2, col3 = st.columns([2, 1.5, 1])
        with col1:
            company_input = st.text_input("🏢 Company Name", placeholder="e.g. Tesla, Apple, TCS, Reliance...", key="company_input")
        with col2:
            industry_hint = st.selectbox("🏭 Industry Hint (Optional)", ["Auto-Detect"] + INDUSTRIES, key="industry_hint")
        with col3:
            st.markdown("<br>", unsafe_allow_html=True)
            analyze_btn = st.button("🔍 Analyze Company", use_container_width=True)

    if analyze_btn and company_input:
        if not agent.configured:
            st.error("⚠️ Groq API key missing. Please add GROQ_API_KEY to your .env file.")
        else:
            with st.spinner(f"🧠 Running intelligence analysis for **{company_input}**..."):
                hint = "" if industry_hint == "Auto-Detect" else industry_hint
                st.session_state.company_data = agent.analyze_company(company_input, hint)

    cd = st.session_state.company_data
    if cd:
        company_name = cd.get("company", company_input if 'company_input' in dir() else "Company")
        scores = cd.get("scores", {})
        sentiment = cd.get("sentiment", {})
        swot = cd.get("swot", {})

        # ── ROW 1: Key Metrics ──
        st.markdown("<br>", unsafe_allow_html=True)
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        with c1:
            render_metric_card("📈 Trend Score", str(scores.get("trend_score", 0)), "out of 100", _score_color(scores.get("trend_score", 0)))
        with c2:
            render_metric_card("⚠️ Risk Score", str(scores.get("risk_score", 0)), "out of 100", _risk_color(scores.get("risk_score", 0)))
        with c3:
            render_metric_card("🛡️ Safety Score", str(scores.get("investment_safety_score", 0)), "out of 100", _score_color(scores.get("investment_safety_score", 0)))
        with c4:
            render_metric_card("🌱 Growth Score", str(scores.get("growth_score", 0)), "out of 100", _score_color(scores.get("growth_score", 0)))
        with c5:
            render_metric_card("💪 Mkt Strength", str(scores.get("market_strength_score", 0)), "out of 100", _score_color(scores.get("market_strength_score", 0)))
        with c6:
            render_metric_card("💡 Innovation", str(cd.get("innovation_index", 0)), "out of 100", "#7c3aed")

        st.markdown("<br>", unsafe_allow_html=True)

        # ── ROW 2: Recommendation + Sentiment + Gauge ──
        col_rec, col_sent, col_gauge = st.columns([1, 1, 1])
        with col_rec:
            st.markdown('<div class="section-header">🎯 Recommendation</div>', unsafe_allow_html=True)
            render_rec_badge(cd.get("recommendation", "WATCHLIST"))
            st.markdown("<br>", unsafe_allow_html=True)
            render_score_bar("📈 Trend Score", scores.get("trend_score", 0))
            render_score_bar("⚠️ Risk Score", scores.get("risk_score", 0), is_risk=True)
            render_score_bar("🛡️ Safety Score", scores.get("investment_safety_score", 0))
            render_score_bar("🌱 Growth Score", scores.get("growth_score", 0))
            render_score_bar("💪 Market Strength", scores.get("market_strength_score", 0))

        with col_sent:
            st.markdown('<div class="section-header">🧠 Sentiment Analysis</div>', unsafe_allow_html=True)
            st.plotly_chart(
                sentiment_pie(sentiment.get("label", "Neutral"), sentiment.get("confidence", 50)),
                use_container_width=True, config={"displayModeBar": False},
            )
            st.markdown(
                f'<div class="info-card" style="text-align:center;"><strong>👥 Investor Confidence:</strong> {sentiment.get("investor_confidence", 0)}%<br><span style="font-size:12px;color:#9ca3af;">{sentiment.get("explanation","")[:120]}</span></div>',
                unsafe_allow_html=True,
            )

        with col_gauge:
            st.markdown('<div class="section-header">📊 Score Radar</div>', unsafe_allow_html=True)
            st.plotly_chart(
                radar_chart(scores, f"{company_name} Scores"),
                use_container_width=True, config={"displayModeBar": False},
            )

        st.markdown("<br>", unsafe_allow_html=True)

        # ── TABS FOR DETAILED SECTIONS ──
        tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8 = st.tabs([
            "📋 Overview", "📰 Market Intel", "📊 SWOT", "📈 Growth & Risk",
            "💡 Opportunities", "👾 Explainable AI", "💰 Financials", "🌐 More Intel"
        ])

        # TAB 1: OVERVIEW
        with tab1:
            st.markdown('<div class="section-header">🏢 Company Overview</div>', unsafe_allow_html=True)
            col_a, col_b = st.columns([3, 2])
            with col_a:
                st.markdown(f'<div class="info-card">{cd.get("overview","")}</div>', unsafe_allow_html=True)
                st.markdown('<div class="section-header" style="font-size:15px;">📍 Market Position</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="info-card">{cd.get("market_position","")}</div>', unsafe_allow_html=True)
                st.markdown('<div class="section-header" style="font-size:15px;">💬 Public Perception</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="info-card">{cd.get("public_perception","")}</div>', unsafe_allow_html=True)
                st.markdown('<div class="section-header" style="font-size:15px;">⚔️ Competitive Landscape</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="info-card">{cd.get("competitive_landscape","")}</div>', unsafe_allow_html=True)
            with col_b:
                st.markdown('<div class="section-header" style="font-size:15px;">📝 Executive Summary</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="info-card">{cd.get("executive_summary","")}</div>', unsafe_allow_html=True)
                st.markdown('<div class="section-header" style="font-size:15px;">📏 Key Metrics</div>', unsafe_allow_html=True)
                st.markdown(
                    f"""<div class="info-card">
<strong>🏦 Market Cap Tier:</strong> {cd.get("market_cap_tier","")}<br>
<strong>🏭 Industry:</strong> {cd.get("industry","")}<br>
<strong>🌿 ESG Score:</strong> {cd.get("esg_score",0)}/100<br>
<strong>💡 Innovation Index:</strong> {cd.get("innovation_index",0)}/100<br>
<strong>👥 Analyst Consensus:</strong> {cd.get("analyst_consensus","")}<br>
<strong>🎯 Price Target Outlook:</strong> {cd.get("price_target_outlook","")}</div>""",
                    unsafe_allow_html=True,
                )

        # TAB 2: MARKET INTEL
        with tab2:
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown('<div class="section-header">📰 News Intelligence</div>', unsafe_allow_html=True)
                for item in cd.get("news_intelligence", []):
                    render_bullet(item, "#7c3aed")
            with col_b:
                st.markdown('<div class="section-header">📈 Business Trends</div>', unsafe_allow_html=True)
                for item in cd.get("business_trends", []):
                    render_bullet(item, "#0891b2")

        # TAB 3: SWOT
        with tab3:
            st.markdown('<div class="section-header">📊 SWOT Analysis</div>', unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown('<div class="swot-s"><div class="swot-title" style="color:#15803d;">✅ Strengths</div>', unsafe_allow_html=True)
                for s in swot.get("strengths", []):
                    st.markdown(f'<div class="swot-item">• {s}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown('<div class="swot-o"><div class="swot-title" style="color:#1d4ed8;">🎯 Opportunities</div>', unsafe_allow_html=True)
                for s in swot.get("opportunities", []):
                    st.markdown(f'<div class="swot-item">• {s}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
            with c2:
                st.markdown('<div class="swot-w"><div class="swot-title" style="color:#b91c1c;">⚠️ Weaknesses</div>', unsafe_allow_html=True)
                for s in swot.get("weaknesses", []):
                    st.markdown(f'<div class="swot-item">• {s}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown('<div class="swot-t"><div class="swot-title" style="color:#b45309;">🔥 Threats</div>', unsafe_allow_html=True)
                for s in swot.get("threats", []):
                    st.markdown(f'<div class="swot-item">• {s}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

        # TAB 4: GROWTH & RISK
        with tab4:
            st.plotly_chart(waterfall_scores(scores, "📊 Score Breakdown"), use_container_width=True, config={"displayModeBar": False})
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown('<div class="section-header">🌱 Growth Indicators</div>', unsafe_allow_html=True)
                for item in cd.get("growth_indicators", []):
                    render_bullet(item, "#16a34a")
            with col_b:
                st.markdown('<div class="section-header">⚠️ Key Risks</div>', unsafe_allow_html=True)
                for item in cd.get("risks", []):
                    render_bullet(item, "#dc2626")

        # TAB 5: OPPORTUNITIES
        with tab5:
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown('<div class="section-header">💡 Strategic Opportunities</div>', unsafe_allow_html=True)
                for item in cd.get("strategic_opportunities", []):
                    render_bullet(item, "#d97706")
            with col_b:
                st.markdown('<div class="section-header">🚀 Key Catalysts</div>', unsafe_allow_html=True)
                for item in cd.get("catalysts", []):
                    render_bullet(item, "#7c3aed")
                st.markdown('<div class="section-header">💨 Key Headwinds</div>', unsafe_allow_html=True)
                for item in cd.get("headwinds", []):
                    render_bullet(item, "#6b7280")

        # TAB 6: EXPLAINABLE AI
        with tab6:
            st.markdown('<div class="section-header">👾 Explainable AI Decision Engine</div>', unsafe_allow_html=True)
            xai = cd.get("explainable_ai", {})
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown('<div class="section-header" style="font-size:15px;">📝 Recommendation Rationale</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="info-card">{xai.get("recommendation_reason","")}</div>', unsafe_allow_html=True)
            with col_b:
                st.markdown('<div class="section-header" style="font-size:15px;">⚠️ Risk Analysis Rationale</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="info-card">{xai.get("risk_reason","")}</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-header" style="font-size:15px;">🔑 Key Decision Factors</div>', unsafe_allow_html=True)
            for factor in xai.get("key_factors", []):
                render_bullet(factor, "#6366f1")

        # TAB 7: FINANCIALS
        with tab7:
            st.markdown('<div class="section-header">💰 Financial Outlook</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="info-card">{cd.get("financial_outlook","")}</div>', unsafe_allow_html=True)
            col_a, col_b, col_c = st.columns(3)
            with col_a:
                st.plotly_chart(gauge_chart(scores.get("growth_score", 0), "🌱 Growth Score", "#16a34a"), use_container_width=True, config={"displayModeBar": False})
            with col_b:
                st.plotly_chart(gauge_chart(scores.get("investment_safety_score", 0), "🛡️ Safety Score", "#6366f1"), use_container_width=True, config={"displayModeBar": False})
            with col_c:
                st.plotly_chart(gauge_chart(scores.get("risk_score", 0), "⚠️ Risk Score", "#dc2626"), use_container_width=True, config={"displayModeBar": False})

        # TAB 8: ADDITIONAL INTEL
        with tab8:
            st.markdown('<div class="section-header">🌐 Additional Intelligence Signals</div>', unsafe_allow_html=True)
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown(
                    f"""<div class="info-card">
<strong>🏦 Market Cap Tier:</strong> {cd.get("market_cap_tier","")}<br>
<strong>🌿 ESG Score:</strong> {cd.get("esg_score",0)}/100<br>
<strong>💡 Innovation Index:</strong> {cd.get("innovation_index",0)}/100<br>
<strong>👥 Analyst Consensus:</strong> {cd.get("analyst_consensus","")}<br>
<strong>🎯 Price Target Outlook:</strong> {cd.get("price_target_outlook","")}
</div>""",
                    unsafe_allow_html=True,
                )
                st.markdown('<div class="section-header" style="font-size:15px;">💬 Sentiment Explanation</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="info-card">{sentiment.get("explanation","")}</div>', unsafe_allow_html=True)
            with col_b:
                extra_scores = {
                    "ESG Score": cd.get("esg_score", 0),
                    "Innovation Index": cd.get("innovation_index", 0),
                    "Investor Confidence": sentiment.get("investor_confidence", 0),
                    "Sentiment Confidence": sentiment.get("confidence", 0),
                }
                st.plotly_chart(waterfall_scores(extra_scores, "🔬 Extended Intelligence Scores"), use_container_width=True, config={"displayModeBar": False})

        


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3: INDUSTRY INTELLIGENCE
# ═══════════════════════════════════════════════════════════════════════════════

elif "Industry Intelligence" in selected_nav:
    st.markdown('<div class="section-header">🏭 Industry Intelligence Engine</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([2, 1])
    with col1:
        selected_industry = st.selectbox("🏭 Select Industry", INDUSTRIES)
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        ind_analyze_btn = st.button("🔍 Analyze Industry", use_container_width=True)

    if ind_analyze_btn:
        if not agent.configured:
            st.error("⚠️ Groq API key missing.")
        else:
            with st.spinner(f"🔬 Analyzing {selected_industry}..."):
                st.session_state.industry_data = agent.analyze_industry(selected_industry)

    ind = st.session_state.industry_data
    if ind:
        ind_scores = ind.get("scores", {})
        ind_swot = ind.get("industry_swot", {})

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_metric_card("🌱 Growth Score", str(ind_scores.get("sector_growth_score", 0)), "Sector Growth", _score_color(ind_scores.get("sector_growth_score", 0)))
        with c2:
            render_metric_card("⚠️ Risk Score", str(ind_scores.get("risk_score", 0)), "Market Risk", _risk_color(ind_scores.get("risk_score", 0)))
        with c3:
            render_metric_card("💡 Innovation Score", str(ind_scores.get("innovation_score", 0)), "Tech Disruption", _score_color(ind_scores.get("innovation_score", 0)))
        with c4:
            render_metric_card("💰 Investment Score", str(ind_scores.get("investment_attractiveness", 0)), "Attractiveness", _score_color(ind_scores.get("investment_attractiveness", 0)))

        st.markdown("<br>", unsafe_allow_html=True)

        tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
            "📋 Overview", "📊 SWOT", "🌱 Growth", "⚠️ Risks",
            "🏢 Top Players", "🔬 Technology", "🔮 Outlook"
        ])

        with tab1:
            col_a, col_b = st.columns([3, 2])
            with col_a:
                st.markdown('<div class="section-header">📝 Executive Summary</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="info-card">{ind.get("executive_summary","")}</div>', unsafe_allow_html=True)
                st.markdown('<div class="section-header" style="font-size:15px;">📈 Sector Trends</div>', unsafe_allow_html=True)
                for t in ind.get("sector_trends", []):
                    render_bullet(t, "#6366f1")
            with col_b:
                st.plotly_chart(radar_chart(ind_scores, f"{selected_industry} Scores"), use_container_width=True, config={"displayModeBar": False})
                st.markdown(
                    f'<div class="info-card"><strong>📜 Regulatory Environment:</strong><br>{ind.get("regulatory_environment","")}</div>',
                    unsafe_allow_html=True,
                )

        with tab2:
            c1, c2 = st.columns(2)
            with c1:
                st.markdown('<div class="swot-s"><div class="swot-title" style="color:#15803d;">✅ Industry Strengths</div>', unsafe_allow_html=True)
                for s in ind_swot.get("strengths", []):
                    st.markdown(f'<div class="swot-item">• {s}</div>', unsafe_allow_html=True)
                st.markdown('</div><br>', unsafe_allow_html=True)
                st.markdown('<div class="swot-o"><div class="swot-title" style="color:#1d4ed8;">🎯 Opportunities</div>', unsafe_allow_html=True)
                for s in ind_swot.get("opportunities", []):
                    st.markdown(f'<div class="swot-item">• {s}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
            with c2:
                st.markdown('<div class="swot-w"><div class="swot-title" style="color:#b91c1c;">⚠️ Weaknesses</div>', unsafe_allow_html=True)
                for s in ind_swot.get("weaknesses", []):
                    st.markdown(f'<div class="swot-item">• {s}</div>', unsafe_allow_html=True)
                st.markdown('</div><br>', unsafe_allow_html=True)
                st.markdown('<div class="swot-t"><div class="swot-title" style="color:#b45309;">🔥 Threats</div>', unsafe_allow_html=True)
                for s in ind_swot.get("threats", []):
                    st.markdown(f'<div class="swot-item">• {s}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

        with tab3:
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown('<div class="section-header">🌱 Growth Opportunities</div>', unsafe_allow_html=True)
                for item in ind.get("growth_opportunities", []):
                    render_bullet(item, "#16a34a")
            with col_b:
                st.markdown('<div class="section-header">💡 Investment Themes</div>', unsafe_allow_html=True)
                for item in ind.get("investment_themes", []):
                    render_bullet(item, "#d97706")

        with tab4:
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown('<div class="section-header">⚠️ Market Risks</div>', unsafe_allow_html=True)
                for item in ind.get("market_risks", []):
                    render_bullet(item, "#dc2626")
            with col_b:
                st.markdown('<div class="section-header">🛡️ Strategic Recommendations</div>', unsafe_allow_html=True)
                for item in ind.get("strategic_recommendations", []):
                    render_bullet(item, "#7c3aed")

        with tab5:
            st.markdown('<div class="section-header">🏢 Top Players in Sector</div>', unsafe_allow_html=True)
            players = ind.get("top_players", [])
            if players:
                cols = st.columns(min(len(players), 4))
                for i, player in enumerate(players[:8]):
                    with cols[i % min(len(players), 4)]:
                        st.markdown(f'<div class="info-card" style="text-align:center;"><strong>🏢 {player}</strong></div>', unsafe_allow_html=True)

        with tab6:
            st.markdown('<div class="section-header">🔬 Emerging Technologies</div>', unsafe_allow_html=True)
            for item in ind.get("emerging_technologies", []):
                render_bullet(item, "#6366f1")
            st.markdown(
                f'<div class="info-card"><strong>💥 Disruption Risk:</strong> {ind.get("disruption_risk","")}</div>',
                unsafe_allow_html=True,
            )
            st.markdown(
                f'<div class="info-card"><strong>📏 Market Size Outlook:</strong> {ind.get("market_size_outlook","")}</div>',
                unsafe_allow_html=True,
            )

        with tab7:
            st.markdown('<div class="section-header">🔮 Five-Year Sector Outlook</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="info-card">{ind.get("five_year_outlook","")}</div>', unsafe_allow_html=True)
            st.plotly_chart(waterfall_scores(ind_scores, f"{selected_industry} Intelligence Scores"), use_container_width=True, config={"displayModeBar": False})


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4: COMPETITOR COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════

elif "Competitor Comparison" in selected_nav:
    st.markdown('<div class="section-header">⚔️ Competitive Intelligence Engine</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns([2, 2, 1])
    with col1:
        comp_a = st.text_input("🏢 Company A", placeholder="e.g. Tesla, Apple, Amazon...")
    with col2:
        comp_b = st.text_input("🏢 Company B", placeholder="e.g. BYD, Samsung, Walmart...")
    with col3:
        st.markdown("<br>", unsafe_allow_html=True)
        comp_btn = st.button("⚔️ Compare Now", use_container_width=True)

    st.markdown('<div style="font-size:12px;color:#9ca3af;margin:8px 0 4px 0;">⚡ Quick Presets:</div>', unsafe_allow_html=True)
    preset_col = st.columns(5)
    presets = [("Tesla vs BYD", "Tesla", "BYD"), ("Apple vs Samsung", "Apple", "Samsung"),
               ("Amazon vs Walmart", "Amazon", "Walmart"), ("Google vs Microsoft", "Google", "Microsoft"),
               ("Nvidia vs AMD", "Nvidia", "AMD")]
    for i, (label, a, b) in enumerate(presets):
        with preset_col[i]:
            if st.button(label, key=f"preset_{i}", use_container_width=True):
                st.session_state["comp_a_prefill"] = a
                st.session_state["comp_b_prefill"] = b

    if comp_btn and comp_a and comp_b:
        if not agent.configured:
            st.error("⚠️ Groq API key missing.")
        else:
            with st.spinner(f"⚔️ Comparing {comp_a} vs {comp_b}..."):
                st.session_state.comparison_data = agent.compare_companies(comp_a, comp_b)

    comp = st.session_state.comparison_data
    if comp:
        co_a = comp.get("company_a", "Company A")
        co_b = comp.get("company_b", "Company B")
        scores_a = comp.get("scores", {}).get("company_a", {})
        scores_b = comp.get("scores", {}).get("company_b", {})

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f'<div style="text-align:center;font-size:22px;font-weight:700;color:#1e1b4b;margin-bottom:16px;">🏆 {co_a} <span style="color:#9ca3af">vs</span> {co_b}</div>', unsafe_allow_html=True)

        c1, c2, c3 = st.columns([2, 1, 2])
        with c1:
            render_metric_card("📈 Trend Score", str(scores_a.get("trend_score", 0)), co_a, _score_color(scores_a.get("trend_score", 0)))
            st.markdown("<br>", unsafe_allow_html=True)
            render_metric_card("💪 Market Strength", str(scores_a.get("market_strength_score", 0)), co_a, _score_color(scores_a.get("market_strength_score", 0)))
        with c2:
            st.markdown('<div style="text-align:center;font-size:26px;font-weight:700;color:#9ca3af;padding-top:30px;">⚔️</div>', unsafe_allow_html=True)
        with c3:
            render_metric_card("📈 Trend Score", str(scores_b.get("trend_score", 0)), co_b, _score_color(scores_b.get("trend_score", 0)))
            st.markdown("<br>", unsafe_allow_html=True)
            render_metric_card("💪 Market Strength", str(scores_b.get("market_strength_score", 0)), co_b, _score_color(scores_b.get("market_strength_score", 0)))

        st.markdown("<br>", unsafe_allow_html=True)
        st.plotly_chart(bar_comparison_chart(comp), use_container_width=True, config={"displayModeBar": False})

        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📋 Summary", "🏆 Winners", "📊 SWOT Diff", "🎯 Recommendations", "📄 Full Details"
        ])

        with tab1:
            st.markdown(f'<div class="info-card">{comp.get("summary","")}</div>', unsafe_allow_html=True)
            col_a_col, col_b_col = st.columns(2)
            with col_a_col:
                st.plotly_chart(radar_chart(scores_a, co_a), use_container_width=True, config={"displayModeBar": False})
            with col_b_col:
                st.plotly_chart(radar_chart(scores_b, co_b), use_container_width=True, config={"displayModeBar": False})

        with tab2:
            st.markdown('<div class="section-header">🏆 Winners by Category</div>', unsafe_allow_html=True)
            winners = comp.get("winner_by_category", [])
            if winners:
                win_cols = st.columns(2)
                for i, w in enumerate(winners):
                    if isinstance(w, dict):
                        winner = w.get("winner", "")
                        color = "#16a34a" if winner == co_a else "#6366f1"
                        with win_cols[i % 2]:
                            st.markdown(
                                f'<div class="info-card"><strong style="color:#6b7280;">{w.get("category","")}</strong><br><span style="color:{color};font-weight:700;">🏆 {winner}</span></div>',
                                unsafe_allow_html=True,
                            )

        with tab3:
            st.markdown('<div class="section-header">📊 SWOT Differences</div>', unsafe_allow_html=True)
            for item in comp.get("swot_differences", []):
                render_bullet(item)
            col_a_col, col_b_col = st.columns(2)
            with col_a_col:
                st.markdown(f'<div class="section-header" style="font-size:14px;">🎯 Opportunities: {co_a}</div>', unsafe_allow_html=True)
                opps = comp.get("strategic_opportunities", [])
                for item in opps[:len(opps)//2 + 1]:
                    render_bullet(item, "#16a34a")
            with col_b_col:
                st.markdown(f'<div class="section-header" style="font-size:14px;">🎯 Opportunities: {co_b}</div>', unsafe_allow_html=True)
                for item in opps[len(opps)//2 + 1:]:
                    render_bullet(item, "#6366f1")

        with tab4:
            col_a_col, col_b_col = st.columns(2)
            with col_a_col:
                st.markdown(f'<div class="section-header">{co_a} Recommendation</div>', unsafe_allow_html=True)
                render_rec_badge(comp.get("recommendation_a", "WATCHLIST"))
            with col_b_col:
                st.markdown(f'<div class="section-header">{co_b} Recommendation</div>', unsafe_allow_html=True)
                render_rec_badge(comp.get("recommendation_b", "WATCHLIST"))
            st.markdown('<div class="section-header" style="margin-top:16px;">🎯 Head-to-Head Verdict</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="info-card">{comp.get("head_to_head_verdict","")}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="info-card"><strong>👥 Investor Preference:</strong> {comp.get("investor_preference","")}</div>', unsafe_allow_html=True)

        with tab5:
            st.markdown('<div class="section-header">📝 Final Analyst View</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="info-card">{comp.get("final_view","")}</div>', unsafe_allow_html=True)

            comp_table = comp.get("comparison_table", [])
            if comp_table:
                st.markdown('<div class="section-header" style="margin-top:16px;">📋 Detailed Comparison Table</div>', unsafe_allow_html=True)
                table_html = f'<table class="comp-table"><thead><tr><th>Metric</th><th>{co_a}</th><th>{co_b}</th></tr></thead><tbody>'
                for row in comp_table:
                    if isinstance(row, dict):
                        table_html += f'<tr><td><strong>{row.get("metric","")}</strong></td><td>{row.get("company_a","")}</td><td>{row.get("company_b","")}</td></tr>'
                table_html += '</tbody></table>'
                st.markdown(table_html, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5: MARKET FORECAST
# ═══════════════════════════════════════════════════════════════════════════════

elif "Market Forecast" in selected_nav:
    st.markdown('<div class="section-header">📅 Predictive Market Forecast Engine</div>', unsafe_allow_html=True)

    col1, col2, col3 = st.columns([2, 1.5, 1])
    with col1:
        forecast_company = st.text_input("🏢 Company for Forecast", placeholder="e.g. Apple, Tesla, Infosys...")
    with col2:
        horizon = st.selectbox("⏳ Forecast Horizon", ["6 months", "12 months", "18 months", "24 months", "36 months"])
    with col3:
        st.markdown("<br>", unsafe_allow_html=True)
        forecast_btn = st.button("🔮 Generate Forecast", use_container_width=True)

    if forecast_btn and forecast_company:
        if not agent.configured:
            st.error("⚠️ Groq API key missing.")
        else:
            with st.spinner(f"🔮 Generating {horizon} forecast for {forecast_company}..."):
                st.session_state.forecast_data = agent.forecast_company(forecast_company, horizon)

    fc = st.session_state.forecast_data
    if fc:
        st.markdown("<br>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            render_metric_card("🎯 Forecast Confidence", f"{fc.get('forecast_confidence', 0)}%", "AI Confidence", _score_color(fc.get("forecast_confidence", 0)))
        with c2:
            render_metric_card("🏢 Company", fc.get("company", ""), "Analyzed", "#6366f1")
        with c3:
            render_metric_card("⏳ Horizon", fc.get("horizon", ""), "Time Period", "#7c3aed")

        tab1, tab2, tab3, tab4, tab5 = st.tabs(["📅 Quarterly", "📊 Annual", "🎭 Scenarios", "⚡ Catalysts", "🌐 Macro"])

        with tab1:
            st.markdown('<div class="section-header">📅 Quarterly Outlook</div>', unsafe_allow_html=True)
            quarterly = fc.get("quarterly_outlook", [])
            if quarterly:
                for q in quarterly:
                    if isinstance(q, dict):
                        conf = q.get("confidence", 0)
                        st.markdown(
                            f'<div class="info-card"><strong style="color:#4338ca;">📅 {q.get("quarter","")}</strong> — Confidence: <span style="color:{_score_color(conf) if isinstance(conf, int) else "#6b7280"};">{conf}</span><br>{q.get("outlook","")}</div>',
                            unsafe_allow_html=True,
                        )

        with tab2:
            st.markdown('<div class="section-header">📊 Annual Projections</div>', unsafe_allow_html=True)
            annual = fc.get("annual_projections", [])
            if annual:
                try:
                    df = pd.DataFrame(annual)
                    if "year" in df.columns and "revenue_growth" in df.columns:
                        fig = px.bar(
                            df, x="year", y="revenue_growth",
                            color_discrete_sequence=["#6366f1"],
                            labels={"year": "Year", "revenue_growth": "Revenue Growth"},
                        )
                        fig.update_layout(
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            font=dict(color="#94a3b8"), height=280,
                            xaxis=dict(gridcolor="rgba(255,255,255,0.06)"),
                            yaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
                        )
                        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
                except Exception:
                    pass
                for a in annual:
                    if isinstance(a, dict):
                        st.markdown(f'<div class="info-card"><strong>📅 {a.get("year","")}</strong> — Growth: {a.get("revenue_growth","")}<br>{a.get("outlook","")}</div>', unsafe_allow_html=True)

        with tab3:
            scenarios = fc.get("scenario_analysis", {})
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown('<div class="swot-s"><div class="swot-title" style="color:#15803d;">🟢 Bull Case</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="swot-item">{scenarios.get("bull_case","")}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
            with c2:
                st.markdown('<div class="swot-o"><div class="swot-title" style="color:#1d4ed8;">🔵 Base Case</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="swot-item">{scenarios.get("base_case","")}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
            with c3:
                st.markdown('<div class="swot-w"><div class="swot-title" style="color:#b91c1c;">🔴 Bear Case</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="swot-item">{scenarios.get("bear_case","")}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
            st.markdown('<div class="section-header" style="margin-top:16px;">📌 Key Assumptions</div>', unsafe_allow_html=True)
            for a in fc.get("key_assumptions", []):
                render_bullet(a)

        with tab4:
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown('<div class="section-header">🚀 Price Catalysts</div>', unsafe_allow_html=True)
                for c in fc.get("price_catalysts", []):
                    render_bullet(c, "#16a34a")
            with col_b:
                st.markdown('<div class="section-header">⚠️ Risk Events</div>', unsafe_allow_html=True)
                for r in fc.get("risk_events", []):
                    render_bullet(r, "#dc2626")

        with tab5:
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown('<div class="section-header">🌐 Macro Factors</div>', unsafe_allow_html=True)
                for m in fc.get("macro_factors", []):
                    render_bullet(m, "#6366f1")
                st.markdown('<div class="section-header" style="font-size:14px;">📈 Technical Outlook</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="info-card">{fc.get("technical_outlook","")}</div>', unsafe_allow_html=True)
            with col_b:
                st.markdown('<div class="section-header">💨 Sector Tailwinds</div>', unsafe_allow_html=True)
                for t in fc.get("sector_tailwinds", []):
                    render_bullet(t, "#7c3aed")
                st.markdown('<div class="section-header" style="font-size:14px;">📊 Fundamental Outlook</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="info-card">{fc.get("fundamental_outlook","")}</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6: PORTFOLIO ANALYZER
# ═══════════════════════════════════════════════════════════════════════════════

elif "Portfolio Analyzer" in selected_nav:
    st.markdown('<div class="section-header">💼 Portfolio Intelligence Analyzer</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([3, 1])
    with col1:
        portfolio_input = st.text_input(
            "🏢 Enter companies (comma-separated)",
            placeholder="e.g. Apple, Tesla, Amazon, Microsoft, Google",
        )
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        port_btn = st.button("💼 Analyze Portfolio", use_container_width=True)

    if port_btn and portfolio_input:
        companies = [c.strip() for c in portfolio_input.split(",") if c.strip()]
        if len(companies) < 2:
            st.warning("⚠️ Please enter at least 2 companies.")
        elif len(companies) > 8:
            st.warning("⚠️ Maximum 8 companies supported.")
        elif not agent.configured:
            st.error("⚠️ Groq API key missing.")
        else:
            with st.spinner("📊 Analyzing portfolio..."):
                st.session_state.portfolio_data = agent.analyze_portfolio(companies)

    port = st.session_state.portfolio_data
    if port:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_metric_card("🔀 Diversification", str(port.get("diversification_score", 0)), "Score", _score_color(port.get("diversification_score", 0)))
        with c2:
            render_metric_card("⚠️ Overall Risk", port.get("overall_risk", ""), "Level", "#dc2626")
        with c3:
            render_metric_card("🏆 Top Pick", port.get("top_pick", ""), "Best Company", "#16a34a")
        with c4:
            render_metric_card("💬 Sentiment", port.get("portfolio_sentiment", ""), "Market View", "#d97706")

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f'<div class="info-card">{port.get("portfolio_summary","")}</div>', unsafe_allow_html=True)

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown('<div class="section-header">📊 Sector Allocation</div>', unsafe_allow_html=True)
            allocation = port.get("sector_allocation", [])
            if allocation:
                try:
                    sectors = [a.get("sector", "") for a in allocation if isinstance(a, dict)]
                    pcts = [float(str(a.get("percentage", 0)).replace("%", "")) for a in allocation if isinstance(a, dict)]
                    if sectors and pcts:
                        fig = px.pie(
                            values=pcts, names=sectors,
                            color_discrete_sequence=px.colors.sequential.Blues_r,
                            hole=0.4,
                        )
                        fig.update_layout(
                            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            font=dict(color="#94a3b8"), height=280, showlegend=True,
                            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#94a3b8")),
                        )
                        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
                except Exception:
                    for a in allocation:
                        if isinstance(a, dict):
                            render_bullet(f"{a.get('sector','')}: {a.get('percentage','')} — {a.get('companies','')}")

        with col_b:
            st.markdown('<div class="section-header">🔄 Rebalancing Suggestions</div>', unsafe_allow_html=True)
            for item in port.get("rebalancing_suggestions", []):
                render_bullet(item, "#d97706")
            st.markdown(f'<div class="info-card"><strong>📈 Return Potential:</strong> {port.get("overall_return_potential","")}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="info-card"><strong>⚠️ Weakest Link:</strong> {port.get("weakest_link","")}</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7: AI CHAT ASSISTANT
# ═══════════════════════════════════════════════════════════════════════════════

elif "AI Chat Assistant" in selected_nav:
    st.markdown('<div class="section-header">👾 AI Market Intelligence Assistant</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="info-card">💬 Ask me anything about companies, markets, investment strategies, competitor analysis, industry trends, or financial forecasting. I will respond as a professional AI market analyst. 🧠</div>',
        unsafe_allow_html=True,
    )

    st.markdown('<div style="font-size:12px;color:#9ca3af;margin:12px 0 6px 0;text-transform:uppercase;letter-spacing:1px;">💡 Suggested Questions</div>', unsafe_allow_html=True)
    sugg_cols = st.columns(3)
    suggestions = [
        "Should I invest in Tesla?",
        "What are the risks in the EV sector?",
        "Compare Tesla vs BYD investment potential",
        "What is the future of AI in Finance?",
        "Analyze healthcare sector opportunities",
        "What are the top investment themes for 2025?",
    ]
    for i, sugg in enumerate(suggestions):
        with sugg_cols[i % 3]:
            if st.button(sugg, key=f"sugg_{i}", use_container_width=True):
                st.session_state.chat_history.append({"role": "user", "content": sugg})
                if agent.configured:
                    with st.spinner("🧠 Analyzing..."):
                        context = st.session_state.company_data or {}
                        response = agent.ask_assistant(sugg, context)
                    st.session_state.chat_history.append({"role": "assistant", "content": response})

    st.markdown("<br>", unsafe_allow_html=True)

    chat_container = st.container()
    with chat_container:
        for msg in st.session_state.chat_history:
            if msg["role"] == "user":
                st.markdown(f'<div class="chat-user">👤 {msg["content"]}</div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="chat-ai">👾 <strong>AI Analyst:</strong><br><br>{msg["content"]}</div>', unsafe_allow_html=True)

    col_input, col_send, col_clear = st.columns([4, 1, 1])
    with col_input:
        user_question = st.text_input("💬 Ask the AI Analyst...", placeholder="e.g. Should I invest in Apple right now?", key="chat_input", label_visibility="collapsed")
    with col_send:
        send_btn = st.button("📨 Send", use_container_width=True)
    with col_clear:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()

    if send_btn and user_question:
        if not agent.configured:
            st.error("⚠️ Groq API key missing.")
        else:
            st.session_state.chat_history.append({"role": "user", "content": user_question})
            with st.spinner("👾 AI Analyst is thinking..."):
                context = st.session_state.company_data or {}
                response = agent.ask_assistant(user_question, context)
            st.session_state.chat_history.append({"role": "assistant", "content": response})
            st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8: MARKET BRIEF
# ═══════════════════════════════════════════════════════════════════════════════

elif "Market Brief" in selected_nav:
    st.markdown('<div class="section-header">📰 AI Market Intelligence Brief Generator</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([3, 1])
    with col1:
        brief_topic = st.text_input("🔍 Topic or Company", placeholder="e.g. AI semiconductor supply chain, EV adoption trends, Infosys Q4 results...")
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        brief_btn = st.button("📰 Generate Brief", use_container_width=True)

    st.markdown('<div style="font-size:12px;color:#9ca3af;margin:8px 0 4px 0;">⚡ Quick Topics:</div>', unsafe_allow_html=True)
    topic_cols = st.columns(4)
    quick_topics = ["AI in Healthcare", "EV Battery Technology", "Fed Interest Rates", "Indian IT Sector", "Semiconductor Shortage", "Fintech Disruption", "Retail E-commerce Wars", "ESG Investing Trends"]
    for i, topic in enumerate(quick_topics):
        with topic_cols[i % 4]:
            if st.button(topic, key=f"topic_{i}", use_container_width=True):
                if agent.configured:
                    with st.spinner(f"📰 Generating brief on {topic}..."):
                        brief = agent.generate_market_brief(topic)
                    st.markdown(f'<div class="info-card" style="margin-top:16px;"><strong>📰 Market Brief: {topic}</strong><br><br>{brief}</div>', unsafe_allow_html=True)

    if brief_btn and brief_topic:
        if not agent.configured:
            st.error("⚠️ Groq API key missing.")
        else:
            with st.spinner(f"📰 Generating market brief on: {brief_topic}..."):
                brief = agent.generate_market_brief(brief_topic)
            st.markdown(f'<div class="info-card" style="margin-top:16px;"><strong>📰 AI Market Intelligence Brief: {brief_topic}</strong><br><br>{brief}</div>', unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 9: REPORT GENERATOR
# ═══════════════════════════════════════════════════════════════════════════════

elif "Report Generator" in selected_nav:
    st.markdown('<div class="section-header">📄 Professional Report Generator</div>', unsafe_allow_html=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<div class="section-header" style="font-size:16px;">📋 Company Intelligence Report</div>', unsafe_allow_html=True)
        if st.session_state.company_data:
            cd = st.session_state.company_data
            st.markdown(
                f'<div class="info-card"><strong>🏢 Last Analyzed:</strong> {cd.get("company","")}<br> </div>',
                unsafe_allow_html=True,
            )
            if st.button("📄 Generate Company PDF", use_container_width=True):
                with st.spinner("📝 Generating comprehensive report..."):
                    pdf_bytes = generate_pdf_report(cd)
                    company_safe = cd.get("company", "company").replace(" ", "_")
                    st.download_button(
                        label=f"⬇️ Download {cd.get('company','')} Report",
                        data=pdf_bytes,
                        file_name=f"{company_safe}_Intelligence_Report.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
        else:
            st.markdown('<div class="info-card" style="color:#9ca3af;">ℹ️ No company analysis found. Please run a Company Analysis first.</div>', unsafe_allow_html=True)

    with col_b:
        st.markdown('<div class="section-header" style="font-size:16px;">⚔️ Competitor Comparison Report</div>', unsafe_allow_html=True)
        if st.session_state.comparison_data:
            comp = st.session_state.comparison_data
            st.markdown(
                f'<div class="info-card"><strong>⚔️ Last Compared:</strong> {comp.get("company_a","")} vs {comp.get("company_b","")}</div>',
                unsafe_allow_html=True,
            )
            if st.button("📄 Generate Comparison PDF", use_container_width=True):
                with st.spinner("📝 Generating comparison report..."):
                    pdf_bytes = generate_comparison_pdf(comp)
                    st.download_button(
                        label=f"⬇️ Download {comp.get('company_a','')} vs {comp.get('company_b','')} Report",
                        data=pdf_bytes,
                        file_name=f"{comp.get('company_a','A')}_vs_{comp.get('company_b','B')}_Report.pdf",
                        mime="application/pdf",
                        use_container_width=True,
                    )
        else:
            st.markdown('<div class="info-card" style="color:#9ca3af;">ℹ️ No comparison data found. Please run a Competitor Comparison first.</div>', unsafe_allow_html=True)

    st.divider()
    st.markdown('<div class="section-header">✨ Report Features</div>', unsafe_allow_html=True)
    feat_cols = st.columns(3)
    features = [
        ("📊", "Executive Summary", "AI-generated boardroom-ready summary with key insights"),
        ("🎯", "Investment Recommendation", "Clear INVEST/WATCHLIST/AVOID with rationale"),
        ("📈", "Score Dashboard", "Visual score bars for trend, risk, growth, safety"),
        ("📋", "Full SWOT Analysis", "4-quadrant SWOT with color-coded sections"),
        ("👾", "Explainable AI Section", "Transparent AI decision factors and reasoning"),
        ("💰", "Financial Outlook", "AI-synthesized financial assessment and catalysts"),
    ]
    for i, (icon, title, desc) in enumerate(features):
        with feat_cols[i % 3]:
            st.markdown(f'<div class="info-card"><strong>{icon} {title}</strong><br><span style="font-size:12px;color:#9ca3af;">{desc}</span></div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="info-card" style="text-align:center;color:#9ca3af;font-size:12px;margin-top:16px;">⚠️ All reports are AI-generated for educational and demonstration purposes only. Not financial advice.</div>',
        unsafe_allow_html=True,
    )
