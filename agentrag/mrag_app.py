from __future__ import annotations

import html
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from aquabio.config import load_env
from aquabio_web.presentation import (
    TOOL_LABELS,
    evidence_source_counts,
    mcp_activity,
    selected_tools,
    trace_phase_summary,
)
from aquabio_detection import get_detector
from aquabio_detection.enhancer import get_enhancer


load_env(ROOT / ".env")
API_URL = os.getenv(
    "AQUABIO_API_URL", "http://127.0.0.1:8000"
).strip().rstrip("/")

st.set_page_config(
    page_title="AquaBio AgentRAG",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    :root {
        --aqua-navy: #123047;
        --aqua-blue: #167d9a;
        --aqua-cyan: #38b6c7;
        --aqua-mist: #eef8fa;
        --aqua-line: rgba(18, 48, 71, 0.12);
    }
    .stApp {
        background:
            radial-gradient(circle at 75% 0%, rgba(56,182,199,.12), transparent 30%),
            linear-gradient(180deg, #f8fcfd 0%, #ffffff 45%);
    }
    [data-testid="stHeader"] {
        background: transparent;
    }
    [data-testid="stSidebar"] {
        min-width: 330px;
        max-width: 330px;
        background: linear-gradient(180deg, #123047 0%, #17445b 100%);
        color: white;
        border-right: 0;
    }
    [data-testid="stSidebar"] * {
        color: rgba(255,255,255,.94);
    }
    [data-testid="stSidebar"] input {
        color: #123047 !important;
        background: white !important;
    }
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stTextInput label,
    [data-testid="stSidebar"] .stTextArea label {
        color: rgba(255,255,255,.94) !important;
    }
    [data-testid="stSidebar"] div[data-baseweb="select"] {
        background: white;
        border-radius: 8px;
    }
    [data-testid="stSidebar"] div[data-baseweb="select"] * {
        color: #123047 !important;
    }
    [data-testid="stSidebar"] div[data-baseweb="popover"] * {
        color: #123047 !important;
    }
    [data-testid="stSidebar"] ul[role="listbox"] li {
        color: #123047 !important;
    }
    [data-testid="stSidebar"] .stButton > button {
        text-align: left;
        border: 1px solid rgba(255,255,255,.30);
        border-radius: 12px;
        min-height: 48px;
        white-space: pre-line;
        background: rgba(255,255,255,.14);
        color: #ffffff !important;
        font-weight: 500;
    }
    [data-testid="stSidebar"] .stButton > button:hover {
        border-color: rgba(255,255,255,.55);
        background: rgba(255,255,255,.22);
    }
    [data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] {
        border: 1px solid rgba(255,255,255,.14);
        border-radius: 12px;
        background: rgba(255,255,255,.05);
    }
    [data-testid="stSidebar"] .stCaption {
        color: rgba(255,255,255,.78) !important;
    }
    [data-testid="stSidebar"] .stMarkdown {
        color: rgba(255,255,255,.94) !important;
    }
    [data-testid="stSidebar"] details summary {
        color: rgba(255,255,255,.90) !important;
    }
    [data-testid="stSidebar"] .stExpander details {
        color: rgba(255,255,255,.85) !important;
    }
    [data-testid="stSidebar"] .stExpander .stTextInput label {
        color: rgba(255,255,255,.85) !important;
    }
    /* Fix: expander buttons - match link_button style: cyan bg + white text */
    [data-testid="stSidebar"] .stExpander .stButton > button,
    [data-testid="stSidebar"] .stExpander button[kind="secondary"],
    [data-testid="stSidebar"] .stExpander button[kind="primary"] {
        color: #ffffff !important;
        background: rgba(56,182,199,.25) !important;
        border: 1px solid rgba(56,182,199,.45) !important;
        font-weight: 600;
    }
    [data-testid="stSidebar"] .stExpander .stButton > button:hover,
    [data-testid="stSidebar"] .stExpander button[kind="secondary"]:hover,
    [data-testid="stSidebar"] .stExpander button[kind="primary"]:hover {
        background: rgba(56,182,199,.40) !important;
        border-color: rgba(56,182,199,.65) !important;
    }
    /* Fix: link_button (export JSON) - visible on dark sidebar */
    [data-testid="stSidebar"] .stLinkButton > a,
    [data-testid="stSidebar"] a.stLinkButton,
    [data-testid="stSidebar"] [data-testid="stLinkButton"] > a {
        color: #ffffff !important;
        background: rgba(56,182,199,.25) !important;
        border: 1px solid rgba(56,182,199,.45) !important;
        border-radius: 12px;
        min-height: 48px;
        display: flex;
        align-items: center;
        justify-content: center;
        text-decoration: none !important;
        font-weight: 600;
        padding: 0 1rem;
        width: 100%;
        box-sizing: border-box;
        font-size: 0.95rem;
    }
    [data-testid="stSidebar"] .stLinkButton > a:hover,
    [data-testid="stSidebar"] a.stLinkButton:hover,
    [data-testid="stSidebar"] [data-testid="stLinkButton"] > a:hover {
        background: rgba(56,182,199,.40) !important;
        border-color: rgba(56,182,199,.65) !important;
        color: #ffffff !important;
        text-decoration: none !important;
    }
    [data-testid="stSidebar"] .stPopover {
        color: #123047 !important;
    }
    [data-testid="stSidebar"] .stPopover * {
        color: #123047 !important;
    }
    [data-testid="stSidebar"] .stPopover input {
        color: #123047 !important;
        background: white !important;
    }
    [data-testid="stSidebar"] .stPopover .stButton > button {
        color: #123047 !important;
        background: rgba(18,48,71,.08) !important;
        border: 1px solid rgba(18,48,71,.16) !important;
    }
    /* Ensure sidebar selectbox displays text */
    [data-testid="stSidebar"] [data-testid="stSelectbox"] div[aria-selected="true"] {
        color: #123047 !important;
    }
    [data-testid="stSidebar"] span[data-baseweb="tag"] {
        color: #123047 !important;
    }
    [data-testid="stChatMessage"] {
        border: 1px solid var(--aqua-line);
        border-radius: 16px;
        padding: 0.6rem 0.85rem;
        background: rgba(255,255,255,.86);
        box-shadow: 0 8px 24px rgba(18,48,71,.045);
    }
    [data-testid="stFileUploader"] {
        border-radius: 14px;
    }
    div[data-testid="stMetric"] {
        border: 1px solid var(--aqua-line);
        border-radius: 14px;
        padding: .75rem 1rem;
        background: rgba(255,255,255,.82);
    }
    .aquabio-hero {
        border: 1px solid var(--aqua-line);
        border-radius: 22px;
        padding: 1.25rem 1.45rem;
        margin: .25rem 0 1rem 0;
        color: white;
        background:
            linear-gradient(115deg, rgba(18,48,71,.98), rgba(22,125,154,.92)),
            radial-gradient(circle at right top, #38b6c7, transparent 45%);
        box-shadow: 0 18px 45px rgba(18,48,71,.14);
    }
    .aquabio-hero h1 {
        margin: 0;
        color: white;
        font-size: 2rem;
    }
    .aquabio-hero p {
        margin: .45rem 0 0;
        color: rgba(255,255,255,.82);
    }
    .flow-card {
        border: 1px solid var(--aqua-line);
        border-radius: 14px;
        padding: .75rem;
        min-height: 112px;
        background: white;
    }
    .flow-card.complete {
        border-top: 4px solid var(--aqua-cyan);
    }
    .flow-title {
        color: var(--aqua-navy);
        font-weight: 700;
        font-size: .92rem;
    }
    .flow-label {
        color: #607786;
        font-size: .78rem;
        margin-top: .25rem;
    }
    .tool-chip {
        display: inline-block;
        border: 1px solid rgba(22,125,154,.22);
        background: var(--aqua-mist);
        color: var(--aqua-blue);
        border-radius: 999px;
        padding: .25rem .55rem;
        margin: .18rem .14rem .18rem 0;
        font-size: .76rem;
        font-weight: 600;
    }
    .status-dot {
        display: inline-block;
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #35c58b;
        margin-right: 6px;
    }
    .architecture-layer {
        border-left: 3px solid var(--aqua-cyan);
        border-radius: 0 10px 10px 0;
        padding: .48rem .65rem;
        margin: .4rem 0;
        background: rgba(232,247,249,.72);
        color: var(--aqua-navy);
        line-height: 1.25;
    }
    .architecture-layer div {
        color: var(--aqua-blue);
        font-size: .8rem;
        margin-top: .12rem;
    }
    .architecture-layer small {
        color: #607786;
        font-size: .72rem;
    }
    /* Detection TAB styles */
    .det-card {
        border: 1px solid var(--aqua-line);
        border-radius: 14px;
        padding: .65rem .85rem;
        background: white;
        margin: .3rem 0;
        box-shadow: 0 4px 12px rgba(18,48,71,.03);
    }
    .det-class {
        color: var(--aqua-navy);
        font-weight: 700;
        font-size: .95rem;
    }
    .det-conf {
        color: var(--aqua-cyan);
        font-weight: 600;
        font-size: .82rem;
    }
    .stat-box {
        border: 2px solid var(--aqua-cyan);
        border-radius: 14px;
        padding: .6rem .9rem;
        text-align: center;
        background: var(--aqua-mist);
    }
    .stat-num { font-size: 2rem; font-weight: 800; color: var(--aqua-navy); }
    .stat-label { font-size: .78rem; color: #607786; }
    .react-step {
        border-left: 3px solid var(--aqua-cyan);
        padding: .5rem .8rem;
        margin: .3rem 0;
        background: rgba(232,247,249,.5);
        border-radius: 0 10px 10px 0;
        transition: all .3s ease;
    }
    .react-step:hover {
        background: rgba(56,182,199,.12);
        transform: translateX(4px);
    }
    .react-thought {
        color: var(--aqua-navy);
        font-weight: 600;
        font-size: .88rem;
    }
    .react-action {
        color: var(--aqua-blue);
        font-size: .82rem;
        font-family: 'Courier New', monospace;
    }
    .react-observation {
        color: #607786;
        font-size: .82rem;
        margin-top: .15rem;
    }
    .react-badge {
        display: inline-block;
        padding: .15rem .5rem;
        border-radius: 6px;
        font-size: .72rem;
        font-weight: 700;
        margin-right: .3rem;
    }
    .react-badge-thought { background: #e3f2fd; color: #1565c0; }
    .react-badge-action { background: #e8f5e9; color: #2e7d32; }
    .react-badge-observation { background: #fff3e0; color: #e65100; }
    .react-pipeline {
        display: flex;
        gap: 4px;
        margin: .5rem 0;
        flex-wrap: wrap;
    }
    .react-pipeline-step {
        flex: 1;
        min-width: 80px;
        text-align: center;
        padding: .4rem .2rem;
        border-radius: 8px;
        font-size: .72rem;
        font-weight: 600;
        border: 1px solid var(--aqua-line);
        background: white;
        color: var(--aqua-navy);
        position: relative;
    }
    .react-pipeline-step.active {
        background: var(--aqua-cyan);
        color: white;
        border-color: var(--aqua-cyan);
        box-shadow: 0 4px 12px rgba(56,182,199,.3);
    }
    .react-pipeline-step.done {
        background: rgba(53,197,139,.15);
        color: #2e7d32;
        border-color: rgba(53,197,139,.3);
    }
    .react-pipeline-step::after {
        content: '→';
        position: absolute;
        right: -8px;
        top: 50%;
        transform: translateY(-50%);
        color: var(--aqua-line);
        font-weight: 400;
    }
    .react-pipeline-step:last-child::after { display: none; }
    .react-metric-card {
        border: 1px solid var(--aqua-line);
        border-radius: 12px;
        padding: .6rem .8rem;
        background: white;
        text-align: center;
        box-shadow: 0 2px 8px rgba(18,48,71,.04);
    }
    .react-metric-value {
        font-size: 1.6rem;
        font-weight: 800;
        color: var(--aqua-navy);
    }
    .react-metric-label {
        font-size: .72rem;
        color: #607786;
        margin-top: .1rem;
    }
    .cross-check-ok {
        background: rgba(53,197,139,.12);
        border: 1px solid rgba(53,197,139,.3);
        border-radius: 10px;
        padding: .5rem .8rem;
        color: #2e7d32;
        font-weight: 600;
    }
    .cross-check-warn {
        background: rgba(245,127,23,.12);
        border: 1px solid rgba(245,127,23,.3);
        border-radius: 10px;
        padding: .5rem .8rem;
        color: #e65100;
        font-weight: 600;
    }
    .react-upload-zone {
        border: 2px dashed var(--aqua-cyan);
        border-radius: 16px;
        padding: 1rem;
        background: rgba(232,247,249,.3);
    }
    /* ===== Agent 问答聊天区高端样式 ===== */
    .chat-assistant-bubble {
        background: linear-gradient(135deg, rgba(238,248,250,.95), rgba(255,255,255,.95));
        border-left: 3px solid var(--aqua-cyan);
        border-radius: 0 14px 14px 14px;
        padding: .8rem 1rem;
        margin: .3rem 0;
        font-size: .9rem;
        line-height: 1.6;
        box-shadow: 0 4px 16px rgba(18,48,71,.05);
        animation: slideIn .4s ease;
    }
    @keyframes slideIn {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }
    [data-testid="stChatMessage"] {
        border: 1px solid var(--aqua-line);
        border-radius: 16px;
        padding: 0.7rem 1rem;
        background: rgba(255,255,255,.9);
        box-shadow: 0 8px 28px rgba(18,48,71,.06);
        backdrop-filter: blur(4px);
        transition: box-shadow .3s ease;
    }
    [data-testid="stChatMessage"]:hover {
        box-shadow: 0 12px 36px rgba(18,48,71,.10);
    }
    [data-testid="stChatMessageAvatarUser"] {
        background: linear-gradient(135deg, #38b6c7, #167d9a) !important;
    }
    [data-testid="stChatInput"] {
        border-radius: 16px;
        box-shadow: 0 4px 20px rgba(18,48,71,.08);
    }
    [data-testid="stChatInput"] textarea {
        border-radius: 12px;
        border: 1px solid var(--aqua-line);
    }
    .quick-task-btn {
        background: rgba(56,182,199,.08);
        border: 1px solid rgba(56,182,199,.25);
        border-radius: 10px;
        padding: .5rem .6rem;
        font-size: .78rem;
        color: var(--aqua-navy);
        cursor: pointer;
        transition: all .2s ease;
        text-align: left;
        width: 100%;
    }
    .quick-task-btn:hover {
        background: rgba(56,182,199,.18);
        border-color: rgba(56,182,199,.45);
        transform: translateY(-1px);
    }
    .species-grid {
        display: grid;
        grid-template-columns: repeat(2, 1fr);
        gap: .3rem;
    }
    .species-card {
        background: rgba(238,248,250,.6);
        border: 1px solid var(--aqua-line);
        border-radius: 8px;
        padding: .35rem .5rem;
        font-size: .8rem;
        transition: all .2s ease;
    }
    .species-card:hover {
        background: rgba(56,182,199,.12);
        border-color: rgba(56,182,199,.3);
    }
    .attachment-preview {
        border: 2px solid rgba(56,182,199,.2);
        border-radius: 10px;
        padding: .3rem;
        background: rgba(238,248,250,.4);
    }
    .agent-status-bar {
        display: flex;
        align-items: center;
        gap: .5rem;
        padding: .4rem .6rem;
        background: rgba(53,197,139,.08);
        border: 1px solid rgba(53,197,139,.2);
        border-radius: 8px;
        font-size: .8rem;
        color: #2e7d32;
        margin-bottom: .5rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

MODE_PRESETS = {
    "标准 Agent": {
        "memory_enabled": True,
        "rag_enabled": True,
        "vision_enabled": True,
        "pdf_enabled": True,
        "image_search_enabled": True,
        "mcp_enabled": True,
        "mcp_retrieval_enabled": False,
        "citation_enabled": True,
        "log_enabled": True,
    },
    "全 MCP 模式": {
        "memory_enabled": True,
        "rag_enabled": True,
        "vision_enabled": True,
        "pdf_enabled": True,
        "image_search_enabled": True,
        "mcp_enabled": True,
        "mcp_retrieval_enabled": True,
        "citation_enabled": True,
        "log_enabled": True,
    },
    "快速文本 RAG": {
        "memory_enabled": True,
        "rag_enabled": True,
        "vision_enabled": False,
        "pdf_enabled": False,
        "image_search_enabled": False,
        "mcp_enabled": False,
        "mcp_retrieval_enabled": False,
        "citation_enabled": True,
        "log_enabled": True,
    },
    "图谱研究": {
        "memory_enabled": True,
        "rag_enabled": True,
        "vision_enabled": False,
        "pdf_enabled": True,
        "image_search_enabled": True,
        "mcp_enabled": True,
        "mcp_retrieval_enabled": False,
        "citation_enabled": True,
        "log_enabled": True,
    },
    "图像识别": {
        "memory_enabled": True,
        "rag_enabled": True,
        "vision_enabled": True,
        "pdf_enabled": True,
        "image_search_enabled": True,
        "mcp_enabled": True,
        "mcp_retrieval_enabled": False,
        "citation_enabled": True,
        "log_enabled": True,
    },
}


def api(
    method: str,
    path: str,
    *,
    timeout: int = 300,
    **kwargs: Any,
) -> Any:
    response = requests.request(
        method, f"{API_URL}{path}", timeout=timeout, **kwargs
    )
    if not response.ok:
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"{response.status_code}: {detail}")
    content_type = response.headers.get("content-type", "")
    return response.json() if "json" in content_type else response.content


def create_session(title: str = "新会话") -> dict[str, Any]:
    return api("POST", "/api/sessions", json={"title": title})


def ensure_state() -> None:
    st.session_state.setdefault("session_id", "")
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("attachments", [])
    st.session_state.setdefault("last_result", {})
    st.session_state.setdefault("upload_nonce", 0)
    st.session_state.setdefault("agent_mode", "标准 Agent")
    st.session_state.setdefault("last_agent_mode", "")
    st.session_state.setdefault("feedback_sent", {})
    st.session_state.setdefault("main_tab", "💬 Agent 智能问答")
    st.session_state.setdefault("conf_threshold", 0.25)
    if not st.session_state.session_id:
        sessions = api("GET", "/api/sessions")
        previous = next(
            (
                item
                for item in sessions
                if int(item.get("message_count", 0)) > 0
            ),
            None,
        )
        if previous:
            load_session(previous["session_id"])
        else:
            session = create_session()
            st.session_state.session_id = session["session_id"]


def load_session(session_id: str) -> None:
    session = api("GET", f"/api/sessions/{session_id}")
    st.session_state.session_id = session_id
    st.session_state.messages = [
        {
            "role": item["role"],
            "content": item["content"],
            "attachments": item.get("attachments", []),
        }
        for item in session.get("messages", [])
    ]
    st.session_state.attachments = []
    st.session_state.last_result = {}


def upload_file(uploaded: Any, file_type: str) -> dict[str, Any]:
    return api(
        "POST",
        f"/api/uploads/{file_type}",
        data={"session_id": st.session_state.session_id},
        files={
            "file": (
                uploaded.name,
                uploaded.getvalue(),
                uploaded.type,
            )
        },
    )


def stage_selected_files(
    uploaded_images: list[Any] | None,
    uploaded_pdfs: list[Any] | None,
) -> list[dict[str, Any]]:
    staged = list(st.session_state.attachments)
    existing = {
        (
            item.get("file_type", ""),
            item.get("file_name", ""),
            int(item.get("size_bytes", 0)),
        )
        for item in staged
    }
    for file_type, uploads in (
        ("image", uploaded_images or []),
        ("pdf", uploaded_pdfs or []),
    ):
        for uploaded in uploads:
            signature = (
                file_type,
                uploaded.name,
                len(uploaded.getvalue()),
            )
            if signature in existing:
                continue
            item = upload_file(uploaded, file_type)
            staged.append(item)
            existing.add(signature)
    st.session_state.attachments = staged
    return staged


def absolute_url(path: str) -> str:
    if not path:
        return ""
    return path if path.startswith("http") else f"{API_URL}{path}"


def render_attachment(item: dict[str, Any]) -> None:
    if item.get("file_type") == "image" or item.get("type") == "image":
        url = item.get("url") or f"/files/{item.get('file_path', '')}"
        role_labels = {
            "distribution_map": "分布图",
            "specimen_overview": "生物实例图",
            "specimen_detail": "生物细节图",
            "specimen": "生物实例图",
        }
        label = role_labels.get(
            item.get("image_role", ""), item.get("file_name", "")
        )
        name = (
            item.get("scientific_name")
            or item.get("common_name")
            or ""
        )
        caption = " · ".join(value for value in (label, name) if value)
        st.image(
            absolute_url(url),
            width=240,
            caption=caption or None,
        )
    else:
        st.caption(f"PDF：{item.get('file_name', item.get('file_id', ''))}")


def render_chat() -> None:
    """渲染聊天消息历史，带有高端气泡样式"""
    for message in st.session_state.messages:
        role = "assistant" if message["role"] == "assistant" else "user"
        with st.chat_message(role):
            for attachment in message.get("attachments", []):
                render_attachment(attachment)
            content = message["content"]
            # 为 assistant 消息添加来源标记
            if role == "assistant" and len(content) > 50:
                st.markdown(
                    f'<div class="chat-assistant-bubble">{content}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(content)


def render_react_flow(result: dict[str, Any]) -> None:
    phases = trace_phase_summary(result.get("trace", []))
    columns = st.columns(4, gap="small")
    for column, phase in zip(columns, phases):
        with column:
            details = "<br>".join(
                html.escape(item[:72]) for item in phase["details"][-2:]
            )
            st.markdown(
                (
                    f'<div class="flow-card {phase["status"]}">'
                    f'<div class="flow-title">{phase["phase"]}</div>'
                    f'<div class="flow-label">{phase["label"]}</div>'
                    f'<div class="flow-label">'
                    f'{phase["event_count"]} 个执行事件</div>'
                    f'<div class="flow-label">{details}</div>'
                    "</div>"
                ),
                unsafe_allow_html=True,
            )
    tools = selected_tools(result.get("trace", []))
    if tools:
        st.markdown(
            "".join(
                f'<span class="tool-chip">{html.escape(TOOL_LABELS[tool])}</span>'
                for tool in tools
            ),
            unsafe_allow_html=True,
        )


def render_feedback(result: dict[str, Any]) -> None:
    turn_id = result.get("turn_id", "")
    if not turn_id:
        return
    sent = st.session_state.feedback_sent.get(turn_id)
    if sent:
        st.caption("本轮反馈已记录，感谢你的评价。")
        return
    st.caption("这个回答是否解决了问题？")
    good, neutral, bad = st.columns(3)
    choices = (
        (good, "有帮助", 1),
        (neutral, "一般", 0),
        (bad, "需改进", -1),
    )
    for column, label, rating in choices:
        if column.button(
            label,
            key=f"feedback_{turn_id}_{rating}",
            use_container_width=True,
        ):
            api(
                "POST",
                "/api/feedback",
                json={
                    "session_id": result["session_id"],
                    "turn_id": turn_id,
                    "rating": rating,
                    "comment": "",
                },
            )
            st.session_state.feedback_sent[turn_id] = rating
            st.rerun()


try:
    health = api("GET", "/api/health", timeout=5)
    backend_online = health.get("status") == "ok"
except Exception:
    backend_online = False

if not backend_online:
    st.error(
        "FastAPI 后端未运行。请先执行：\n\n"
        "`python -m uvicorn api_app:app --host 127.0.0.1 --port 8000`"
    )
    st.stop()

ensure_state()

with st.sidebar:
    st.title("AquaBio")
    st.caption("Marine Intelligence Workspace")
    agent_mode = st.selectbox(
        "运行模式",
        list(MODE_PRESETS),
        key="agent_mode",
        help="为不同任务预设检索器、视觉模型和 MCP 工具。",
    )
    if st.session_state.last_agent_mode != agent_mode:
        for option_name, value in MODE_PRESETS[agent_mode].items():
            st.session_state[f"option_{option_name}"] = value
        st.session_state.last_agent_mode = agent_mode
    if st.button("＋ 新建会话", use_container_width=True):
        session = create_session()
        st.session_state.session_id = session["session_id"]
        st.session_state.messages = []
        st.session_state.attachments = []
        st.session_state.last_result = {}
        st.rerun()

    search = st.text_input("搜索会话", placeholder="标题或会话 ID")
    all_sessions = api(
        "GET", "/api/sessions", params={"search": search}
    )
    sessions = [
        item
        for item in all_sessions
        if int(item.get("turn_count", 0)) > 0
        or item["session_id"] == st.session_state.session_id
    ]
    st.caption(f"会话记录 · {len(sessions)}")
    with st.container(height=430, border=True):
        for session in sessions:
            label = session["title"]
            if session.get("is_favorite"):
                label = f"★ {label}"
            session_col, menu_col = st.columns([0.82, 0.18], gap="small")
            with session_col:
                if st.button(
                    f"{label}\n{session.get('turn_count', 0)} 轮对话",
                    key=f"session_{session['session_id']}",
                    use_container_width=True,
                ):
                    load_session(session["session_id"])
                    st.rerun()
            with menu_col:
                with st.popover("⋯", use_container_width=True):
                    renamed = st.text_input(
                        "重命名",
                        value=session["title"],
                        key=f"rename_{session['session_id']}",
                    )
                    if st.button(
                        "保存",
                        key=f"save_rename_{session['session_id']}",
                        use_container_width=True,
                    ):
                        api(
                            "PATCH",
                            f"/api/sessions/{session['session_id']}",
                            json={"title": renamed},
                        )
                        st.rerun()
                    favorite_text = (
                        "取消收藏"
                        if session.get("is_favorite")
                        else "收藏"
                    )
                    if st.button(
                        favorite_text,
                        key=f"favorite_{session['session_id']}",
                        use_container_width=True,
                    ):
                        api(
                            "PATCH",
                            f"/api/sessions/{session['session_id']}",
                            json={
                                "is_favorite": not session.get(
                                    "is_favorite", False
                                )
                            },
                        )
                        st.rerun()

    st.divider()
    current = next(
        (
            item
            for item in sessions
            if item["session_id"] == st.session_state.session_id
        ),
        None,
    )
    if current:
        with st.expander("当前会话管理"):
            title = st.text_input("会话标题", value=current["title"])
            col_a, col_b = st.columns(2)
            if col_a.button("保存标题", use_container_width=True):
                api(
                    "PATCH",
                    f"/api/sessions/{st.session_state.session_id}",
                    json={"title": title},
                )
                st.rerun()
            favorite_label = (
                "取消收藏" if current["is_favorite"] else "收藏"
            )
            if col_b.button(favorite_label, use_container_width=True):
                api(
                    "PATCH",
                    f"/api/sessions/{st.session_state.session_id}",
                    json={"is_favorite": not current["is_favorite"]},
                )
                st.rerun()
            st.link_button(
                "导出会话 JSON",
                f"{API_URL}/api/sessions/"
                f"{st.session_state.session_id}/export",
                use_container_width=True,
            )
            if st.button(
                "删除会话",
                type="secondary",
                use_container_width=True,
            ):
                api(
                    "DELETE",
                    f"/api/sessions/{st.session_state.session_id}",
                )
                session = create_session()
                st.session_state.session_id = session["session_id"]
                st.session_state.messages = []
                st.rerun()

status = api("GET", "/api/system/status", timeout=30)
graph_status = status.get("graph", {})
model_status = status.get("model", {})
retrieval_policy = status.get("retrieval_policy", {})
st.markdown(
    """
    <div class="aquabio-hero">
      <h1>AquaBio AgentRAG</h1>
      <p>面向水下生物识别、PDF 知识图谱与多模态研究的本地 Agent 工作台</p>
    </div>
    """,
    unsafe_allow_html=True,
)
metric_a, metric_b, metric_c, metric_d = st.columns(4)
metric_a.metric("运行状态", "Ready")
metric_b.metric(
    "图谱规模",
    f"{graph_status.get('entities', 0)} / {graph_status.get('relations', 0)}",
    help="实体数 / 关系数",
)
metric_c.metric("模型", model_status.get("name", "qwen3.7-plus"))
metric_d.metric("当前模式", agent_mode)

# ===== 主 TAB 切换 =====
tab_agent, tab_react, tab_detection, tab_enhance = st.tabs([
    "💬 Agent 智能问答",
    "🤖 ReAct 检测编排",
    "🔍 水下目标检测",
    "🌊 水下图像增强",
])

with tab_agent:
    chat_column, panel_column = st.columns([2.2, 1], gap="large")

    with panel_column:
        st.subheader("Agent 驾驶舱")
        st.caption(
            "PDF 图片检索："
            + (
                "本地实体索引优先"
                if retrieval_policy.get("pdf_images") == "local_pdf_registry_first"
                else "状态未知"
            )
        )
        st.markdown(
            f'<span class="status-dot"></span>'
            f'{html.escape(model_status.get("provider", "qwen"))} / '
            f'{html.escape(model_status.get("name", ""))}',
            unsafe_allow_html=True,
        )
        with st.expander("能力开关", expanded=False):
            memory_enabled = st.toggle(
                "多轮记忆", key="option_memory_enabled"
            )
            rag_enabled = st.toggle("RAG 检索", key="option_rag_enabled")
            vision_enabled = st.toggle(
                "图像理解", key="option_vision_enabled"
            )
            pdf_enabled = st.toggle(
                "PDF 解析与检索", key="option_pdf_enabled"
            )
            image_search_enabled = st.toggle(
                "实体样例图片", key="option_image_search_enabled"
            )
            mcp_enabled = st.toggle(
                "MCP 工具调用", key="option_mcp_enabled"
            )
            mcp_retrieval_enabled = st.toggle(
                "MCP 检索（Chrom+RAG-Anything）",
                key="option_mcp_retrieval_enabled",
                help=(
                    "启用后，文本/图片/PDF 检索全部通过 MCP 协议调用工具，"
                    "可展示完整的 LangGraph Node → MCP Tool 调用链路。"
                ),
            )
            citation_enabled = st.toggle(
                "证据引用", key="option_citation_enabled"
            )
            log_enabled = st.toggle(
                "保存消息与证据", key="option_log_enabled"
            )

        with st.expander("系统架构与真实组件", expanded=False):
            architecture = api(
                "GET", "/api/system/architecture", timeout=30
            )
            for layer in architecture.get("layers", []):
                st.markdown(
                    f"""
                    <div class="architecture-layer">
                      <strong>{html.escape(str(layer.get("layer", "")))}</strong>
                      <div>{html.escape(str(layer.get("component", "")))}</div>
                      <small>{html.escape(str(layer.get("detail", "")))}</small>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            workflow = architecture.get("workflow", {})
            st.caption(
                f"工作流：{workflow.get('type', 'unknown')} · "
                f"{workflow.get('pattern', 'ReAct')}"
            )

        result = st.session_state.last_result
        if result:
            st.divider()
            tab_flow, tab_evidence, tab_mcp, tab_memory = st.tabs(
                ["ReAct 流程", "证据", "MCP", "记忆"]
            )
            with tab_flow:
                render_react_flow(result)
                route = result.get("route", {})
                st.caption(
                    "路由任务："
                    + route.get("task_type", "unknown")
                    + " · 轨迹为可审计执行事件，不是模型私有思维链。"
                )
                with st.expander("完整 LangGraph 事件"):
                    for item in result.get("trace", []):
                        st.markdown(
                            f"**{item['step']}. {item['node']}**  \n"
                            f"{item['event']} · `{item['detail']}`"
                        )
            with tab_evidence:
                source_rows = evidence_source_counts(
                    result.get("evidence", [])
                )
                if source_rows:
                    st.bar_chart(
                        {row["source"]: row["count"] for row in source_rows}
                    )
                for item in result.get("evidence", [])[:16]:
                    title = (
                        f"{item['evidence_id']} · {item['title']}"
                        f" · {item.get('score', 0):.3f}"
                    )
                    with st.expander(title):
                        if item.get("image_url"):
                            st.image(absolute_url(item["image_url"]))
                        if item.get("page") is not None:
                            st.caption(f"PDF page {item['page']}")
                        st.write(item["content"])
                        relation = item.get("metadata", {}).get(
                            "relation_path"
                        )
                        if relation:
                            st.code(str(relation))
            with tab_mcp:
                activity = mcp_activity(
                    result.get("trace", []),
                    result.get("evidence", []),
                )
                mcp_a, mcp_b = st.columns(2)
                mcp_a.metric("PDF 图片命中", activity["pdf_images"])
                mcp_b.metric(
                    "图谱检索",
                    "已参与" if activity["graph_retrieval"] else "未使用",
                )
                if st.button("刷新 MCP 工具", use_container_width=True):
                    st.session_state.mcp_tools = api(
                        "GET", "/api/mcp/tools", timeout=300
                    )
                if st.session_state.get("mcp_tools"):
                    st.json(st.session_state.mcp_tools)
                else:
                    st.info("点击按钮读取两个 MCP Server 的真实工具列表。")
            with tab_memory:
                st.json(result.get("memory", {}))
                st.caption(
                    "会话消息、证据与轨迹：web_app.sqlite；会话长期记忆："
                    "data/mrag/sessions/{session_id}.json；LangGraph checkpoint："
                    "data/mrag/sessions/langgraph.sqlite。"
                )
            st.divider()
            render_feedback(result)
        else:
            st.info(
                "提交问题后，这里会显示真实的 ReAct 阶段、LangGraph 节点、"
                "MCP 工具和证据来源。"
            )

    with chat_column:
        render_chat()

        if not st.session_state.messages:
            st.markdown(
                """
                <div class="agent-status-bar">
                    <span>✅</span>
                    <span>系统就绪，可直接提问，也可上传图片识别生物、上传 PDF 临时问答</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.expander("📋 Agent 支持问答的物种列表（共 20 种）", expanded=False):
            agent_species = [
                ("海星", "starfish", "Asteroidea"),
                ("海胆", "sea_urchin", "Echinoidea"),
                ("海参", "sea_cucumber", "Holothuroidea"),
                ("扇贝", "scallop", "Pectinidae"),
                ("水母", "jellyfish", "Scyphozoa"),
                ("章鱼", "octopus", "Octopoda"),
                ("鱿鱼", "squid", "Decapodiformes"),
                ("虾", "shrimp", "Caridea"),
                ("螃蟹", "crab", "Brachyura"),
                ("龙虾", "lobster", "Nephropidae"),
                ("小丑鱼", "clownfish", "Amphiprioninae"),
                ("海马", "seahorse", "Hippocampus"),
                ("魟鱼", "stingray", "Myliobatiformes"),
                ("鲨鱼", "shark", "Selachimorpha"),
                ("海龟", "sea_turtle", "Chelonioidea"),
                ("珊瑚", "coral", "Anthozoa"),
                ("海葵", "sea_anemone", "Actiniaria"),
                ("蝠鲼", "manta_ray", "Mobula"),
                ("鳗鱼", "eel", "Anguilliformes"),
                ("海豚", "dolphin", "Delphinidae"),
            ]
            species_html = '<div class="species-grid">'
            for cn, en, sci in agent_species:
                species_html += (
                    f'<div class="species-card">'
                    f'<strong>{cn}</strong> '
                    f'<span style="color:#167d9a;">{en}</span><br>'
                    f'<span style="color:#aaa;font-size:.72rem;">{sci}</span>'
                    f'</div>'
                )
            species_html += '</div>'
            st.markdown(species_html, unsafe_allow_html=True)

        st.markdown("##### ⚡ 快捷任务")
        quick_prompt = ""
        quick_columns = st.columns(2, gap="small")
        quick_tasks = (
            ("🔍", "识别上传图片中的生物，并说明判断依据"),
            ("🌿", "说明这个生物的栖息地、分布和生活习性"),
            ("📄", "从 PDF 图谱中查找外观特征并给出来源页码"),
            ("⚖️", "比较刚才的生物与相似物种，并列出区别"),
        )
        for column, (icon, quick_task) in zip(quick_columns, quick_tasks):
            if column.button(
                f"{icon} {quick_task[:18]}...",
                key=f"quick_{abs(hash(quick_task))}",
                use_container_width=True,
                help=quick_task,
            ):
                quick_prompt = quick_task

        attachment_tab, pdf_tab = st.tabs(["图片附件", "PDF 附件"])
        with attachment_tab:
            uploaded_images = st.file_uploader(
                "上传水下生物图片",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=True,
                key=f"image_upload_{st.session_state.upload_nonce}",
                help="支持 JPG、PNG、WEBP；图片会交给视觉模型和多模态检索。",
            )
        with pdf_tab:
            uploaded_pdfs = st.file_uploader(
                "上传临时问答 PDF",
                type=["pdf"],
                accept_multiple_files=True,
                key=f"pdf_upload_{st.session_state.upload_nonce}",
                help="上传文件用于本轮临时解析，不会自动写入长期图谱索引。",
            )
        upload_col, clear_col = st.columns([1, 1])
        try:
            if uploaded_images or uploaded_pdfs:
                stage_selected_files(uploaded_images, uploaded_pdfs)
        except Exception as error:
            st.error(f"附件上传失败：{error}")
        if upload_col.button("加入本轮附件", use_container_width=True):
            try:
                stage_selected_files(uploaded_images, uploaded_pdfs)
            except Exception as error:
                st.error(f"附件上传失败：{error}")
                st.stop()
            st.rerun()
        if clear_col.button("清空本轮附件", use_container_width=True):
            st.session_state.attachments = []
            st.session_state.upload_nonce += 1
            st.rerun()

        if st.session_state.attachments:
            st.caption("本轮附件")
            attachment_columns = st.columns(4)
            for index, item in enumerate(st.session_state.attachments):
                with attachment_columns[index % 4]:
                    render_attachment(item)

        typed_prompt = st.chat_input(
            "输入问题，例如：给我 Jasus lalandii 的图片并说明识别特征"
        )
        prompt = typed_prompt or quick_prompt or None
        if prompt is not None:
            attachments = stage_selected_files(
                uploaded_images, uploaded_pdfs
            )
            st.session_state.messages.append(
                {
                    "role": "user",
                    "content": prompt,
                    "attachments": attachments,
                }
            )
            with st.chat_message("user"):
                for item in attachments:
                    render_attachment(item)
                st.markdown(prompt)

            payload = {
                "session_id": st.session_state.session_id,
                "query": prompt,
                "attachments": [
                    {"file_id": item["file_id"], "type": item["file_type"]}
                    for item in attachments
                ],
                "options": {
                    "memory_enabled": memory_enabled,
                    "rag_enabled": rag_enabled,
                    "vision_enabled": vision_enabled,
                    "pdf_enabled": pdf_enabled,
                    "mcp_enabled": mcp_enabled,
                    "mcp_retrieval_enabled": mcp_retrieval_enabled,
                    "image_search_enabled": image_search_enabled,
                    "citation_enabled": citation_enabled,
                    "log_enabled": log_enabled,
                    "hitl_enabled": False,
                },
            }
            with st.chat_message("assistant"):
                try:
                    task = api(
                        "POST",
                        "/api/chat/tasks",
                        json=payload,
                        timeout=30,
                    )
                except Exception as error:
                    st.error(f"无法创建后台任务：{error}")
                    st.stop()

                task_id = task["task_id"]
                status_box = st.status(
                    "Agent 后台任务已启动", expanded=True
                )
                progress_text = status_box.empty()
                timeout_seconds = int(
                    os.getenv("AQUABIO_CHAT_UI_TIMEOUT", "360")
                )
                result = None
                while True:
                    try:
                        task = api(
                            "GET",
                            f"/api/chat/tasks/{task_id}",
                            timeout=15,
                        )
                    except Exception as error:
                        status_box.update(
                            label="无法读取后台状态",
                            state="error",
                            expanded=True,
                        )
                        progress_text.error(str(error))
                        st.stop()
                    elapsed = float(task.get("elapsed_seconds", 0))
                    progress_text.markdown(
                        f"**阶段：{task.get('stage', '')}**  \n"
                        f"{task.get('detail', '')}  \n"
                        f"已耗时：`{elapsed:.1f}` 秒  \n"
                        f"任务 ID：`{task_id}`"
                    )
                    if task["status"] == "completed":
                        result = task["result"]
                        status_box.update(
                            label=f"Agent 已完成，共 {elapsed:.1f} 秒",
                            state="complete",
                            expanded=False,
                        )
                        break
                    if task["status"] in {"failed", "cancelled"}:
                        status_box.update(
                            label=task.get("stage", "任务失败"),
                            state="error",
                            expanded=True,
                        )
                        progress_text.error(
                            task.get("error")
                            or task.get("detail")
                            or "后台任务未完成。"
                        )
                        st.stop()
                    if elapsed >= timeout_seconds:
                        try:
                            api(
                                "DELETE",
                                f"/api/chat/tasks/{task_id}",
                                timeout=10,
                            )
                        except Exception:
                            pass
                        status_box.update(
                            label="请求超时，已停止前端等待",
                            state="error",
                            expanded=True,
                        )
                        progress_text.error(
                            f"请求已运行超过 {timeout_seconds} 秒，已向后端发送取消请求。"
                            "请检查可见的 API 后台窗口；如果正在等待大模型或 MCP 网络响应，"
                            "建议先关闭\u201cRAG-Anything MCP\u201d或切换到较快模式后重试。"
                        )
                        st.stop()
                    time.sleep(1)

                if result.get("images"):
                    image = result["images"][0]
                    st.subheader("最佳匹配图片")
                    source_label = {
                        "raganything_pdf_image": "PDF 原图",
                        "image_retrieval": "本地图库",
                        "wikimedia_commons": "Wikimedia Commons",
                    }.get(image.get("source", ""), image.get("source", ""))
                    caption_parts = [
                        image.get("scientific_name")
                        or image.get("common_name")
                        or image["image_id"],
                        source_label,
                    ]
                    if image.get("page") is not None:
                        caption_parts.append(f"PDF page {image['page']}")
                    st.image(
                        absolute_url(image["image_url"]),
                        caption=" · ".join(
                            value for value in caption_parts if value
                        ),
                        width=420,
                    )
                model = result.get("model", {})
                if model:
                    st.caption(
                        "本次回答模型："
                        f"{model.get('provider', '')} / "
                        f"{model.get('name', '')}；"
                        f"实际调用：{'是' if model.get('called') else '否'}；"
                        f"本地降级：{'是' if model.get('fallback') else '否'}"
                    )
                st.markdown(result["answer"])
                for warning in result.get("warnings", []):
                    st.warning(warning)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "attachments": [
                        {
                            **image,
                            "file_type": "image",
                            "type": "image",
                            "url": image.get("image_url", ""),
                            "file_path": image.get("image_path", ""),
                            "file_name": image.get("image_id", ""),
                        }
                        for image in result.get("images", [])
                    ],
                }
            )
            st.session_state.last_result = result
            st.session_state.attachments = []
            st.session_state.upload_nonce += 1
            st.rerun()

# ===== TAB: ReAct 检测编排 =====
with tab_react:
    st.markdown(
        """
        <div class="aquabio-hero">
          <h1>🤖 ReAct 检测编排</h1>
          <p>Agent 自主决策 · VLM理解 → 退化评估 → 增强 → 检测 → 小目标重检 → 交叉验证 → RAG验证</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 流水线可视化
    st.markdown(
        """
        <div class="react-pipeline">
            <div class="react-pipeline-step">1.退化评估</div>
            <div class="react-pipeline-step">2.VLM理解</div>
            <div class="react-pipeline-step">3.增强</div>
            <div class="react-pipeline-step">4.YOLO检测</div>
            <div class="react-pipeline-step">5.小目标重检</div>
            <div class="react-pipeline-step">6.交叉验证</div>
            <div class="react-pipeline-step">7.RAG验证</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    react_col1, react_col2 = st.columns([2.5, 1])

    with react_col2:
        st.markdown("#### ⚙️ 检测参数")
        react_conf = st.slider("置信度阈值", 0.1, 0.9, 0.25, 0.05, key="react_conf",
                               help="越高越严格，检出少但更准确")
        react_auto_enhance = st.checkbox("自动增强", value=True, key="react_auto_enhance")
        react_auto_verify = st.checkbox("RAG 知识验证", value=True, key="react_auto_verify")

        st.markdown("---")
        st.markdown("#### 📊 模型信息")
        st.markdown("""
        - **检测**: YOLOv8n (12类)
        - **增强**: MembraneNet (6.66M)
        - **VLM**: Qwen-VL-Plus
        - **RAG**: ChromaDB + BGE-M3
        """)

    with react_col1:
        st.markdown('<div class="react-upload-zone">', unsafe_allow_html=True)
        uploaded_react = st.file_uploader(
            "📎 上传水下图像", type=["jpg", "jpeg", "png", "webp"], key="react_uploader"
        )
        st.markdown('</div>', unsafe_allow_html=True)

    if uploaded_react is not None:
        react_img = Image.open(uploaded_react).convert("RGB")

        img_col, info_col = st.columns([2, 1])
        with img_col:
            st.image(react_img, caption="📷 原始图像", use_container_width=True)
        with info_col:
            img_w, img_h = react_img.size
            st.markdown(f"""
            **图像信息**
            - 尺寸: {img_w} × {img_h}
            - 格式: {uploaded_react.type}
            - 大小: {len(uploaded_react.getvalue())/1024:.1f} KB
            """)

        if st.button("🚀 启动 Agent ReAct 检测", key="react_run", type="primary",
                      use_container_width=True):
            import numpy as np
            react_image_np = np.array(react_img)

            # 进度容器
            progress = st.progress(0, text="初始化 Agent...")
            status = st.empty()

            with st.spinner("Agent 正在运行 ReAct 循环..."):
                try:
                    from aquabio_detection.detection_agent import ReActAgent

                    # 捕获 Agent 的 trace 用于实时展示
                    agent = ReActAgent(max_steps=8, verbose=True)
                    react_result = agent.run(react_image_np, conf_threshold=react_conf)

                    if react_result.get("report"):
                        progress.progress(100, text="✅ 完成！")
                        st.success("✅ Agent 检测完成！")

                        # 指标卡片
                        det = react_result.get("detect_result", {})
                        total = det.get("total_count", 0)
                        vlm = react_result.get("vlm_result", {})
                        timings = react_result.get("timings", {})
                        total_time = sum(timings.values()) if timings else 0

                        m1, m2, m3, m4 = st.columns(4)
                        with m1:
                            st.markdown(f'<div class="react-metric-card"><div class="react-metric-value">{total}</div><div class="react-metric-label">检测目标</div></div>',
                                       unsafe_allow_html=True)
                        with m2:
                            species_count = len(det.get("count_by_class", {}))
                            st.markdown(f'<div class="react-metric-card"><div class="react-metric-value">{species_count}</div><div class="react-metric-label">物种种类</div></div>',
                                       unsafe_allow_html=True)
                        with m3:
                            st.markdown(f'<div class="react-metric-card"><div class="react-metric-value">{total_time:.0f}</div><div class="react-metric-label">总耗时(ms)</div></div>',
                                       unsafe_allow_html=True)
                        with m4:
                            vlm_status = "✅" if vlm.get("success") else "❌"
                            st.markdown(f'<div class="react-metric-card"><div class="react-metric-value">{vlm_status}</div><div class="react-metric-label">VLM 状态</div></div>',
                                       unsafe_allow_html=True)

                        st.markdown("---")

                        # ReAct 轨迹展示
                        st.markdown("### 🔄 ReAct 推理轨迹")
                        trace = react_result.get("trace", [])
                        for t in trace:
                            step_num = t.get("step", "?")
                            thought = t.get("thought", "")
                            action = t.get("action", "")
                            obs = t.get("observation", {})

                            obs_str = json.dumps(obs, ensure_ascii=False, default=str) if obs else ""

                            st.markdown(f"""
                            <div class="react-step">
                                <span class="react-badge react-badge-thought">Step {step_num}</span>
                                <span class="react-badge react-badge-action">{action}</span>
                                <div class="react-thought">{thought}</div>
                                <div class="react-action">→ {action}()</div>
                                <div class="react-observation">📊 {obs_str[:150]}{"..." if len(obs_str) > 150 else ""}</div>
                            </div>
                            """, unsafe_allow_html=True)

                        st.markdown("---")

                        # 交叉验证高亮
                        # (从 trace 中找 cross_check)
                        cross_check = None
                        for t in trace:
                            if t.get("action") == "cross_check_vlm_yolo":
                                cross_check = t.get("observation", {})
                                break

                        if cross_check and not cross_check.get("skipped"):
                            if cross_check.get("consistent"):
                                st.markdown("""
                                <div class="cross-check-ok">
                                    ✅ VLM-YOLO 交叉验证一致：两个模型都识别为同一物种
                                </div>
                                """, unsafe_allow_html=True)
                            else:
                                vlm_sp = cross_check.get("vlm_species", [])
                                yolo_sp = cross_check.get("yolo_species", [])
                                warning = cross_check.get("warning", "")
                                st.markdown(f"""
                                <div class="cross-check-warn">
                                    ⚠️ VLM-YOLO 不一致！<br>
                                    VLM 识别: {vlm_sp} | YOLO 检测: {yolo_sp}<br>
                                    {warning}
                                </div>
                                """, unsafe_allow_html=True)
                            st.markdown("")

                        # 完整报告
                        with st.expander("📄 完整检测报告", expanded=True):
                            st.markdown(react_result["report"])

                        # 下载报告
                        st.download_button(
                            "💾 下载报告 (Markdown)",
                            data=react_result["report"],
                            file_name=f"react_report_{uploaded_react.name.split('.')[0]}.md",
                            mime="text/markdown",
                        )

                    else:
                        progress.progress(0, text="❌ 失败")
                        st.error("Agent 执行失败")

                except Exception as e:
                    import traceback
                    progress.progress(0, text="❌ 出错")
                    st.error(f"Agent 执行出错: {e}")
                    with st.expander("查看错误详情"):
                        st.code(traceback.format_exc())

# ===== TAB 2: 水下目标检测 =====
with tab_detection:
    st.markdown(
        """
        <div class="aquabio-hero">
          <h1>🔍 水下目标检测</h1>
          <p>基于 YOLOv8 · DUO + Aquarium + RUOD 三数据集训练 · 12类水下生物识别</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    # 检测物种快速参考
    det_expander = st.expander("📋 YOLOv8 检测支持的 12 类物种", expanded=False)
    with det_expander:
        det_species = [
            ("海参", "holothurian"), ("海胆", "echinus"), ("扇贝", "scallop"),
            ("海星", "starfish"), ("鱼", "fish"), ("水母", "jellyfish"),
            ("鲨鱼", "shark"), ("魟鱼", "stingray"), ("珊瑚", "corals"),
            ("潜水员", "diver"), ("海龟", "turtle"), ("墨鱼", "cuttlefish"),
        ]
        det_cols = st.columns(3)
        for i, (cn, en) in enumerate(det_species):
            with det_cols[i % 3]:
                st.markdown(
                    f'<span style="font-size:.82rem;">'
                    f'<strong>{cn}</strong> '
                    f'<span style="color:#888;">({en})</span>'
                    f'</span>',
                    unsafe_allow_html=True,
                )

    # 检测设置
    det_col1, det_col2, det_col3 = st.columns([2, 1, 2])
    with det_col2:
        conf_threshold = st.slider(
            "置信度阈值",
            0.1, 0.9, st.session_state.get("conf_threshold", 0.25), 0.05,
            key="det_conf_slider",
            help="越高越严格，检测到的目标越少但更准确",
        )

    uploaded_file = st.file_uploader(
        "上传水下图片",
        type=["jpg", "jpeg", "png", "webp"],
        key="detection_image_upload",
        help="支持常见图片格式，建议分辨率 640×640 以上",
    )

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")

        # 增强选项
        use_enhance = st.checkbox(
            "🌊 先水下增强再检测",
            value=False,
            key="det_use_enhance",
            help="启用后，先对图片进行水下增强处理，再进行目标检测，可提升低质量水下图片的检测准确率",
        )

        if use_enhance:
            # 清除上次增强 Tab 的缓存，避免误用不相关的图片
            st.session_state.pop("last_enhanced", None)
            st.info("💡 将调用 MembraneNet 对上传图片进行实时增强后再检测")

        col1, col2 = st.columns([1, 1])
        with col1:
            st.markdown("**原始图片**")
            st.image(image, use_container_width=True)

        with col2:
            btn_label = "🚀 先增强再检测" if use_enhance else "🚀 开始检测"
            if st.button(btn_label, type="primary", use_container_width=True, key="detect_btn"):
                with st.spinner("正在处理..."):
                    # 先增强
                    if use_enhance:
                        try:
                            enhancer = get_enhancer()
                            t0 = time.time()
                            detect_image = enhancer.enhance(image)
                            elapsed = time.time() - t0
                            st.markdown("**增强后图片**")
                            st.image(detect_image, use_container_width=True)
                            st.caption(f"✅ MembraneNet 增强完成 ({elapsed:.1f}s)，正在检测...")
                        except FileNotFoundError:
                            st.warning("增强模型不可用，使用原始图片检测")
                            detect_image = image
                        except Exception as e:
                            st.warning(f"增强失败 ({e})，使用原始图片检测")
                            detect_image = image
                    else:
                        detect_image = image

                    detector = get_detector()

                    detection, annotated_img = detector.detect_with_visualization(
                        detect_image, conf_threshold=conf_threshold
                    )

                    st.markdown("**检测结果**")
                    st.image(annotated_img, use_container_width=True, channels="BGR")

                # 统计信息
                st.divider()
                total = detection["total_count"]

                c1, c2, c3 = st.columns(3)
                with c1:
                    st.markdown(f"""
                    <div class="stat-box">
                        <div class="stat-num">{total}</div>
                        <div class="stat-label">检测目标总数</div>
                    </div>
                    """, unsafe_allow_html=True)
                with c2:
                    unique = len(detection["count_by_class"])
                    st.markdown(f"""
                    <div class="stat-box">
                        <div class="stat-num">{unique}</div>
                        <div class="stat-label">物种种类数</div>
                    </div>
                    """, unsafe_allow_html=True)
                with c3:
                    top_cls = max(detection["count_by_class"].items(), key=lambda x: x[1])[0] if detection["count_by_class"] else "无"
                    st.markdown(f"""
                    <div class="stat-box">
                        <div class="stat-num" style="font-size:1.2rem;">{top_cls}</div>
                        <div class="stat-label">最多物种</div>
                    </div>
                    """, unsafe_allow_html=True)

                # 详细结果
                if detection["detections"]:
                    st.divider()
                    st.markdown("### 检测详情")

                    for i, det in enumerate(detection["detections"]):
                        cls_name = det["class_name_cn"]
                        cls_en = det["class_name"]
                        conf = det["confidence"]
                        bbox = det["bbox"]

                        conf_color = "#2e7d32" if conf > 0.7 else "#f57f17" if conf > 0.4 else "#c62828"

                        st.markdown(f"""
                        <div class="det-card">
                            <span class="det-class">#{i+1} {cls_name}</span>
                            <span style="font-size:.8rem;color:#607786;">({cls_en})</span>
                            <span style="color:{conf_color};font-weight:700;margin-left:.5rem;">{conf:.1%}</span>
                            <span style="font-size:.72rem;color:#888;margin-left:.5rem;">
                                位置: [{int(bbox[0])}, {int(bbox[1])}, {int(bbox[2])}, {int(bbox[3])}]
                            </span>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.warning("未检测到水下生物目标，请尝试降低置信度阈值或更换图片。")

# ===== TAB 3: 水下图像增强 =====
with tab_enhance:
    st.markdown(
        """
        <div class="aquabio-hero">
          <h1>🌊 水下图像增强</h1>
          <p>MembraneNet · 轻量级 UNet + Swin Transformer · 颜色物理先验调制</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 算法简介卡片
    with st.expander("📖 算法简介 — MembraneNet", expanded=False):
        st.markdown("""
        **MembraneNet** 是一个轻量级水下图像增强网络，专为水下退化图像设计。

        **核心架构：**
        - **UNet 编码器-解码器**作为主干网络，通过跳跃连接保留细节信息
        - **Swin Transformer 瓶颈层**：在编码器最深处理入窗口多头自注意力机制，在全局范围内校正水下色偏
        - **颜色物理先验调制**：从 HSV/Lab 颜色空间提取全局颜色统计量，对编码器各级特征进行 Feature-wise Linear Modulation（FiLM），帮助模型理解水下光学退化规律

        **训练策略：**
        - 使用 **L1 + SSIM + 色彩 + 边缘** 四种损失函数的组合进行端到端训练
        - 在 **UIEB** 水下图像增强数据集上训练，包含 890 张真实水下退化图像及其参考图

        模型推理速度较快，支持大图分块处理（tiled processing），可在 CPU 或 GPU 上运行。
        """)

    # 模型指标
    enhancer = get_enhancer()
    if enhancer.ready:
        info = enhancer.model_info
    else:
        info = {"psnr": 20.57, "ssim": 0.8467, "params_M": 6.66, "device": "待加载"}

    metric_cols = st.columns(4)
    with metric_cols[0]:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-num">{info.get('psnr', 20.57):.2f}</div>
            <div class="stat-label">PSNR (dB)</div>
        </div>
        """, unsafe_allow_html=True)
    with metric_cols[1]:
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-num">{info.get('ssim', 0.8467):.4f}</div>
            <div class="stat-label">SSIM</div>
        </div>
        """, unsafe_allow_html=True)
    with metric_cols[2]:
        params_m = info.get('params_M', 15.4)
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-num">{params_m:.1f}M</div>
            <div class="stat-label">参数量</div>
        </div>
        """, unsafe_allow_html=True)
    with metric_cols[3]:
        dev_str = info.get('device', '待加载')
        if dev_str == 'cuda':
            dev_label = 'GPU (CUDA)'
        elif dev_str == 'cpu':
            dev_label = 'CPU'
        else:
            dev_label = dev_str
        st.markdown(f"""
        <div class="stat-box">
            <div class="stat-num" style="font-size:1.1rem;">{dev_label}</div>
            <div class="stat-label">推理设备</div>
        </div>
        """, unsafe_allow_html=True)

    # 上传区域
    uploaded_enhance = st.file_uploader(
        "上传水下图片进行增强",
        type=["jpg", "jpeg", "png", "webp"],
        key="enhance_image_upload",
        help="上传一张水下退化图片，MembraneNet 将对其进行色彩恢复和清晰度增强",
    )

    if uploaded_enhance:
        raw_image = Image.open(uploaded_enhance).convert("RGB")

        col_before, col_after = st.columns([1, 1])

        with col_before:
            st.markdown("**原始图片**")
            st.image(raw_image, use_container_width=True)

        with col_after:
            btn_placeholder = st.empty()
            if btn_placeholder.button(
                "🌊 开始增强",
                type="primary",
                use_container_width=True,
                key="enhance_btn",
            ):
                with st.spinner("MembraneNet 正在增强中..."):
                    try:
                        t0 = time.time()
                        enhanced_image = enhancer.enhance(raw_image)
                        elapsed = time.time() - t0

                        # 存入 session_state 供 Tab 2 复用
                        st.session_state["last_enhanced"] = enhanced_image

                        st.markdown("**增强结果**")
                        st.image(enhanced_image, use_container_width=True)
                        st.caption(f"✅ 增强完成，耗时 {elapsed:.1f} 秒")

                        # 下载按钮
                        from io import BytesIO
                        buf = BytesIO()
                        enhanced_image.save(buf, format="PNG")
                        st.download_button(
                            label="📥 下载增强图片 (PNG)",
                            data=buf.getvalue(),
                            file_name=f"enhanced_{uploaded_enhance.name.rsplit('.', 1)[0]}.png",
                            mime="image/png",
                            use_container_width=True,
                        )

                    except FileNotFoundError as e:
                        st.error(f"模型权重文件未找到：{e}")
                    except Exception as e:
                        st.error(f"增强过程出错：{e}")
            else:
                st.info("点击上方按钮开始增强")

# ===== TAB 3 结束 =====
