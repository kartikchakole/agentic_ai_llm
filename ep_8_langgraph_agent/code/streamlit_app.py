from __future__ import annotations

import html
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

# Ensure local imports work regardless of the working directory used to launch Streamlit.
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from langgraph_agent import build_agent, groq_model  # noqa: E402


st.set_page_config(
    page_title="LangGraph AI Assistant",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        /* App background & typography */
        .stApp {
            background: radial-gradient(circle at top center, #141926 0%, #0b0d13 55%, #07090d 100%);
            color: #eceff4;
        }

        [data-testid="stHeader"] {
            background: rgba(11, 13, 19, 0.65);
            backdrop-filter: blur(12px);
        }

        /* Sidebar styling */
        [data-testid="stSidebar"] {
            background: #0d1017;
            border-right: 1px solid rgba(255, 255, 255, 0.07);
        }

        [data-testid="stSidebar"] .stButton > button {
            width: 100%;
            text-align: left;
            justify-content: flex-start;
            border-radius: 10px;
            border: 1px solid rgba(255, 255, 255, 0.08);
            background: rgba(255, 255, 255, 0.03);
            color: #e5e9f0;
            transition: all 0.2s ease;
        }

        [data-testid="stSidebar"] .stButton > button:hover {
            border-color: rgba(0, 212, 255, 0.45);
            background: rgba(255, 255, 255, 0.07);
        }

        /* Header pill */
        .hero-header {
            text-align: center;
            padding: 1.4rem 1rem 0.8rem 1rem;
            max-width: 780px;
            margin: 0 auto 1rem auto;
        }

        .hero-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            padding: 0.3rem 0.85rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            color: #a5f3fc;
            background: rgba(6, 182, 212, 0.12);
            border: 1px solid rgba(34, 211, 238, 0.28);
            margin-bottom: 0.75rem;
        }

        .hero-title {
            font-size: 2rem;
            font-weight: 700;
            margin: 0;
            background: linear-gradient(90deg, #ffffff 0%, #a5b4fc 50%, #67e8f9 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }

        .hero-subtitle {
            color: #94a3b8;
            font-size: 0.95rem;
            margin-top: 0.4rem;
        }

        /* Chat message bubbles */
        [data-testid="stChatMessage"] {
            background: rgba(255, 255, 255, 0.025);
            border: 1px solid rgba(255, 255, 255, 0.06);
            border-radius: 16px;
            padding: 0.95rem 1.1rem;
            margin-bottom: 0.75rem;
            max-width: 860px;
            margin-left: auto;
            margin-right: auto;
        }

        /* Tool call cards */
        .tool-step-card {
            background: rgba(15, 23, 42, 0.85);
            border: 1px solid rgba(56, 189, 248, 0.22);
            border-left: 3px solid #38bdf8;
            border-radius: 10px;
            padding: 0.65rem 0.85rem;
            margin: 0.4rem 0;
            font-size: 0.88rem;
        }

        .tool-step-card.calc {
            border-color: rgba(168, 85, 247, 0.28);
            border-left-color: #a855f7;
        }

        .tool-step-title {
            font-weight: 600;
            color: #e2e8f0;
            margin-bottom: 0.25rem;
        }

        .tool-step-meta {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.82rem;
            color: #93c5fd;
            word-break: break-word;
        }

        .tool-step-result {
            margin-top: 0.35rem;
            padding-top: 0.35rem;
            border-top: 1px dashed rgba(255, 255, 255, 0.1);
            color: #86efac;
            font-size: 0.85rem;
        }

        /* RGB Animated Search / Chat Bar */
        @keyframes rgbBorderFlow {
            0%   { background-position: 0% 50%; }
            50%  { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }

        [data-testid="stBottom"],
        [data-testid="stBottomBlockContainer"] {
            background: linear-gradient(to top, rgba(7, 9, 13, 0.98) 65%, rgba(7, 9, 13, 0)) !important;
        }

        [data-testid="stChatInput"] {
            max-width: 860px;
            margin: 0 auto;
            position: relative;
            padding: 2.5px !important;
            border-radius: 20px !important;
            background: linear-gradient(
                90deg,
                #ff0055,
                #ff7b00,
                #ffd500,
                #00ff88,
                #00d4ff,
                #7b2cbf,
                #ff00aa,
                #ff0055
            ) !important;
            background-size: 300% 300% !important;
            animation: rgbBorderFlow 4.5s ease infinite !important;
            box-shadow:
                0 0 18px rgba(0, 212, 255, 0.28),
                0 0 32px rgba(255, 0, 128, 0.20) !important;
            transition: box-shadow 0.25s ease, transform 0.2s ease;
        }

        [data-testid="stChatInput"]:focus-within {
            box-shadow:
                0 0 24px rgba(0, 255, 170, 0.45),
                0 0 44px rgba(0, 212, 255, 0.38),
                0 0 60px rgba(255, 0, 170, 0.28) !important;
            transform: translateY(-1px);
        }

        [data-testid="stChatInput"] > div {
            background: #121622 !important;
            border-radius: 17.5px !important;
            border: none !important;
        }

        [data-testid="stChatInput"] textarea {
            color: #f8fafc !important;
            caret-color: #38bdf8 !important;
        }

        [data-testid="stChatInput"] textarea::placeholder {
            color: #94a3b8 !important;
        }

        [data-testid="stChatInputSubmitButton"] {
            background: linear-gradient(135deg, #06b6d4, #8b5cf6) !important;
            color: #ffffff !important;
            border-radius: 12px !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def get_compiled_agent():
    return build_agent()


def init_state() -> None:
    if "chats" not in st.session_state:
        first_id = str(uuid.uuid4())
        st.session_state.chats = {
            first_id: {
                "title": "New Chat",
                "created_at": datetime.now().strftime("%I:%M %p"),
                "messages": [],
            }
        }
        st.session_state.active_chat_id = first_id

    if "active_chat_id" not in st.session_state or st.session_state.active_chat_id not in st.session_state.chats:
        if st.session_state.chats:
            st.session_state.active_chat_id = next(iter(st.session_state.chats))
        else:
            new_id = str(uuid.uuid4())
            st.session_state.chats[new_id] = {
                "title": "New Chat",
                "created_at": datetime.now().strftime("%I:%M %p"),
                "messages": [],
            }
            st.session_state.active_chat_id = new_id


def create_new_chat() -> None:
    chat_id = str(uuid.uuid4())
    st.session_state.chats[chat_id] = {
        "title": "New Chat",
        "created_at": datetime.now().strftime("%I:%M %p"),
        "messages": [],
    }
    st.session_state.active_chat_id = chat_id


def delete_chat(chat_id: str) -> None:
    if chat_id in st.session_state.chats:
        del st.session_state.chats[chat_id]
    if not st.session_state.chats:
        create_new_chat()
    elif st.session_state.active_chat_id == chat_id:
        st.session_state.active_chat_id = next(iter(st.session_state.chats))


def render_tool_steps(steps: list[dict[str, Any]]) -> None:
    if not steps:
        return
    with st.expander(f"🔎 Search & Tool Trace ({len(steps)} step{'s' if len(steps) != 1 else ''})", expanded=False):
        for step in steps:
            name = html.escape(str(step.get("name", "tool")))
            args = html.escape(str(step.get("args", {})))
            result = html.escape(str(step.get("result", "")))
            is_calc = step.get("name") == "calculator"
            icon = "🧮" if is_calc else "🌐"
            card_cls = "tool-step-card calc" if is_calc else "tool-step-card"
            st.markdown(
                f"""
                <div class="{card_cls}">
                    <div class="tool-step-title">{icon} {name}</div>
                    <div class="tool-step-meta">Input: {args}</div>
                    <div class="tool-step-result">Result: {result}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("### ✨ LangGraph Chat")
        st.caption(f"Model: `{groq_model}`")

        if st.button("＋ New Chat", use_container_width=True, type="primary"):
            create_new_chat()
            st.rerun()

        history_query = st.text_input(
            "Search history",
            placeholder="Filter chats by title or message...",
            label_visibility="collapsed",
        ).strip().lower()

        st.markdown("---")
        st.markdown("**Chat History**")

        chat_items = list(st.session_state.chats.items())[::-1]
        matched = 0
        for chat_id, chat in chat_items:
            title = chat["title"]
            msg_blob = " ".join(m.get("content", "") for m in chat["messages"]).lower()
            if history_query and history_query not in title.lower() and history_query not in msg_blob:
                continue

            matched += 1
            is_active = chat_id == st.session_state.active_chat_id
            col1, col2 = st.columns([0.82, 0.18])
            with col1:
                prefix = "🟢 " if is_active else "💬 "
                label = f"{prefix}{title}"
                if st.button(label, key=f"select_{chat_id}", use_container_width=True):
                    st.session_state.active_chat_id = chat_id
                    st.rerun()
            with col2:
                if st.button("🗑", key=f"del_{chat_id}", help="Delete chat"):
                    delete_chat(chat_id)
                    st.rerun()

        if matched == 0:
            st.caption("No matching conversations.")

        st.markdown("---")
        if st.button("Clear All History", use_container_width=True):
            st.session_state.chats = {}
            create_new_chat()
            st.rerun()


def run_agent_turn(chat: dict[str, Any], prompt: str) -> None:
    chat["messages"].append({"role": "user", "content": prompt})
    if chat["title"] == "New Chat":
        chat["title"] = (prompt[:32] + "…") if len(prompt) > 32 else prompt

    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)

    lc_history = []
    for msg in chat["messages"]:
        if msg["role"] == "user":
            lc_history.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            lc_history.append(AIMessage(content=msg["content"]))

    agent = get_compiled_agent()
    tool_steps: list[dict[str, Any]] = []
    pending_calls: dict[str, dict[str, Any]] = {}
    seen_ids: set[str] = set()
    final_answer = ""

    with st.chat_message("assistant", avatar="✨"):
        status_box = st.status("Thinking and checking tools...", expanded=True)
        answer_placeholder = st.empty()

        try:
            for chunk in agent.stream({"messages": lc_history}, stream_mode="values"):
                latest = chunk["messages"][-1]
                msg_key = getattr(latest, "id", None) or f"{latest.__class__.__name__}:{len(chunk['messages'])}"
                if msg_key in seen_ids:
                    continue
                seen_ids.add(msg_key)

                cls_name = latest.__class__.__name__
                if cls_name == "HumanMessage":
                    continue

                tool_calls = getattr(latest, "tool_calls", None)
                if tool_calls:
                    for tc in tool_calls:
                        tc_id = tc.get("id") or tc.get("name", "tool")
                        entry = {
                            "name": tc.get("name", "tool"),
                            "args": tc.get("args", {}),
                            "result": "",
                        }
                        pending_calls[tc_id] = entry
                        tool_steps.append(entry)
                        icon = "🧮" if entry["name"] == "calculator" else "🔎"
                        status_box.write(f"{icon} **Calling `{entry['name']}`** with `{entry['args']}`")

                elif cls_name == "ToolMessage":
                    tc_id = getattr(latest, "tool_call_id", None)
                    result_text = str(latest.content)
                    if tc_id and tc_id in pending_calls:
                        pending_calls[tc_id]["result"] = result_text
                    elif tool_steps:
                        tool_steps[-1]["result"] = result_text
                    status_box.write(f"✅ **Tool Result:** `{result_text}`")

                elif getattr(latest, "content", ""):
                    final_answer = str(latest.content)
                    answer_placeholder.markdown(final_answer)

            status_label = (
                f"Completed with {len(tool_steps)} tool step{'s' if len(tool_steps) != 1 else ''}"
                if tool_steps
                else "Answered directly"
            )
            status_box.update(label=status_label, state="complete", expanded=False)

        except Exception as exc:
            status_box.update(label="Error running agent", state="error", expanded=True)
            final_answer = f"⚠️ Agent error: `{exc}`"
            answer_placeholder.error(final_answer)

    chat["messages"].append(
        {
            "role": "assistant",
            "content": final_answer or "No response generated.",
            "tool_steps": tool_steps,
        }
    )


def main() -> None:
    inject_custom_css()
    init_state()
    render_sidebar()

    active_chat = st.session_state.chats[st.session_state.active_chat_id]

    st.markdown(
        """
        <div class="hero-header">
            <div class="hero-badge">⚡ LangGraph + Groq Tool Agent</div>
            <h1 class="hero-title">What can I research or calculate?</h1>
            <p class="hero-subtitle">
                Ask questions, inspect live search &amp; calculator tool calls, and browse your chat history.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not active_chat["messages"]:
        st.markdown("#### Try a quick prompt")
        q_cols = st.columns(3)
        suggestions = [
            "What is the population of Japan divided by 2?",
            "What is the population of India?",
            "Calculate (1430000000 - 124000000) / 1000000",
        ]
        for idx, suggestion in enumerate(suggestions):
            if q_cols[idx].button(suggestion, key=f"suggest_{idx}", use_container_width=True):
                st.session_state.pending_prompt = suggestion
                st.rerun()

    for msg in active_chat["messages"]:
        avatar = "🧑" if msg["role"] == "user" else "✨"
        with st.chat_message(msg["role"], avatar=avatar):
            if msg["role"] == "assistant" and msg.get("tool_steps"):
                render_tool_steps(msg["tool_steps"])
            st.markdown(msg["content"])

    queued_prompt = st.session_state.pop("pending_prompt", None)
    user_prompt = st.chat_input("Search facts, run math, or ask anything...")
    prompt = queued_prompt or user_prompt

    if prompt:
        run_agent_turn(active_chat, prompt)


if __name__ == "__main__":
    if st.runtime.exists():
        main()
    else:
        from streamlit.web import cli as stcli

        sys.argv = ["streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]]
        raise SystemExit(stcli.main())
