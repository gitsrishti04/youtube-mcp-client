
# Placeholder client2.py template.
# NOTE: This template demonstrates the event-loop fix.
# Replace the omitted UI/tool logic with your existing logic.

import asyncio
import json
import streamlit as st
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage

load_dotenv()

SERVERS = {
    "math": {
        "transport": "stdio",
        "command": "/opt/homebrew/bin/uv",
        "args": ["run","fastmcp","run","/Users/srishti/Desktop/maths-mcp-server/main.py"],
    },
    "expense": {
        "transport": "stdio",
        "command": "/opt/homebrew/bin/uv",
        "args": ["run","fastmcp","run","/Users/srishti/Desktop/expense-tracker-mcp/main.py"],
    },
    "manim-server": {
        "transport": "stdio",
        "command": "/Users/srishti/Desktop/youtube-mcp-client/.venv/bin/python",
        "args": ["/Users/srishti/Desktop/manim-mcp-server/src/manim_server.py"],
        "env": {
            "MANIM_EXECUTABLE": "/Users/srishti/Desktop/youtube-mcp-client/.venv/bin/manim"
        },
    },
}

SYSTEM_PROMPT = "Use tools silently and answer after tool execution."

if "loop" not in st.session_state:
    st.session_state.loop = asyncio.new_event_loop()
    asyncio.set_event_loop(st.session_state.loop)

loop = st.session_state.loop

if "initialized" not in st.session_state:
    client = MultiServerMCPClient(SERVERS)
    tools = loop.run_until_complete(client.get_tools())
    llm = ChatMistralAI(model="mistral-small-latest", temperature=0)
    st.session_state.client = client
    st.session_state.tools = tools
    st.session_state.tool_map = {t.name: t for t in tools}
    st.session_state.llm = llm
    st.session_state.llm_with_tools = llm.bind_tools(tools)
    st.session_state.history = [SystemMessage(content=SYSTEM_PROMPT)]
    st.session_state.initialized = True

st.title("🤖 MCP Chat")

for m in st.session_state.history:
    if isinstance(m, HumanMessage):
        with st.chat_message("user"):
            st.write(m.content)
    elif isinstance(m, AIMessage) and not getattr(m, "tool_calls", None):
        with st.chat_message("assistant"):
            st.write(m.content)

prompt = st.chat_input("Ask anything")
if prompt:
    st.session_state.history.append(HumanMessage(content=prompt))
    first = loop.run_until_complete(
        st.session_state.llm_with_tools.ainvoke(st.session_state.history)
    )
    if not getattr(first, "tool_calls", None):
        st.session_state.history.append(first)
        st.rerun()

    st.session_state.history.append(first)
    tool_msgs = []
    for tc in first.tool_calls:
        args = tc.get("args") or {}
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                pass
        result = loop.run_until_complete(
            st.session_state.tool_map[tc["name"]].ainvoke(args)
        )
        tool_msgs.append(
            ToolMessage(tool_call_id=tc["id"], content=json.dumps(result, default=str))
        )

    st.session_state.history.extend(tool_msgs)

    final = loop.run_until_complete(
        st.session_state.llm.ainvoke(st.session_state.history)
    )
    st.session_state.history.append(AIMessage(content=final.content))
    st.rerun()
