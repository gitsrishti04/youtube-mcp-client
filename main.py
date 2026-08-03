import asyncio
import json
from datetime import date
import streamlit as st
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage

load_dotenv()

st.set_page_config(
    page_title="MCP Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .stApp { background-color: #0f1117; color: #e8e8e8; }
    [data-testid="stSidebar"] {
        background-color: #161b27;
        border-right: 1px solid #2a2f3e;
    }
    .tool-badge {
        display: inline-block;
        background: #1e2a3a;
        border: 1px solid #2e4a6a;
        color: #5b9bd5;
        border-radius: 6px;
        padding: 2px 10px;
        font-size: 12px;
        margin: 2px 3px;
        font-family: monospace;
    }
    .status-pill {
        display: inline-block;
        padding: 3px 12px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
    }
    .status-ok  { background: #1a3a2a; color: #4caf82; border: 1px solid #2a5a3a; }
    .status-err { background: #3a1a1a; color: #cf6679; border: 1px solid #5a2a2a; }
    #MainMenu, footer { visibility: hidden; }
    .block-container { padding-top: 1.5rem; }
</style>
""", unsafe_allow_html=True)

SERVERS = {
    "math": {
        "transport": "stdio",
        "command": "/opt/homebrew/bin/uv",
        "args": ["run", "fastmcp", "run", "/Users/srishti/Desktop/maths-mcp-server/main.py"],
    },
    "expense": {
        "transport": "stdio",
        "command": "/opt/homebrew/bin/uv",
        "args": ["run", "fastmcp", "run", "/Users/srishti/Desktop/expense-tracker-mcp/main.py"],
    },
    "manim-server": {
        "transport": "stdio",
        "command": "/Users/srishti/Desktop/youtube-mcp-client/.venv/bin/python",
        "args": ["/Users/srishti/Desktop/manim-mcp-server/src/manim_server.py"],
        "env": {"MANIM_EXECUTABLE": "/Users/srishti/Desktop/youtube-mcp-client/.venv/bin/manim"},
    },
}

SYSTEM_PROMPT = (
    f"You are a helpful assistant. Today's date is {date.today().strftime('%B %d, %Y')}. "
    "You have access to math, expense tracking, and Manim animation tools. "
    "Use tools silently when needed and give a clear final answer after execution."
)

if "loop" not in st.session_state:
    st.session_state.loop = asyncio.new_event_loop()
    asyncio.set_event_loop(st.session_state.loop)

loop = st.session_state.loop

if "initialized" not in st.session_state:
    with st.spinner("Connecting to MCP servers…"):
        try:
            client = MultiServerMCPClient(SERVERS)
            tools  = loop.run_until_complete(client.get_tools())
            llm    = ChatMistralAI(model="mistral-small-latest", temperature=0)

            st.session_state.client         = client
            st.session_state.tools          = tools
            st.session_state.tool_map       = {t.name: t for t in tools}
            st.session_state.llm            = llm
            st.session_state.llm_with_tools = llm.bind_tools(tools)
            st.session_state.history        = [SystemMessage(content=SYSTEM_PROMPT)]
            st.session_state.initialized    = True
            st.session_state.init_error     = None
        except Exception as e:
            st.session_state.init_error  = str(e)
            st.session_state.initialized = False

with st.sidebar:
    st.markdown("## 🤖 MCP Assistant")
    st.divider()

    st.markdown("### Servers")
    for name in SERVERS:
        ok    = st.session_state.get("initialized", False)
        badge = "status-ok" if ok else "status-err"
        icon  = "●" if ok else "○"
        st.markdown(
            f'<span class="status-pill {badge}">{icon} {name}</span>',
            unsafe_allow_html=True,
        )

    st.divider()

    if st.session_state.get("initialized"):
        st.markdown("### Tools")
        for t in st.session_state.tools:
            st.markdown(f'<span class="tool-badge">⚙ {t.name}</span>', unsafe_allow_html=True)

    st.divider()

    if st.button("🗑 Clear chat", use_container_width=True):
        st.session_state.history = [SystemMessage(content=SYSTEM_PROMPT)]
        st.rerun()

    st.markdown(
        "<div style='color:#555;font-size:11px;margin-top:12px'>Powered by Mistral + MCP</div>",
        unsafe_allow_html=True,
    )

st.markdown("## Chat")

if st.session_state.get("init_error"):
    st.error(f"Failed to connect to MCP servers: {st.session_state.init_error}")
    st.stop()

for msg in st.session_state.history:
    if isinstance(msg, SystemMessage):
        continue
    elif isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.write(msg.content)
    elif isinstance(msg, AIMessage):
        if not getattr(msg, "tool_calls", None):
            with st.chat_message("assistant"):
                st.write(msg.content)
    elif isinstance(msg, ToolMessage):
        pass  # hide tool results from chat

user_input = st.chat_input("Ask anything — math, expenses, or Manim animations…")

if user_input and st.session_state.get("initialized"):
    st.session_state.history.append(HumanMessage(content=user_input))

    with st.spinner("Thinking…"):
        try:
            first = loop.run_until_complete(
                st.session_state.llm_with_tools.ainvoke(st.session_state.history)
            )
            st.session_state.history.append(first)

            if getattr(first, "tool_calls", None):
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
                        ToolMessage(
                            tool_call_id=tc["id"],
                            content=json.dumps(result, default=str),
                        )
                    )
                st.session_state.history.extend(tool_msgs)

                final = loop.run_until_complete(
                    st.session_state.llm.ainvoke(st.session_state.history)
                )
                st.session_state.history.append(AIMessage(content=final.content))

        except Exception as e:
            st.session_state.history.append(
                AIMessage(content=f"⚠️ Error: {str(e)}")
            )

    st.rerun()