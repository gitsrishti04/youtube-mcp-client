import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient
from dotenv import load_dotenv
from langchain_mistralai import ChatMistralAI
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.messages import ToolMessage
import json

load_dotenv()

SERVERS = { 
    "math": {
        "transport": "stdio",
        "command": "/opt/homebrew/bin/uv",
        "args": [
            "run",
            "fastmcp",
            "run",
            "/Users/srishti/Desktop/maths-mcp-server/main.py"
       ]
    },
   "expense": {
    "transport": "stdio",
    "command": "/opt/homebrew/bin/uv",
    "args": [
        "run",
        "fastmcp",
        "run",
        "/Users/srishti/Desktop/expense-tracker-mcp/main.py"
    ]
},
   "manim-server": {
    "transport": "stdio",
    "command": "/Users/srishti/Desktop/youtube-mcp-client/.venv/bin/python",
    "args": [
        "/Users/srishti/Desktop/manim-mcp-server/src/manim_server.py"
    ],
    "env": {
        "MANIM_EXECUTABLE": "/Users/srishti/Desktop/youtube-mcp-client/.venv/bin/manim"
    }
}
}

async def main():
    
    client = MultiServerMCPClient(SERVERS)
    tools = await client.get_tools()


    named_tools = {}
    for tool in tools:
        named_tools[tool.name] = tool

    print("Available tools:", named_tools.keys())

    llm = ChatMistralAI(model ="mistral-small-latest")
    llm_with_tools = llm.bind_tools(tools)

    prompt = "Draw a triangle rotating in place using the manim tool."
    response = await llm_with_tools.ainvoke(prompt)

    if not getattr(response, "tool_calls", None):
        print("\nLLM Reply:", response.content)
        return

    tool_messages = []
    for tc in response.tool_calls:
        selected_tool = tc["name"]
        selected_tool_args = tc.get("args") or {}
        selected_tool_id = tc["id"]

        result = await named_tools[selected_tool].ainvoke(selected_tool_args)
        tool_messages.append(ToolMessage(tool_call_id=selected_tool_id, content=json.dumps(result)))
        

    final_response = await llm_with_tools.ainvoke([prompt, response, *tool_messages])
    print(f"Final response: {final_response.content}")


if __name__ == '__main__':
    asyncio.run(main())