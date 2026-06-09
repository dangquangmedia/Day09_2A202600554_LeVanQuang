from __future__ import annotations

import json
from typing import Any
from langchain_core.tools import StructuredTool
from app.mcp_server import ShippingPartnerMCPServer


class MCPClient:
    """MCP Client that communicates with MCP Servers, discovers and wraps tools.
    
    This matches the standard MCP tool discovery flow:
    1. Connect to the MCP Server.
    2. Call tools/list to discover tools and their schemas.
    3. Call tools/call to execute.
    """

    def __init__(self, server: ShippingPartnerMCPServer | None = None) -> None:
        self.server = server or ShippingPartnerMCPServer()

    def discover_and_build_tools(self) -> list[StructuredTool]:
        """Discovery flow:
        1. Query MCP server for tools (list_tools).
        2. Read schema (name, description, inputSchema).
        3. Wrap them dynamically into LangChain tools.
        """
        wrapped_tools = []
        try:
            tools_list = self.server.list_tools()
        except Exception as e:
            # Graceful degradation if server is unavailable
            print(f"Error during MCP discovery: {e}")
            return []

        for t_info in tools_list:
            t_name = t_info["name"]
            t_desc = t_info["description"]
            
            # Tạo hàm wrapper thực tế gọi qua call_tool của MCP server.
            # Dùng closure binding tên tool tương ứng.
            def make_call(name: str = t_name):
                def call_wrapper(**kwargs: Any) -> str:
                    try:
                        res = self.server.call_tool(name, kwargs)
                        if res.get("isError"):
                            return json.dumps({
                                "status": "error", 
                                "message": f"MCP tool execution failed: {res.get('content')}"
                            }, ensure_ascii=False)
                        return str(res.get("content", ""))
                    except Exception as err:
                        return json.dumps({
                            "status": "error", 
                            "message": f"MCP communication error: {str(err)}"
                        }, ensure_ascii=False)
                return call_wrapper

            # Tạo StructuredTool tự động từ metadata của MCP
            tool = StructuredTool.from_function(
                func=make_call(t_name),
                name=t_name,
                description=t_desc,
            )
            wrapped_tools.append(tool)

        return wrapped_tools
