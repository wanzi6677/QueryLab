"""Local stdio server and a client that runs the QueryLab agent through MCP."""
import sys
import json
from typing import Any
from pathlib import Path
import anyio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import agent
import knowledge


def serve():
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations
    import lab

    server = FastMCP("QueryLab Demo", log_level="WARNING")
    readonly = ToolAnnotations(readOnlyHint=True, openWorldHint=False)
    tables = agent.schema(lab.DB, lab.TABLES)

    @server.tool(annotations=readonly)
    def search_knowledge(query: str) -> dict[str, Any]:
        """检索订单指标定义与来源编号，最多两条。"""
        return {"sources": knowledge.search(query)}

    @server.tool(annotations=readonly)
    def describe_table(table: str) -> dict[str, Any]:
        """查询模拟 orders 表的字段、类型和状态样例。"""
        return agent.describe(table, tables, lab.run)

    @server.tool(annotations=readonly)
    def run_sql(sql: str) -> dict[str, Any]:
        """在模拟订单库执行只读 SQLite 查询，返回总行数和最多五行预览。"""
        return agent.preview(sql, lab.run)

    server.run(transport="stdio")


async def client(question=None):
    params = StdioServerParameters(command=sys.executable,
        args=["-X", "utf8", str(Path(__file__).resolve()), "--mcp-demo"])
    async with stdio_client(params) as streams, ClientSession(*streams) as session:
        await session.initialize()
        tools = (await session.list_tools()).tools
        assert {t.name for t in tools} == {"search_knowledge","describe_table","run_sql"}
        assert all(t.annotations.readOnlyHint for t in tools)

        def call(name, args):
            result = anyio.from_thread.run(session.call_tool, name, args)
            if result.isError:
                raise ValueError(result.content[0].text)
            return result.structuredContent

        def solve():
            if question is not None:
                return agent.solve(question, {"orders"}, None, remote=call)
            for name,args in [
                ("run_sql",{"sql":"DELETE FROM orders"}),
                ("run_sql",{"sql":"SELECT * FROM sqlite_master"}),
                ("describe_table",{"table":"customer"}),
                ("search_knowledge",{"query":" "})]:
                try:
                    call(name,args)
                except ValueError:
                    continue
                raise AssertionError(name)
            assert call("run_sql",{"sql":"SELECT COUNT(*) FROM orders"})["rows"]==[[3]]
            actions = iter([("describe_table",{"table":"orders"}),
                            ("run_sql",{"sql":"SELECT bad_column FROM orders"}),
                            ("run_sql",{"sql":"SELECT SUM(amount) FROM orders WHERE status='已支付'"})])

            def model(history, timeout):
                assert "orders.paid_total" in history[0]["content"]
                action = next(actions,None)
                if not action:
                    return dict(role="assistant",content="合计 180")
                name,args = action
                return dict(role="assistant",tool_calls=[dict(id=str(len(history)),
                    function=dict(name=name,arguments=json.dumps(args)),type="function")])

            result = agent.solve("实收金额是多少？", {"orders"}, None, model, remote=call)
            assert "error" in result["trace"][1]["output"]
            assert result["status"]=="answered" and result["evidence"]["rows"]==[[180]]
            return result

        with anyio.fail_after(100):
            return await anyio.to_thread.run_sync(solve)


if __name__=="__main__":
    if sys.argv[1:]==["--mcp-demo"]:
        serve()
    elif sys.argv[1:]==["--check"]:
        if not __debug__:
            raise SystemExit("Run checks without -O")
        anyio.run(client)
        print("PASS: MCP stdio handshake, discovery, retrieval, SQL recovery and read restrictions")
    elif len(sys.argv)==3 and sys.argv[1]=="--ask":
        print(json.dumps(anyio.run(client,sys.argv[2]),ensure_ascii=False,indent=2))
    else:
        raise SystemExit("Use --mcp-demo, --check or --ask QUESTION")
