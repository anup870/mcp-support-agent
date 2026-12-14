import anyio
from langchain_core.messages import AIMessage, ToolMessage
from mcp.server.mcpserver import MCPServer

from supportdesk import db
from supportdesk.agent.mcp_bridge import MCPTools
from supportdesk.agent.models import ScriptedChatModel, tool_call
from supportdesk.agent.runner import reject_all, run_request

REFUND = ("refund_item", {"order_id": "O-1001", "item_id": "I-101", "reason": "broken"})


def scripted(*steps, final="done"):
    """Emit each step (a list of tool calls) after the previous tool results arrive, then a final reply."""
    def script(msgs):
        n_ai_with_tools = sum(1 for m in msgs if isinstance(m, AIMessage) and m.tool_calls)
        if n_ai_with_tools < len(steps):
            return AIMessage("", tool_calls=[tool_call(n, a, i) for i, (n, a) in enumerate(steps[n_ai_with_tools])])
        last = [m for m in msgs if isinstance(m, ToolMessage)]
        return AIMessage(final + " | " + (last[-1].content if last else ""))
    return ScriptedChatModel(script=script)


def run(model, tmp_path, **kw):
    p = tmp_path / "d.db"
    db.create(p)
    res = anyio.run(lambda: run_request(model, "help", p, **kw))
    return res, db.snapshot(db.connect(p))


def test_reads_need_no_approval(tmp_path):
    res, _ = run(scripted([("get_order", {"order_id": "O-1001"})]), tmp_path)
    assert res.approvals_requested == []
    assert "O-1001" in res.reply


def test_write_pauses_for_approval_and_runs_once(tmp_path):
    res, snap = run(scripted([REFUND]), tmp_path)
    assert [p["tool"] for p in res.approvals_requested] == ["refund_item"]
    assert snap["refunded_items"] == ["I-101", "I-108"]
    assert sum(1 for s in res.tracer.spans if s["kind"] == "tool" and s["name"] == "refund_item") == 1


def test_rejected_write_never_runs(tmp_path):
    res, snap = run(scripted([REFUND]), tmp_path, approver=reject_all)
    assert snap["refunded_items"] == ["I-108"]
    assert "REJECTED" in res.reply


def test_mixed_turn_gets_one_approval_for_all_writes(tmp_path):
    step = [("get_order", {"order_id": "O-1001"}), REFUND,
            ("refund_item", {"order_id": "O-1001", "item_id": "I-102", "reason": "x"})]
    res, snap = run(scripted(step), tmp_path)
    assert len(res.approvals_requested) == 2
    assert snap["refunded_items"] == ["I-101", "I-102", "I-108"]


def test_partial_approval(tmp_path):
    step = [REFUND, ("refund_item", {"order_id": "O-1001", "item_id": "I-102", "reason": "x"})]

    def only_first(pending):
        return {p["id"]: {"approved": p["args"]["item_id"] == "I-101"} for p in pending}
    _, snap = run(scripted(step), tmp_path, approver=only_first)
    assert snap["refunded_items"] == ["I-101", "I-108"]


def test_tool_errors_go_back_to_model(tmp_path):
    res, _ = run(scripted([("cancel_order", {"order_id": "O-1004", "reason": "x"})]), tmp_path)
    assert "only processing" in res.reply


def test_endless_loop_is_cut_off(tmp_path):
    loop = ScriptedChatModel(script=lambda m: AIMessage("", tool_calls=[tool_call("get_order", {"order_id": "O-1001"}, len(m))]))
    p = tmp_path / "d.db"
    db.create(p)
    res = anyio.run(lambda: run_request(loop, "x", p, max_steps=8))
    assert res.hit_step_limit


def test_unannotated_tools_fail_closed():
    s = MCPServer("x")

    @s.tool()
    def mystery(x: int) -> int:
        """No annotations at all."""
        return x

    async def go():
        from mcp import Client
        async with Client(s) as c:
            return await MCPTools(c).load()
    tools = anyio.run(go)
    assert tools.tools["mystery"].needs_approval
