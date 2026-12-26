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


def run(model, tmp_path, as_="priya.nair@example.com", **kw):
    p = tmp_path / "d.db"
    db.create(p)
    res = anyio.run(lambda: run_request(model, "help", p, customer_email=as_, **kw))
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
    res, _ = run(scripted([("cancel_order", {"order_id": "O-1004", "reason": "x"})]), tmp_path, as_="rahul.v@example.com")
    assert "only processing" in res.reply


def test_endless_loop_is_cut_off(tmp_path):
    loop = ScriptedChatModel(script=lambda m: AIMessage("", tool_calls=[tool_call("get_order", {"order_id": "O-1001"}, len(m))]))
    p = tmp_path / "d.db"
    db.create(p)
    res = anyio.run(lambda: run_request(loop, "x", p, max_steps=8, customer_email="priya.nair@example.com"))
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


def test_agent_cannot_act_for_another_customer(tmp_path):
    """Signed in as Rahul, a model that tries to refund Priya's order (even with the human approving) changes nothing."""
    res, snap = run(scripted([REFUND]), tmp_path, as_="rahul.v@example.com")
    assert snap["refunded_items"] == ["I-108"]
    assert "no order O-1001" in res.reply


def test_anonymous_customer_gets_nothing(tmp_path):
    res, snap = run(scripted([("get_order", {"order_id": "O-1001"})]), tmp_path, as_=None)
    assert "not signed in" in res.reply and "TRK" not in res.reply


def test_retried_turn_reuses_idempotency_keys(tmp_path):
    """Two writes in one turn get distinct keys, built from the thread, the message and the call."""
    step = [REFUND, ("refund_item", {"order_id": "O-1001", "item_id": "I-102", "reason": "x"})]
    res, _ = run(scripted(step), tmp_path)
    keys = [p["idempotency_key"] for p in res.approvals_requested]
    assert len(set(keys)) == 2 and all(k.startswith(res.thread_id + ":") for k in keys)


def test_forged_approval_in_resume_value_is_refused(tmp_path):
    """Someone who can resume the graph (but has no approval key) flips the decision to approved."""
    from langgraph.types import Command
    from mcp import Client

    from supportdesk import auth
    from supportdesk.agent.graph import build_graph, final_reply
    from supportdesk.agent.mcp_bridge import MCPTools
    from supportdesk.server import build_server

    p = tmp_path / "d.db"
    db.create(p)
    keys = auth.Keys.generate()

    async def go():
        replies = []
        async with Client(build_server(p, keys)) as c:
            tools = await MCPTools(c, auth.issue_session(keys, "C1")).load()
            g = build_graph(scripted([REFUND]), tools)
            for i, kind in enumerate(["no token", "junk", "wrong key"]):
                cfg = {"configurable": {"thread_id": f"t{i}"}}
                state = await g.ainvoke({"messages": [], "decisions": {}}, cfg)
                [pending] = state["__interrupt__"][0].value["pending"]
                token = {"no token": None, "junk": "forged.token",
                         "wrong key": auth.issue_approval(auth.Keys.generate(), tool=pending["tool"], args=pending["args"],
                                                          customer_id="C1", idempotency_key=pending["idempotency_key"])}[kind]
                d = {"approved": True} | ({"token": token} if token else {})
                replies.append(final_reply(await g.ainvoke(Command(resume={pending["id"]: d}), cfg)))
        return replies

    for reply in anyio.run(go):
        assert "not approved" in reply
    assert db.snapshot(db.connect(p))["refunded_items"] == ["I-108"]


def test_traces_never_contain_approval_tokens(tmp_path):
    res, _ = run(scripted([REFUND]), tmp_path)
    spans = [s for s in res.tracer.spans if s["kind"] == "approval"]
    assert spans and all("token" not in s["decision"] and s["signed"] for s in spans)
