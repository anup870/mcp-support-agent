"""Exercise the real ChatOpenAI code path against a fake OpenAI-compatible server (no network, no model)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import anyio
import pytest

from supportdesk import db
from supportdesk.agent.models import openai_compatible
from supportdesk.agent.runner import run_request


class FakeOpenAI(BaseHTTPRequestHandler):
    requests: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOpenAI.requests.append(body)
        has_tool_result = any(m["role"] == "tool" for m in body["messages"])
        if not has_tool_result:
            msg = {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "get_order", "arguments": json.dumps({"order_id": "O-1004"})}}]}
        else:
            tool_text = [m for m in body["messages"] if m["role"] == "tool"][-1]["content"]
            msg = {"role": "assistant", "content": "Tracking: " + json.loads(tool_text)["tracking"]}
        out = {"id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
               "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
               "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
        data = json.dumps(out).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture()
def fake_server():
    srv = HTTPServer(("127.0.0.1", 0), FakeOpenAI)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/v1"
    srv.shutdown()


def test_openai_compatible_tool_calling(fake_server, tmp_path):
    p = tmp_path / "d.db"
    db.create(p)
    llm = openai_compatible("fake-model", fake_server, "x")
    res = anyio.run(lambda: run_request(llm, "where is O-1004", p, customer_email="rahul.v@example.com"))
    assert res.reply == "Tracking: TRK-88213"
    first = FakeOpenAI.requests[0]
    assert {t["function"]["name"] for t in first["tools"]} >= {"refund_item", "get_order"}
    assert "30 days" in first["messages"][0]["content"]  # policy pulled from the MCP resource into the prompt
    assert res.tracer.tokens() == 30
