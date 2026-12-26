import os
import uuid

import anyio
import pytest
from mcp import Client

from supportdesk import auth, db
from supportdesk.server import build_server

# the fake OpenAI server in test_openai_path.py runs on localhost; never send that through a proxy
os.environ["NO_PROXY"] = ",".join(filter(None, [os.environ.get("NO_PROXY"), "127.0.0.1", "localhost"]))
os.environ["no_proxy"] = os.environ["NO_PROXY"]


class Desk:
    """An in-process MCP server plus the token-minting a host app and review service would do."""

    def __init__(self, path, seed: dict | None = None):
        self.path = path
        db.create(path, seed)
        self.keys = auth.Keys.generate()
        self.server = build_server(path, self.keys)

    def session(self, customer_id: str, **kw) -> str:
        return auth.issue_session(self.keys, customer_id, **kw)

    def approval(self, tool: str, args: dict, customer_id: str, key: str, **kw) -> str:
        return auth.issue_approval(self.keys, tool=tool, args=args, customer_id=customer_id, idempotency_key=key, **kw)

    @staticmethod
    def meta(session=None, key=None, approval=None) -> dict:
        m = {}
        if session:
            m[auth.SESSION_META] = session
        if key:
            m[auth.IDEMPOTENCY_META] = key
        if approval:
            m[auth.APPROVAL_META] = approval
        return m

    def call(self, name: str, args: dict | None = None, *, as_: str | None = None, key: str | None = None,
             approval: str | None = None, session: str | None = None):
        meta = self.meta(session or (self.session(as_) if as_ else None), key, approval)

        async def go():
            async with Client(self.server) as c:
                return await c.call_tool(name, args or {}, meta=meta)
        return anyio.run(go)

    def write(self, name: str, args: dict, as_: str, key: str | None = None):
        """A write the way the agent sends it after a human approved it."""
        key = key or f"test-{uuid.uuid4().hex}"
        return self.call(name, args, as_=as_, key=key, approval=self.approval(name, args, as_, key))

    def snapshot(self) -> dict:
        return db.snapshot(db.connect(self.path))

    def rows(self, sql: str) -> list[dict]:
        return [dict(r) for r in db.connect(self.path).execute(sql)]


@pytest.fixture()
def desk(tmp_path):
    return Desk(tmp_path / "desk.db")


@pytest.fixture()
def holdout_desk(tmp_path):
    """The held-out store data, which has orders exactly at the limits (day 30, day 31, exactly 20000)."""
    import json
    from pathlib import Path
    seed = json.loads((Path(__file__).parent.parent / "evals" / "holdout.json").read_text())["seed"]
    return Desk(tmp_path / "holdout.db", seed)
