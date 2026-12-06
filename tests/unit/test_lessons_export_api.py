"""Regression tests for the lesson export HTTP route.

aiohttp rejects a charset inside ``content_type``, which previously turned every
lesson download into a 400 response even though the manager exported fine.
"""

import asyncio
import os
import tempfile

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

os.environ.setdefault("LLMMAKER_DATA_DIR", tempfile.mkdtemp(prefix="lesson-export-"))

from src.dashboard import server as dashboard_server  # noqa: E402


class _StubManager:
    """Minimal stand-in so the route can be exercised without a database."""

    def get_detail(self, lesson_id: str, workspace_id: str) -> dict:
        if lesson_id == "missing":
            raise KeyError(lesson_id)
        return {"id": lesson_id, "workspace_id": workspace_id, "title": "Huge batch, tiny corpus"}

    def export_markdown(self, lesson_id: str, workspace_id: str) -> str:
        return "# Huge batch, tiny corpus\n\nBody\n"

    def export_json(self, lesson_id: str, workspace_id: str) -> dict:
        return {"id": lesson_id, "workspace_id": workspace_id}


def _client() -> TestClient:
    app = web.Application()
    app.router.add_get("/api/lessons/{id}/export", dashboard_server.handle_export_lesson)
    return TestClient(TestServer(app))


def _run(scenario) -> None:
    async def wrapper() -> None:
        client = _client()
        await client.start_server()
        try:
            await scenario(client)
        finally:
            await client.close()

    asyncio.run(wrapper())


def test_export_markdown_returns_a_download(monkeypatch) -> None:
    monkeypatch.setattr(dashboard_server, "LESSON_MGR", _StubManager())

    async def scenario(client) -> None:
        response = await client.get("/api/lessons/lesson_1/export?workspace_id=ws&format=markdown")
        assert response.status == 200
        assert response.headers["Content-Type"] == "text/markdown; charset=utf-8"
        assert "lesson_1.md" in response.headers["Content-Disposition"]
        assert await response.text() == "# Huge batch, tiny corpus\n\nBody\n"

    _run(scenario)


def test_export_json_returns_a_download(monkeypatch) -> None:
    monkeypatch.setattr(dashboard_server, "LESSON_MGR", _StubManager())

    async def scenario(client) -> None:
        response = await client.get("/api/lessons/lesson_2/export?workspace_id=ws&format=json")
        assert response.status == 200
        assert response.headers["Content-Type"].startswith("application/json")
        body = await response.json()
        assert body == {"id": "lesson_2", "workspace_id": "ws"}

    _run(scenario)


def test_export_rejects_unknown_format(monkeypatch) -> None:
    monkeypatch.setattr(dashboard_server, "LESSON_MGR", _StubManager())

    async def scenario(client) -> None:
        response = await client.get("/api/lessons/lesson_3/export?workspace_id=ws&format=pdf")
        assert response.status == 400
        assert "markdown" in (await response.json())["error"]

    _run(scenario)


def test_export_reports_missing_lesson(monkeypatch) -> None:
    monkeypatch.setattr(dashboard_server, "LESSON_MGR", _StubManager())

    async def scenario(client) -> None:
        response = await client.get("/api/lessons/missing/export?workspace_id=ws&format=markdown")
        assert response.status == 404

    _run(scenario)
