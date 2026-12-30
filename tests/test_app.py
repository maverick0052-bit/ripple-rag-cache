import pytest
from ripple import llm


@pytest.fixture
def client(tmp_path, monkeypatch):
    pytest.importorskip("httpx")
    if not (llm.ROOT / "model/onnx/model.onnx").exists():
        pytest.skip("the embedding model is not downloaded")
    monkeypatch.setenv("RIPPLE_DB", str(tmp_path / "t.db"))
    import importlib
    from fastapi.testclient import TestClient
    from ripple import app
    importlib.reload(app)  # reads RIPPLE_DB
    def limited(*a): raise llm.LimitReached(800)
    app.ripple.chat = limited
    return TestClient(app.app)


def test_input_is_checked_and_a_model_limit_gives_503(client):
    assert client.post("/ask", json={"question": "  a "}).status_code == 422
    assert client.put("/documents", json={"documents": {"a.md": "# Cookies\n\n" + "Use set_cookie on it. " * 5}}).json()["saved"] == 0
    r = client.post("/ask", json={"question": "How to set a cookie?"})
    assert r.status_code == 503 and r.headers["retry-after"] == "800"
    assert client.get("/stats").json()["pages"] == 1
    assert "Ripple" in client.get("/").text
