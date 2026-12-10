"""
Tests for the FastAPI app. The model modules need TensorFlow, PyTorch, YOLO or
a Gemini key, so each test replaces the module an endpoint imports with a small
stub. What is tested is the app's own code: routes, pages, uploads and the
hand-off to the models.
"""
import re
import subprocess
import sys
import types
from pathlib import Path

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

import app as app_module
import uploads

ROOT = Path(__file__).resolve().parents[1]
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 32


def stub(monkeypatch, name, **attributes):
    module = types.ModuleType(name)

    for key, value in attributes.items():
        setattr(module, key, value)

    monkeypatch.setitem(sys.modules, name, module)

    return module


@pytest.fixture
def client(tmp_path, monkeypatch):
    # Uploads go to a temporary folder, not into the repository.
    monkeypatch.setattr(app_module, "UPLOAD_PATH", tmp_path / "uploads")

    return TestClient(app_module.app)


def api_routes():
    return [r for r in app_module.app.routes if isinstance(r, APIRoute)]


# ---- routes and pages -------------------------------------------------------

def test_no_route_is_defined_twice():
    pairs = [(method, r.path) for r in api_routes() for method in r.methods]

    assert len(pairs) == len(set(pairs))


def test_no_two_routes_share_a_function_name():
    names = [r.endpoint.__name__ for r in api_routes()]

    assert len(names) == len(set(names))


def page_routes():
    return {r.path for r in api_routes() if "GET" in r.methods}


def post_routes():
    return {r.path for r in api_routes() if "POST" in r.methods}


def test_every_page_renders(client):
    for path in sorted(page_routes() - {"/openapi.json", "/docs", "/redoc"}):
        assert client.get(path).status_code == 200, path


def test_every_template_is_served_by_a_route():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    used = set(re.findall(r'"([A-Za-z_]+\.html)"', source))
    present = {p.name for p in (ROOT / "templates").glob("*.html")}

    assert present == used


def test_every_endpoint_a_template_calls_exists():
    for template in (ROOT / "templates").glob("*.html"):
        for endpoint in re.findall(r'ENDPOINT\s*=\s*"(/[^"]+)"', template.read_text(encoding="utf-8")):
            assert endpoint in post_routes(), f"{template.name} calls {endpoint}"


def test_every_link_on_the_home_page_is_a_page():
    html = (ROOT / "templates" / "index.html").read_text(encoding="utf-8")

    for href in re.findall(r'class="model-btn" href="([^"]+)"', html):
        assert "/" + href.lstrip("/") in page_routes(), href


def test_app_starts_without_api_keys_or_model_libraries():
    code = (
        "import sys, app;"
        "bad = [m for m in ('tensorflow','torch','transformers','ultralytics',"
        "'LangChain.agent.src.tool_agent') if m in sys.modules];"
        "assert not bad, bad"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={"PATH": "", "PYTHONPATH": str(ROOT)},
    )

    assert result.returncode == 0, result.stderr


# ---- uploads ----------------------------------------------------------------

def upload(client, filename, content_type="image/png", data=PNG, path="/predict-cnn"):
    return client.post(path, files={"image": (filename, data, content_type)})


@pytest.mark.parametrize("hostile_name", [
    "../../evil.png",
    "../evil.png",
    "/tmp/evil_absolute.png",
    "..\\..\\evil_windows.png",
    "a/b/c/evil.png",
    "",
])
def test_upload_names_cannot_escape_the_upload_folder(client, tmp_path, monkeypatch, hostile_name):
    seen = []
    stub(monkeypatch, "deep_learning.script", predict_cnn=lambda path: seen.append(path) or "ok")

    response = upload(client, hostile_name)

    # Some clients drop an empty name; either answer is fine, a write outside is not.
    assert response.status_code in (200, 422)

    uploads_dir = tmp_path / "uploads"
    written = [p for p in tmp_path.rglob("*") if p.is_file()]

    assert all(uploads_dir in p.parents for p in written), written
    assert not Path("/tmp/evil_absolute.png").exists()

    for path in seen:
        assert Path(path).parent == uploads_dir


def test_two_uploads_with_the_same_name_do_not_overwrite_each_other(client, tmp_path, monkeypatch):
    stub(monkeypatch, "deep_learning.script", predict_cnn=lambda path: "ok")

    upload(client, "shirt.png", data=PNG + b"1")
    upload(client, "shirt.png", data=PNG + b"2")

    assert len(list((tmp_path / "uploads").iterdir())) == 2


def test_wrong_file_type_is_rejected_with_the_old_error_shape(client, monkeypatch):
    stub(monkeypatch, "deep_learning.script", predict_cnn=lambda path: "ok")

    response = upload(client, "notes.txt", content_type="text/plain", data=b"hello")

    assert response.status_code == 400
    assert response.json()["status"] == "error"


def test_oversized_upload_is_rejected(client, monkeypatch):
    stub(monkeypatch, "deep_learning.script", predict_cnn=lambda path: "ok")
    monkeypatch.setattr(uploads, "MAX_UPLOAD_BYTES", 100)

    assert upload(client, "big.png", data=PNG + b"0" * 500).status_code == 413


def test_transfer_and_detection_use_the_same_safe_upload(client, tmp_path, monkeypatch):
    seen = []
    stub(monkeypatch, "deep_learning.script", predict_tl=lambda path: seen.append(path) or "ok")

    class FakeDetector:
        def __init__(self, model_path):
            pass

        def detect_objects(self, path, save_dir, images_dir):
            seen.append(path)
            return None, {"image_name": "x", "total_objects": 0, "object_counts": {}}, "out/x.jpg", "x.json"

    stub(monkeypatch, "mainproj.src.detector", FashionDetector=FakeDetector)

    assert upload(client, "../../t.png", path="/predict-transfer").status_code == 200
    assert upload(client, "../../d.png", path="/detect-object").status_code == 200

    assert len(seen) == 2
    assert all(Path(p).parent == tmp_path / "uploads" for p in seen)


def test_agent_upload_is_saved_safely_and_passed_to_the_agent(client, tmp_path, monkeypatch):
    questions = []
    stub(monkeypatch, "LangChain.agent.script", run_tool_agent=lambda q: questions.append(q) or "done")

    response = client.post(
        "/langchain-agent",
        data={"message": "what is this?"},
        files={"image": ("../../agent.png", PNG, "image/png")},
    )

    assert response.status_code == 200
    assert str(tmp_path / "uploads") in questions[0]
    assert ".." not in questions[0].split("Image path:")[1]


def test_safe_name_keeps_only_a_plain_file_name():
    for hostile in ["../../x.png", "/etc/passwd", "..\\..\\x.png", "a b;rm -rf.png", None, ""]:
        name = uploads.safe_name(hostile, ".png")

        assert re.fullmatch(r"[A-Za-z0-9_-]+_[0-9a-f]{12}\.png", name), name


# ---- endpoints hand off to the right model ----------------------------------

@pytest.mark.parametrize("method", ["arima", "sarima", "lstm"])
def test_each_forecast_route_uses_its_own_method(client, monkeypatch, method):
    calls = []
    stub(
        monkeypatch,
        "Forecaster.scripts",
        forecast_sales=lambda product, days, how: calls.append((product, days, how)) or {"ok": True},
    )

    response = client.post(f"/forecast-{method}", json={"product_id": "P001", "days": 7})

    assert response.json()["method"] == method
    assert calls == [("P001", 7, method)]


def test_sentiment_route_reports_the_model_it_really_uses(client, monkeypatch):
    stub(monkeypatch, "nlp_sentiment.distil_bert_test", predict=lambda text: "Positive")

    body = client.post("/sentiment-bert", json={"text": "great"}).json()

    assert body["sentiment"] == "Positive"
    assert "RoBERTa" in body["model"]
    assert client.post("/sentiment-bert", json={"text": "  "}).status_code == 400


def test_langgraph_chatbot_route(client, monkeypatch):
    stub(monkeypatch, "LANGRAPH.scripts", run_chatbot=lambda question: {"answer": f"re: {question}"})

    body = client.post("/chatbot-response", json={"question": "hi"}).json()

    assert body["answer"] == "re: hi"
    assert client.post("/chatbot-response", json={"question": " "}).status_code == 400
