import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.vision.isl_adapter import IslAdapter

@pytest.fixture
def client(tmp_path):
    with TestClient(app) as c:
        c.app.state.isl = IslAdapter(tmp_path)  # empty folder = model files missing
        c.app.state.isl.load()
        yield c

def fake_map(text):  # imitates Member 2's map_text_to_isl output shape
    return {"mapping": [{"word": "mother", "sign_available": True, "asset": "father.mp4", "fallback": None},
                        {"word": "doctor", "sign_available": True, "asset": "doctor.mp4", "fallback": None}], "emergency": True, "matched_emergency_word": "doctor"}

def test_health_reports_missing_model_honestly(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and r["capabilities"]["sign_predict"] is False and r["capabilities"]["audio"] is False
    assert "isl" in r["unavailable_reasons"]

def test_predict_is_503_without_model(client):
    r = client.post("/api/sign/predict", json={"frames": ["AAAA"], "timestamp": 1.0})
    assert r.status_code == 503 and r.json()["error"]["code"] == "model_unavailable"

def test_predict_validates_input(client):
    assert client.post("/api/sign/predict", json={"frames": []}).status_code == 422

def test_reverse_503_without_mapping(client):
    assert client.post("/api/sign/reverse", json={"text": "hello"}).status_code == 503

def test_reverse_blocks_wrong_synonym_and_renames_emergency(client):
    client.app.state.isl = IslAdapter(".", map_fn=fake_map)
    r = client.post("/api/sign/reverse", json={"text": "my mother saw a doctor"}).json()
    mother, doctor = r["mapping"]
    assert mother["sign_available"] is False and mother["asset"] is None and mother["fallback"] == "fingerspell"
    assert doctor["asset"] == "doctor.mp4"
    assert r["emergency_suggested"] is True and r["matched_emergency_word"] == "doctor" and "emergency" not in r

def test_planned_endpoints_say_not_implemented(client):
    r = client.post("/api/tts/speak", json={})
    assert r.status_code == 501 and r.json()["error"]["code"] == "not_implemented"

def test_websocket_flow(client):
    with client.websocket_connect("/ws/session") as ws:
        ready = ws.receive_json(); assert ready["type"] == "ready" and ready["capabilities"]["sign_predict"] is False
        ws.send_json({"type": "ping"}); assert ws.receive_json()["type"] == "pong"
        ws.send_text("not json"); assert ws.receive_json()["code"] == "bad_json"
        ws.send_json({"type": "dance"}); assert ws.receive_json()["code"] == "unknown_type"

def test_websocket_rejects_foreign_origin(client):
    with pytest.raises(Exception):
        with client.websocket_connect("/ws/session", headers={"origin": "http://evil.example"}):
            pass
