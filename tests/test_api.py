from fastapi.testclient import TestClient

import app as api_module
from common import FEATURES, MODEL_VERSION


VALID_PAYLOAD = {
    "latitude": 52.3702,
    "longitude": 4.8952,
    "accommodates": 2,
    "bathrooms": 1.0,
    "bedrooms": 1.0,
    "beds": 1.0,
    "minimum_nights": 2.0,
    "neighbourhood_cleansed": "Center",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt",
}


def test_health_ready_and_model_endpoints(monkeypatch, saved_model_path):
    monkeypatch.setattr(api_module, "MODEL_PATH", saved_model_path)

    with TestClient(api_module.app) as client:
        health_response = client.get("/health")
        assert health_response.status_code == 200
        assert health_response.json() == {"status": "ok", "model_loaded": True}

        ready_response = client.get("/ready")
        assert ready_response.status_code == 200
        assert ready_response.json() == {"status": "ready"}

        model_response = client.get("/model")
        assert model_response.status_code == 200
        assert model_response.json() == {"version": MODEL_VERSION, "features": FEATURES}


def test_predict_valid_and_nullable_bedrooms(monkeypatch, saved_model_path):
    monkeypatch.setattr(api_module, "MODEL_PATH", saved_model_path)

    with TestClient(api_module.app) as client:
        response = client.post("/predict", json=VALID_PAYLOAD)
        assert response.status_code == 200
        body = response.json()
        assert isinstance(body["predicted_price"], float)
        assert body["predicted_price"] > 0
        assert body["model_version"] == MODEL_VERSION

        nullable_payload = {**VALID_PAYLOAD, "bedrooms": None}
        nullable_response = client.post("/predict", json=nullable_payload)
        assert nullable_response.status_code == 200
        nullable_body = nullable_response.json()
        assert isinstance(nullable_body["predicted_price"], float)
        assert nullable_body["predicted_price"] > 0
        assert nullable_body["model_version"] == MODEL_VERSION


def test_predict_batch_returns_two_predictions(monkeypatch, saved_model_path):
    monkeypatch.setattr(api_module, "MODEL_PATH", saved_model_path)
    second_row = {
        **VALID_PAYLOAD,
        "accommodates": 4,
        "bedrooms": 2.0,
        "neighbourhood_cleansed": "North",
    }

    with TestClient(api_module.app) as client:
        response = client.post("/predict-batch", json={"rows": [VALID_PAYLOAD, second_row]})
        assert response.status_code == 200
        body = response.json()
        assert body["count"] == 2
        assert len(body["predictions"]) == 2
        assert all(isinstance(value, float) and value > 0 for value in body["predictions"])
        assert body["model_version"] == MODEL_VERSION


def test_predict_rejects_extra_and_invalid_fields(monkeypatch, saved_model_path):
    monkeypatch.setattr(api_module, "MODEL_PATH", saved_model_path)

    with TestClient(api_module.app) as client:
        extra_response = client.post("/predict", json={**VALID_PAYLOAD, "unexpected_field": 123})
        assert extra_response.status_code == 422

        invalid_response = client.post("/predict", json={**VALID_PAYLOAD, "accommodates": 0})
        assert invalid_response.status_code == 422
