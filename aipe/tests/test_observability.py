import json
import logging
import sys

from fastapi.testclient import TestClient

from app.main import app
from app.observability import JsonFormatter


def test_request_id_is_returned_by_aipe():
    with TestClient(app) as client:
        response = client.get(
            "/api/v1/health",
            headers={"X-Request-ID": "req-aipe-observability"},
        )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == "req-aipe-observability"


def test_aipe_validation_errors_are_structured_and_correlated():
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/translate",
            headers={"X-Request-ID": "req-aipe-validation"},
            json={},
        )

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "validation_failed"
    assert response.json()["detail"]["request_id"] == "req-aipe-validation"


def test_aipe_json_logs_do_not_include_exception_messages_or_secrets():
    try:
        raise RuntimeError("customer translation must not be logged")
    except RuntimeError:
        exc_info = sys.exc_info()

    record = logging.LogRecord(
        name="test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg="provider failed error=%s token=secret-token",
        args=(exc_info[1],),
        exc_info=exc_info,
    )
    payload = json.loads(
        JsonFormatter(service="aipe", environment="test", version="1").format(record)
    )

    rendered = json.dumps(payload)
    assert "customer translation" not in rendered
    assert "secret-token" not in rendered
    assert payload["exception_type"] == "RuntimeError"
