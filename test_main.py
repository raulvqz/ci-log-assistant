import pytest
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


@pytest.mark.parametrize(
    ("message", "expected_category"),
    [
        ("AccessDenied: s3:PutObject", "aws_access_denied"),
        ("manifest unknown: tag v2", "container_image_not_found"),
        ("context deadline exceeded", "timeout"),
        ("Build completed successfully", "unknown"),
        ("No space left on device", "disk_full"),
    ],
)
def test_diagnose(message, expected_category):
    response = client.post(
        "/diagnosticar",
        json={"log": f"Starting pipeline\n{message}"},
    )

    assert response.status_code == 200
    result = response.json()
    assert result["category"] == expected_category

    if expected_category == "unknown":
        assert result["evidence"] is None
        assert result["line_number"] is None
    else:
        assert result["evidence"] == message
        assert result["line_number"] == 2

def test_diagnose_rejects_empty_log():
    response = client.post("/diagnosticar", json={"log": ""})

    assert response.status_code == 422