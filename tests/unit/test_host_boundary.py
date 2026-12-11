from fastapi.testclient import TestClient

from mindtrace.api.main import create_app


def test_host_validation_covers_reads_and_writes() -> None:
    with TestClient(create_app(), base_url="http://127.0.0.1") as client:
        for host in (
            "attacker.example",
            "localhost.attacker.example",
            "127.0.0.1:bad",
            "user@localhost",
        ):
            for method in ("GET", "POST"):
                response = client.request(method, "/health/live", headers={"Host": host})
                assert response.status_code == 403
                assert response.json()["error"]["code"] == "invalid_host"
        assert client.get("/health/live", headers={"Host": "localhost"}).status_code == 200
        assert client.get("/health/live", headers={"Host": "[::1]:8000"}).status_code == 200
