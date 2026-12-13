from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from mindtrace.api.main import create_app
from mindtrace.dashboard.web import install_dashboard


def test_dashboard_routes_and_assets_use_same_origin(tmp_path: Path) -> None:
    (tmp_path / "assets").mkdir()
    (tmp_path / "index.html").write_text('<html><div id="root">React</div></html>')
    (tmp_path / "assets" / "ui.js").write_text("console.log('test')")
    application = FastAPI()
    install_dashboard(application, tmp_path)
    with TestClient(application, base_url="http://127.0.0.1") as client:
        for path in (
            "/",
            "/experiments",
            "/experiments/new",
            "/experiments/run-1",
            "/models",
            "/datasets",
            "/help",
        ):
            response = client.get(path)
            assert response.status_code == 200
            assert 'id="root"' in response.text
            assert response.headers["cache-control"] == "no-cache"
        assert client.get("/assets/ui.js").text == "console.log('test')"
        assert client.get("/assets/missing.js").status_code == 404
        assert client.get("/assets/%2e%2e/index.html").status_code == 404
        assert client.get("/unknown").status_code == 404
        assert client.get("/api/v1/unknown").status_code == 404


def test_missing_bundle_has_actionable_setup_error(tmp_path: Path) -> None:
    application = FastAPI()
    install_dashboard(application, tmp_path)
    with TestClient(application) as client:
        response = client.get("/")
        assert response.status_code == 503
        assert "npm run build --prefix frontend" in response.text


def test_spa_fallback_does_not_mask_api_and_host_protection() -> None:
    with TestClient(create_app(), base_url="http://127.0.0.1") as client:
        assert client.get("/health/live").json()["application"] == "alive"
        response = client.get("/api/v1/nonexistent")
        assert response.status_code == 404
        assert "text/html" not in response.headers["content-type"]
        assert client.get("/", headers={"host": "attacker.example"}).status_code == 403
        assert (
            client.post(
                "/api/v1/experiments", headers={"origin": "https://attacker.example"}, json={}
            ).status_code
            == 403
        )
