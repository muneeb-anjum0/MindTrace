from __future__ import annotations

from fastapi import FastAPI

from mindtrace.api.errors import install_error_handlers
from mindtrace.api.middleware import RequestProtectionMiddleware
from mindtrace.api.routes import router
from mindtrace.dashboard.web import install_dashboard


def create_app() -> FastAPI:
    application = FastAPI(
        title="MindTrace",
        version="0.1.0",
        docs_url="/api/v1/docs",
        openapi_url="/api/v1/openapi.json",
        redoc_url=None,
    )
    install_error_handlers(application)
    application.add_middleware(RequestProtectionMiddleware)
    application.include_router(router)
    install_dashboard(application)
    return application


app = create_app()
