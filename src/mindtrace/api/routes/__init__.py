from fastapi import APIRouter

from mindtrace.api.routes.datasets import router as datasets_router
from mindtrace.api.routes.experiments import router as experiments_router
from mindtrace.api.routes.models import router as models_router
from mindtrace.api.routes.results import router as results_router
from mindtrace.api.routes.system import router as system_router
from mindtrace.api.routes.system import system_router as system_v1_router

router = APIRouter()
router.include_router(system_router)
versioned_router = APIRouter(prefix="/api/v1")
versioned_router.include_router(system_v1_router, tags=["system"])
versioned_router.include_router(models_router, prefix="/models", tags=["models"])
versioned_router.include_router(datasets_router, prefix="/datasets", tags=["datasets"])
versioned_router.include_router(experiments_router, prefix="/experiments", tags=["experiments"])
versioned_router.include_router(results_router, prefix="/experiments", tags=["results"])
router.include_router(versioned_router)
