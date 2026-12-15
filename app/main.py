from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from app.routers import balance


@asynccontextmanager
async def lifespan(app):
    balance.initialize_resources()
    yield
    balance.engine.dispose()


app = FastAPI(title="Crop Supply-Demand Balance API", lifespan=lifespan)
app.include_router(balance.router, tags=["Crop Balance"])


@app.get("/")
def root():
    return {"message": "Crop Supply-Demand Balance API running!"}


@app.get("/health")
@app.head("/health", include_in_schema=False)
def health_check():
    return {"status": "ok"}


@app.get("/ready")
@app.head("/ready", include_in_schema=False)
def readiness_check():
    checks = balance.readiness()
    ready = all(checks.values())
    return JSONResponse(status_code=200 if ready else 503,
                        content={"status": "ready" if ready else "unavailable", "checks": checks})
