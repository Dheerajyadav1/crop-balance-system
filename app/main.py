from contextlib import asynccontextmanager
import os

from fastapi import FastAPI
from app.routers.balance import router as balance_router, initialize_resources
from train_models import train_models_if_needed


@asynccontextmanager
async def lifespan(app):
    if os.environ.get("RENDER", "false").lower() != "true":
        train_models_if_needed()
    initialize_resources()
    yield


app = FastAPI(title="Crop Supply-Demand Balance API", lifespan=lifespan)
app.include_router(balance_router, tags=["Crop Balance"])


@app.get("/")
def root():
    return {"message": "Crop Supply-Demand Balance API running!"}


@app.api_route("/health", methods=["GET", "HEAD"])
def health_check():
    return {"status": "ok"}
