from fastapi import FastAPI
from app.routers.balance import router as balance_router
from train_models import train_models_if_needed  # ✅ Correct import (no parentheses)
import os

# 🚀 Run model training (only if needed) when not on Render
if os.environ.get("RENDER", "false").lower() != "true":
    print("🧠 Local environment detected — checking for missing models.")
    train_models_if_needed()
else:
    print("🟢 Running on Render — skipping model training.")

# 🌾 Initialize the FastAPI app
app = FastAPI(title="🌾 Crop Supply-Demand Balance API")

# Mount all balance routes under "/predict"
app.include_router(balance_router, prefix="", tags=["Crop Balance"])

@app.get("/")
def root():
    return {"message": "🌾 Crop Supply-Demand Balance API running!"}

# ✅ Health check that supports both GET and HEAD
@app.api_route("/health", methods=["GET", "HEAD"])
def health_check():
    return {"status": "ok"}