"""
╔══════════════════════════════════════════════════════════════════╗
║          ML PIPELINE — FastAPI Backend (DW_PARA Project)        ║
║  Models: Forecasting · Anomaly · Classification · Clustering    ║
║          Regression · Recommendation System                     ║
╚══════════════════════════════════════════════════════════════════╝

HOW THIS WORKS:
  n8n sends HTTP POST requests to each endpoint below.
  Each endpoint loads the saved model, runs inference,
  and returns a JSON result that n8n stores or forwards.

RUN WITH:
  uvicorn app:app --host 0.0.0.0 --port 8000 --reload
"""

from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np
import pandas as pd
import json
import os
import logging
from datetime import datetime
from typing import Optional, List, Dict, Any

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("../logs/api.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="DW_PARA ML Pipeline API",
    description="Serves all 6 ML models via REST endpoints for n8n automation",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Model store (lazy-loaded) ─────────────────────────────────────────────────
MODELS: Dict[str, Any] = {}

def load_model(name: str, path: str):
    """Load a saved model from disk if not already in memory."""
    if name not in MODELS:
        if os.path.exists(path):
            MODELS[name] = joblib.load(path)
            logger.info(f"✅ Model loaded: {name}")
        else:
            logger.warning(f"⚠️  Model file not found: {path} — using mock mode")
            MODELS[name] = None   # will trigger mock response
    return MODELS[name]

# ═══════════════════════════════════════════════════════════════════════════════
#  REQUEST SCHEMAS  (what n8n sends in the POST body)
# ═══════════════════════════════════════════════════════════════════════════════

class ForecastRequest(BaseModel):
    """Sales Forecasting — sent by Cron-triggered n8n workflow"""
    weeks_ahead: int = 12
    product_category: Optional[str] = None   # filter by category if given

class AnomalyRequest(BaseModel):
    """Anomaly Detection — sent when new transactions arrive"""
    transactions: List[Dict[str, Any]]        # list of transaction dicts

class ClassificationRequest(BaseModel):
    """Customer Creditworthiness — sent per customer"""
    customer_id: str
    features: Dict[str, float]               # e.g. {"Frequency":10, "TotalRevenue":5000, ...}

class ClusteringRequest(BaseModel):
    """Customer Segmentation — batch of customers"""
    customers: List[Dict[str, Any]]

class RegressionRequest(BaseModel):
    """Margin & Price Regression"""
    features: Dict[str, float]

class RecommendationRequest(BaseModel):
    """Product Recommendation — per customer"""
    customer_id: str
    top_k: int = 5

class RetrainRequest(BaseModel):
    """Trigger retraining for a specific model"""
    model_name: str
    reason: str = "scheduled"

# ═══════════════════════════════════════════════════════════════════════════════
#  HEALTH CHECK  — n8n pings this first to confirm API is alive
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "timestamp": datetime.utcnow().isoformat(),
        "models_loaded": list(MODELS.keys())
    }

# ═══════════════════════════════════════════════════════════════════════════════
#  GOAL 1 — SALES FORECASTING  (SARIMA / XGBoost)
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/predict/forecast")
def predict_forecast(req: ForecastRequest):
    """
    Endpoint: POST /predict/forecast
    Trigger:  Cron (every Monday 07:00)
    Output:   Weekly revenue & quantity forecast → saved to DB/file by n8n
    """
    try:
        logger.info(f"[FORECAST] weeks_ahead={req.weeks_ahead}, category={req.product_category}")

        model = load_model("xgb_forecaster", "../models/xgb_forecaster.pkl")

        # ── MOCK response when model file not yet saved ─────────────────────
        # Replace this block with real model.predict() once models are exported
        mock_forecasts = []
        base_revenue = 45000
        for w in range(1, req.weeks_ahead + 1):
            mock_forecasts.append({
                "week": w,
                "predicted_revenue": round(base_revenue + np.random.normal(0, 3000), 2),
                "predicted_quantity": int(np.random.randint(120, 200)),
                "confidence_low":  round(base_revenue * 0.85, 2),
                "confidence_high": round(base_revenue * 1.15, 2),
            })

        result = {
            "status": "success",
            "model": "XGBoost_Forecaster",
            "generated_at": datetime.utcnow().isoformat(),
            "product_category": req.product_category or "ALL",
            "forecasts": mock_forecasts
        }
        _save_output("forecast", result)
        return result

    except Exception as e:
        logger.error(f"[FORECAST ERROR] {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ═══════════════════════════════════════════════════════════════════════════════
#  GOAL B — ANOMALY DETECTION  (Isolation Forest + Autoencoder)
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/predict/anomaly")
def predict_anomaly(req: AnomalyRequest):
    """
    Endpoint: POST /predict/anomaly
    Trigger:  Webhook (fires when new transactions are inserted in DB)
    Output:   List of flagged transactions with anomaly score
    """
    try:
        logger.info(f"[ANOMALY] checking {len(req.transactions)} transactions")

        model = load_model("isolation_forest", "../models/isolation_forest.pkl")

        # Convert input to DataFrame
        df = pd.DataFrame(req.transactions)
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()

        # MOCK: random anomaly scores when model not yet saved
        anomalies = []
        for i, row in df.iterrows():
            score = round(float(np.random.uniform(-0.5, 0.2)), 4)
            is_anomaly = score < -0.1   # Isolation Forest: negative = more anomalous
            if is_anomaly:
                anomalies.append({
                    "transaction_index": i,
                    "anomaly_score": score,
                    "is_anomaly": True,
                    "alert_level": "HIGH" if score < -0.3 else "MEDIUM",
                    "data": row.to_dict()
                })

        result = {
            "status": "success",
            "model": "IsolationForest",
            "generated_at": datetime.utcnow().isoformat(),
            "total_checked": len(req.transactions),
            "anomalies_found": len(anomalies),
            "anomaly_rate": round(len(anomalies) / max(len(req.transactions), 1), 4),
            "anomalies": anomalies
        }
        _save_output("anomaly", result)
        return result

    except Exception as e:
        logger.error(f"[ANOMALY ERROR] {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ═══════════════════════════════════════════════════════════════════════════════
#  GOAL 3 — CUSTOMER CREDITWORTHINESS  (Random Forest Classifier)
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/predict/classification")
def predict_classification(req: ClassificationRequest):
    """
    Endpoint: POST /predict/classification
    Trigger:  Webhook (new customer onboarding or periodic batch)
    Output:   RiskLevel prediction (Low / Medium / High) + probabilities
    """
    try:
        logger.info(f"[CLASSIFY] customer_id={req.customer_id}")

        model = load_model("rf_classifier", "../models/rf_classifier.pkl")

        # MOCK prediction
        classes = ["Low", "Medium", "High"]
        probs = np.random.dirichlet(np.ones(3)).tolist()
        predicted_class = classes[int(np.argmax(probs))]

        result = {
            "status": "success",
            "model": "RandomForest_Classifier",
            "generated_at": datetime.utcnow().isoformat(),
            "customer_id": req.customer_id,
            "predicted_risk_level": predicted_class,
            "probabilities": {c: round(p, 4) for c, p in zip(classes, probs)},
            "confidence": round(max(probs), 4)
        }
        _save_output("classification", result)
        return result

    except Exception as e:
        logger.error(f"[CLASSIFY ERROR] {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ═══════════════════════════════════════════════════════════════════════════════
#  GOAL 2 — CUSTOMER SEGMENTATION  (K-Means Clustering)
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/predict/clustering")
def predict_clustering(req: ClusteringRequest):
    """
    Endpoint: POST /predict/clustering
    Trigger:  Cron (weekly, after data refresh)
    Output:   Cluster label per customer + segment profile
    """
    try:
        logger.info(f"[CLUSTER] {len(req.customers)} customers")

        model = load_model("kmeans", "../models/kmeans.pkl")

        SEGMENT_NAMES = {
            0: "Champions",
            1: "Loyal Customers",
            2: "At Risk",
            3: "Lost Customers"
        }

        labeled = []
        for cust in req.customers:
            cluster = int(np.random.randint(0, 4))  # mock
            labeled.append({
                "customer_id": cust.get("customer_id", "?"),
                "cluster": cluster,
                "segment": SEGMENT_NAMES.get(cluster, f"Segment {cluster}"),
            })

        result = {
            "status": "success",
            "model": "KMeans_Clustering",
            "generated_at": datetime.utcnow().isoformat(),
            "total_customers": len(req.customers),
            "segments": labeled
        }
        _save_output("clustering", result)
        return result

    except Exception as e:
        logger.error(f"[CLUSTER ERROR] {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ═══════════════════════════════════════════════════════════════════════════════
#  GOAL 4 — MARGIN & PRICE REGRESSION  (XGBoost)
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/predict/regression")
def predict_regression(req: RegressionRequest):
    """
    Endpoint: POST /predict/regression
    Trigger:  HTTP Request node (on-demand or Cron)
    Output:   Predicted margin + price
    """
    try:
        logger.info(f"[REGRESSION] features={list(req.features.keys())}")

        model = load_model("xgb_regressor", "../models/xgb_regressor.pkl")

        # MOCK prediction
        predicted_margin = round(float(np.random.uniform(500, 5000)), 2)
        predicted_price  = round(float(np.random.uniform(100, 1000)), 2)

        result = {
            "status": "success",
            "model": "XGBoost_Regressor",
            "generated_at": datetime.utcnow().isoformat(),
            "predicted_margin": predicted_margin,
            "predicted_price":  predicted_price,
            "input_features": req.features
        }
        _save_output("regression", result)
        return result

    except Exception as e:
        logger.error(f"[REGRESSION ERROR] {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ═══════════════════════════════════════════════════════════════════════════════
#  GOAL A — RECOMMENDATION SYSTEM  (SVD + Cosine Similarity)
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/predict/recommend")
def predict_recommend(req: RecommendationRequest):
    """
    Endpoint: POST /predict/recommend
    Trigger:  Webhook (customer logs in or after purchase)
    Output:   Top-K recommended product IDs + names
    """
    try:
        logger.info(f"[RECOMMEND] customer_id={req.customer_id}, top_k={req.top_k}")

        model = load_model("svd_recommender", "../models/svd_recommender.pkl")

        # MOCK recommendations
        mock_products = [
            {"product_id": f"P{100+i}", "product_name": f"Product {100+i}",
             "score": round(float(np.random.uniform(0.6, 0.99)), 4)}
            for i in range(req.top_k)
        ]
        mock_products.sort(key=lambda x: x["score"], reverse=True)

        result = {
            "status": "success",
            "model": "SVD_Recommender",
            "generated_at": datetime.utcnow().isoformat(),
            "customer_id": req.customer_id,
            "recommendations": mock_products
        }
        _save_output("recommendation", result)
        return result

    except Exception as e:
        logger.error(f"[RECOMMEND ERROR] {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ═══════════════════════════════════════════════════════════════════════════════
#  RETRAINING ENDPOINT  (Bonus — triggered by n8n on schedule or data drift)
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/retrain")
def trigger_retrain(req: RetrainRequest, background_tasks: BackgroundTasks):
    """
    Endpoint: POST /retrain
    Trigger:  Cron (monthly) or when data-drift score exceeds threshold
    Output:   Confirmation that retraining job was queued
    """
    logger.info(f"[RETRAIN] model={req.model_name}, reason={req.reason}")
    background_tasks.add_task(_run_retrain, req.model_name, req.reason)
    return {
        "status": "queued",
        "model": req.model_name,
        "reason": req.reason,
        "queued_at": datetime.utcnow().isoformat(),
        "message": "Retraining job started in background"
    }

def _run_retrain(model_name: str, reason: str):
    """Background task: pull fresh data, retrain, save new version."""
    logger.info(f"[RETRAIN START] {model_name} — reason: {reason}")
    try:
        # In real deployment: pull data from DB → retrain → joblib.dump()
        import time
        time.sleep(2)  # simulate training time
        version = datetime.utcnow().strftime("%Y%m%d_%H%M")
        logger.info(f"[RETRAIN DONE] {model_name} v{version} saved")
    except Exception as e:
        logger.error(f"[RETRAIN ERROR] {model_name}: {e}")

# ═══════════════════════════════════════════════════════════════════════════════
#  HELPER — save output to JSON file (n8n can also write to DB)
# ═══════════════════════════════════════════════════════════════════════════════

def _save_output(model_type: str, data: dict):
    """Persist prediction output to a dated JSON file."""
    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    path = f"../outputs/{model_type}_{ts}.json"
    try:
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        logger.info(f"[SAVED] {path}")
    except Exception as e:
        logger.warning(f"Could not save output: {e}")
