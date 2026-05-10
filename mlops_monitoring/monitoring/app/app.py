"""
app.py — FastAPI ML Serving API with Prometheus Monitoring
==========================================================
Exposes /metrics endpoint for Prometheus scraping.
Tracks: requests, latency, errors, model confidence, drift signals.

Start with:
    uvicorn app:app --host 0.0.0.0 --port 8000 --reload
"""

import os
import time
import random
import logging
import numpy as np
import pandas as pd
import joblib
from datetime import datetime
from typing import Optional, List, Dict, Any

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── Prometheus client ─────────────────────────────────────────────────────────
from prometheus_client import (
    Counter, Histogram, Gauge, Summary,
    generate_latest, CONTENT_TYPE_LATEST,
    CollectorRegistry, multiprocess
)

# ── Logging ───────────────────────────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/api.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# ══════════════════════════════════════════════════════════════════════════════
#  PROMETHEUS METRICS DEFINITIONS
# ══════════════════════════════════════════════════════════════════════════════

# ── Traffic metrics ───────────────────────────────────────────────────────────
REQUEST_COUNT = Counter(
    "api_requests_total",
    "Total number of API requests",
    ["method", "endpoint", "status_code"]
)

REQUEST_LATENCY = Histogram(
    "api_request_duration_seconds",
    "API request latency in seconds",
    ["endpoint"],
    buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0]
)

ACTIVE_REQUESTS = Gauge(
    "api_active_requests",
    "Number of currently active requests"
)

# ── Model performance metrics ─────────────────────────────────────────────────
MODEL_PREDICTION_COUNT = Counter(
    "model_predictions_total",
    "Total predictions made per model",
    ["model_name"]
)

MODEL_CONFIDENCE = Gauge(
    "model_prediction_confidence",
    "Average prediction confidence score (0-1)",
    ["model_name"]
)

MODEL_ACCURACY = Gauge(
    "model_accuracy_vs_baseline",
    "Model accuracy compared to baseline (ratio)",
    ["model_name"]
)

MODEL_LATENCY = Histogram(
    "model_inference_duration_seconds",
    "Model inference time in seconds",
    ["model_name"],
    buckets=[0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0]
)

# ── Error metrics ─────────────────────────────────────────────────────────────
ERROR_COUNT = Counter(
    "api_errors_total",
    "Total number of API errors",
    ["endpoint", "error_type"]
)

MODEL_ERROR_COUNT = Counter(
    "model_errors_total",
    "Total model inference errors",
    ["model_name"]
)

# ── Data health metrics ───────────────────────────────────────────────────────
DATA_MISSING_VALUES = Gauge(
    "data_missing_values_ratio",
    "Ratio of missing values in incoming data",
    ["model_name"]
)

DATA_FRESHNESS = Gauge(
    "data_freshness_seconds",
    "Seconds since last data was received",
    ["model_name"]
)

INPUT_FEATURE_DRIFT = Gauge(
    "input_feature_drift_score",
    "Statistical drift score for input features (0=no drift, 1=max drift)",
    ["model_name", "feature"]
)

# ── Drift & degradation metrics ───────────────────────────────────────────────
DRIFT_DETECTED = Gauge(
    "drift_detected",
    "1 if drift is currently detected, 0 otherwise",
    ["model_name"]
)

ACCURACY_DROP = Gauge(
    "accuracy_drop_ratio",
    "Accuracy drop from baseline (positive = degradation)",
    ["model_name"]
)

RETRAINING_TRIGGERS = Counter(
    "retraining_triggers_total",
    "Number of times retraining was triggered",
    ["model_name", "reason"]
)

# ── System metrics ────────────────────────────────────────────────────────────
ANOMALIES_DETECTED = Counter(
    "anomalies_detected_total",
    "Total anomalies flagged by anomaly detection model"
)

# ── Baseline values (ground truth for comparison) ────────────────────────────
BASELINES = {
    "rf_classifier":    {"accuracy": 0.85, "confidence": 0.78, "latency_p99": 0.05},
    "xgb_forecaster":   {"accuracy": 0.80, "confidence": 0.75, "latency_p99": 0.10},
    "kmeans":           {"accuracy": 0.90, "confidence": 0.85, "latency_p99": 0.03},
    "isolation_forest": {"accuracy": 0.95, "confidence": 0.90, "latency_p99": 0.02},
    "xgb_regressor":    {"accuracy": 0.78, "confidence": 0.72, "latency_p99": 0.08},
    "svd_recommender":  {"accuracy": 0.70, "confidence": 0.65, "latency_p99": 0.04},
}

# Initialize baseline gauges
for model, vals in BASELINES.items():
    MODEL_ACCURACY.labels(model_name=model).set(1.0)  # 1.0 = at baseline
    MODEL_CONFIDENCE.labels(model_name=model).set(vals["confidence"])
    DRIFT_DETECTED.labels(model_name=model).set(0)
    ACCURACY_DROP.labels(model_name=model).set(0)

# ── Reference distributions for drift detection ───────────────────────────────
REFERENCE_DISTRIBUTIONS = {
    "rf_classifier": {
        "Frequency":     {"mean": 10.0, "std": 3.0},
        "TotalRevenue":  {"mean": 5000.0, "std": 1500.0},
        "AvgBasket":     {"mean": 500.0, "std": 100.0},
        "Recency":       {"mean": 30.0, "std": 15.0},
    },
    "isolation_forest": {
        "DocumentTotalTtc": {"mean": 1000.0, "std": 200.0},
        "ItemQuantity":     {"mean": 10.0, "std": 5.0},
    }
}

# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="DW_PARA ML Pipeline API",
    description="MLOps API with Prometheus monitoring for 6 ML models",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Lazy model cache ──────────────────────────────────────────────────────────
MODELS: Dict[str, Any] = {}
MODELS_DIR = os.environ.get("MODELS_DIR", "models")
LAST_REQUEST_TIME: Dict[str, float] = {}


def load_model(name: str) -> Any:
    if name not in MODELS:
        path = os.path.join(MODELS_DIR, f"{name}.pkl")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model file not found: {path}")
        MODELS[name] = joblib.load(path)
        logger.info(f"✅ Loaded model: {name}")
    return MODELS[name]


# ══════════════════════════════════════════════════════════════════════════════
#  MIDDLEWARE — automatic request tracking
# ══════════════════════════════════════════════════════════════════════════════

@app.middleware("http")
async def prometheus_middleware(request: Request, call_next):
    """Track every request automatically with Prometheus."""
    ACTIVE_REQUESTS.inc()
    start_time = time.time()
    endpoint = request.url.path

    try:
        response = await call_next(request)
        duration = time.time() - start_time

        REQUEST_COUNT.labels(
            method=request.method,
            endpoint=endpoint,
            status_code=response.status_code
        ).inc()

        REQUEST_LATENCY.labels(endpoint=endpoint).observe(duration)

        if response.status_code >= 400:
            ERROR_COUNT.labels(
                endpoint=endpoint,
                error_type=f"http_{response.status_code}"
            ).inc()
            logger.warning(f"[{endpoint}] HTTP {response.status_code} — {duration:.3f}s")

        return response

    except Exception as e:
        duration = time.time() - start_time
        ERROR_COUNT.labels(endpoint=endpoint, error_type="exception").inc()
        REQUEST_COUNT.labels(method=request.method, endpoint=endpoint, status_code=500).inc()
        logger.error(f"[{endpoint}] Exception: {e} — {duration:.3f}s")
        raise
    finally:
        ACTIVE_REQUESTS.dec()


# ══════════════════════════════════════════════════════════════════════════════
#  DRIFT DETECTION LOGIC
# ══════════════════════════════════════════════════════════════════════════════

def detect_drift(model_name: str, features: dict) -> float:
    """
    Simple PSI-like drift detection.
    Compares incoming feature values against reference distribution.
    Returns drift score 0-1. Threshold: 0.2 = drift detected.
    """
    if model_name not in REFERENCE_DISTRIBUTIONS:
        return 0.0

    ref = REFERENCE_DISTRIBUTIONS[model_name]
    drift_scores = []

    for feat, value in features.items():
        if feat in ref:
            mean = ref[feat]["mean"]
            std  = ref[feat]["std"]
            # Z-score normalized deviation
            z_score = abs(value - mean) / (std + 1e-9)
            # Normalize to 0-1 range (z > 3 = definite drift)
            drift = min(z_score / 3.0, 1.0)
            drift_scores.append(drift)

            INPUT_FEATURE_DRIFT.labels(
                model_name=model_name,
                feature=feat
            ).set(drift)

    avg_drift = float(np.mean(drift_scores)) if drift_scores else 0.0
    is_drift = avg_drift > 0.2

    DRIFT_DETECTED.labels(model_name=model_name).set(1 if is_drift else 0)

    if is_drift:
        logger.warning(
            f"[DRIFT] {model_name} — drift score={avg_drift:.4f} "
            f"exceeds threshold 0.2. Features: {list(features.keys())}"
        )
        # Check if retraining should be triggered
        if avg_drift > 0.5:
            RETRAINING_TRIGGERS.labels(model_name=model_name, reason="drift").inc()
            logger.warning(f"[RETRAIN] {model_name} — retraining triggered by severe drift")

    return avg_drift


def update_accuracy_metrics(model_name: str, confidence: float):
    """Update accuracy vs baseline and detect degradation."""
    baseline = BASELINES.get(model_name, {}).get("accuracy", 0.8)
    baseline_conf = BASELINES.get(model_name, {}).get("confidence", 0.75)

    # Simulated accuracy drop based on confidence degradation
    accuracy_ratio = confidence / baseline_conf if baseline_conf > 0 else 1.0
    MODEL_ACCURACY.labels(model_name=model_name).set(accuracy_ratio)

    drop = max(0, baseline_conf - confidence)
    ACCURACY_DROP.labels(model_name=model_name).set(drop)

    if drop > 0.05:  # > 5% drop triggers alert
        logger.warning(
            f"[DEGRADATION] {model_name} — confidence drop={drop:.4f} "
            f"exceeds 5% threshold. Baseline={baseline_conf:.3f}, Current={confidence:.3f}"
        )
        if drop > 0.10:
            RETRAINING_TRIGGERS.labels(model_name=model_name, reason="accuracy_drop").inc()


# ══════════════════════════════════════════════════════════════════════════════
#  REQUEST SCHEMAS
# ══════════════════════════════════════════════════════════════════════════════

class ForecastRequest(BaseModel):
    weeks_ahead: int = 12
    product_category: Optional[str] = None

class AnomalyRequest(BaseModel):
    transactions: List[Dict[str, Any]]

class ClassificationRequest(BaseModel):
    customer_id: str
    features: Dict[str, float]

class ClusteringRequest(BaseModel):
    customers: List[Dict[str, Any]]

class RegressionRequest(BaseModel):
    features: Dict[str, float]

class RecommendationRequest(BaseModel):
    customer_id: str
    top_k: int = 5

class PredictRequest(BaseModel):
    model_name: str
    payload: Dict[str, Any]

# ── Simulation scenario schema ────────────────────────────────────────────────
class SimulationRequest(BaseModel):
    scenario: str  # "high_traffic" | "api_errors" | "model_drift" | "data_issues"
    intensity: float = 1.0  # 0-1 scale


# ══════════════════════════════════════════════════════════════════════════════
#  CORE ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/health")
def health():
    return {
        "status": "ok",
        "timestamp": datetime.utcnow().isoformat(),
        "models_loaded": list(MODELS.keys()),
        "version": "2.0.0"
    }

@app.get("/metrics")
def metrics():
    """Prometheus scraping endpoint — returns all metrics in text format."""
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )

@app.get("/models")
def list_models():
    files = [f.replace(".pkl", "") for f in os.listdir(MODELS_DIR) if f.endswith(".pkl")]
    return {"available_models": files}

@app.get("/baselines")
def get_baselines():
    """Return current baseline values for all models."""
    return {"baselines": BASELINES}


# ══════════════════════════════════════════════════════════════════════════════
#  SIMULATION SCENARIOS ENDPOINT
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/simulate")
def simulate(req: SimulationRequest):
    """
    Simulate production incidents to test monitoring:
    - high_traffic: artificially inflates request metrics
    - api_errors:   generates error counters
    - model_drift:  injects drift signals
    - data_issues:  increases missing value ratios
    """
    scenario = req.scenario
    intensity = max(0.0, min(1.0, req.intensity))

    if scenario == "high_traffic":
        # Simulate burst of requests with high latency
        n_requests = int(100 * intensity)
        for _ in range(n_requests):
            # Add latency observations between 1-5s (high traffic degradation)
            latency = random.uniform(1.0, 5.0) * intensity
            REQUEST_LATENCY.labels(endpoint="/predict").observe(latency)
            REQUEST_COUNT.labels(method="POST", endpoint="/predict", status_code=200).inc()
        logger.warning(f"[SIMULATION] high_traffic — {n_requests} synthetic requests added")
        return {"scenario": "high_traffic", "requests_simulated": n_requests,
                "message": "High latency requests injected into Prometheus"}

    elif scenario == "api_errors":
        # Simulate error spike
        n_errors = int(50 * intensity)
        for _ in range(n_errors):
            error_type = random.choice(["http_500", "http_503", "timeout"])
            ERROR_COUNT.labels(endpoint="/predict", error_type=error_type).inc()
            REQUEST_COUNT.labels(method="POST", endpoint="/predict", status_code=500).inc()
        logger.error(f"[SIMULATION] api_errors — {n_errors} synthetic errors injected")
        return {"scenario": "api_errors", "errors_simulated": n_errors,
                "message": "Error spike injected into Prometheus"}

    elif scenario == "model_drift":
        # Inject drift signals for all models
        affected = []
        for model_name in BASELINES.keys():
            drift_score = 0.3 + (0.5 * intensity)  # 0.3 to 0.8
            DRIFT_DETECTED.labels(model_name=model_name).set(1)

            # Drop confidence
            base_conf = BASELINES[model_name]["confidence"]
            degraded_conf = base_conf * (1 - 0.3 * intensity)
            MODEL_CONFIDENCE.labels(model_name=model_name).set(degraded_conf)

            drop = base_conf - degraded_conf
            ACCURACY_DROP.labels(model_name=model_name).set(drop)

            if drop > 0.05:
                RETRAINING_TRIGGERS.labels(model_name=model_name, reason="drift_simulation").inc()

            affected.append(model_name)
            logger.warning(
                f"[SIMULATION] model_drift — {model_name} "
                f"drift={drift_score:.2f}, confidence drop={drop:.2f}"
            )
        return {"scenario": "model_drift", "models_affected": affected,
                "message": "Drift signals injected for all models"}

    elif scenario == "data_issues":
        # Inject missing value signals
        for model_name in BASELINES.keys():
            missing_ratio = 0.1 + (0.4 * intensity)
            DATA_MISSING_VALUES.labels(model_name=model_name).set(missing_ratio)
            logger.warning(
                f"[SIMULATION] data_issues — {model_name} "
                f"missing_ratio={missing_ratio:.2f}"
            )
        return {"scenario": "data_issues", "missing_ratio": 0.1 + 0.4 * intensity,
                "message": "Data quality issues injected for all models"}

    else:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown scenario. Choose: high_traffic, api_errors, model_drift, data_issues"
        )


# ══════════════════════════════════════════════════════════════════════════════
#  UNIFIED /predict ENDPOINT
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/predict")
def predict(req: PredictRequest):
    router = {
        "forecast":       _forecast,
        "anomaly":        _anomaly,
        "classification": _classification,
        "clustering":     _clustering,
        "regression":     _regression,
        "recommendation": _recommendation,
    }
    if req.model_name not in router:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown model_name '{req.model_name}'. Choose from: {list(router.keys())}"
        )
    try:
        return router[req.model_name](req.payload)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"[{req.model_name}] {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/forecast")
def predict_forecast(req: ForecastRequest):
    return _forecast(req.dict())

@app.post("/predict/anomaly")
def predict_anomaly(req: AnomalyRequest):
    return _anomaly(req.dict())

@app.post("/predict/classification")
def predict_classification(req: ClassificationRequest):
    return _classification(req.dict())

@app.post("/predict/clustering")
def predict_clustering(req: ClusteringRequest):
    return _clustering(req.dict())

@app.post("/predict/regression")
def predict_regression(req: RegressionRequest):
    return _regression(req.dict())

@app.post("/predict/recommendation")
def predict_recommendation(req: RecommendationRequest):
    return _recommendation(req.dict())


# ══════════════════════════════════════════════════════════════════════════════
#  INTERNAL INFERENCE FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def _forecast(payload: dict) -> dict:
    model_name = "xgb_forecaster"
    t0 = time.time()
    try:
        model = load_model(model_name)
        weeks = int(payload.get("weeks_ahead", 12))

        rows = []
        for w in range(1, weeks + 1):
            rows.append([w % 7, (w % 12) + 1, int(w % 7 >= 5),
                         45000 + w * 100, 45000 + (w - 1) * 100])
        X = np.array(rows, dtype=float)
        preds = model.predict(X).tolist()

        confidence = float(np.clip(1 - (np.std(preds) / (np.mean(preds) + 1e-9)), 0, 1))

        MODEL_PREDICTION_COUNT.labels(model_name=model_name).inc()
        MODEL_CONFIDENCE.labels(model_name=model_name).set(confidence)
        MODEL_LATENCY.labels(model_name=model_name).observe(time.time() - t0)
        update_accuracy_metrics(model_name, confidence)
        LAST_REQUEST_TIME[model_name] = time.time()

        return {
            "model": model_name,
            "generated_at": datetime.utcnow().isoformat(),
            "confidence": round(confidence, 4),
            "forecasts": [
                {"week": w, "predicted_revenue": round(float(preds[w-1]), 2)}
                for w in range(1, weeks + 1)
            ],
        }
    except Exception as e:
        MODEL_ERROR_COUNT.labels(model_name=model_name).inc()
        logger.error(f"[{model_name}] Error: {e}")
        raise


def _anomaly(payload: dict) -> dict:
    model_name = "isolation_forest"
    t0 = time.time()
    try:
        bundle = load_model(model_name)
        model  = bundle["model"] if isinstance(bundle, dict) else bundle
        scaler = bundle.get("scaler") if isinstance(bundle, dict) else None

        txns = payload.get("transactions", [])
        if not txns:
            return {"model": model_name, "anomalies_found": 0, "anomalies": []}

        df = pd.DataFrame(txns)
        numeric = df.select_dtypes(include=[np.number])

        # Track missing values
        missing_ratio = float(df.isnull().sum().sum() / (df.shape[0] * df.shape[1] + 1e-9))
        DATA_MISSING_VALUES.labels(model_name=model_name).set(missing_ratio)

        # Drift detection on incoming features
        if not numeric.empty:
            sample_features = numeric.mean().to_dict()
            detect_drift(model_name, sample_features)

        X = scaler.transform(numeric) if scaler else numeric.values
        scores = model.decision_function(X).tolist()
        preds  = model.predict(X).tolist()

        anomalies = [
            {"transaction_index": i, "anomaly_score": round(scores[i], 4),
             "alert_level": "HIGH" if scores[i] < -0.3 else "MEDIUM", "data": txns[i]}
            for i, p in enumerate(preds) if p == -1
        ]

        n_anomalies = len(anomalies)
        ANOMALIES_DETECTED.inc(n_anomalies)

        confidence = float(1 - (n_anomalies / len(txns)))
        MODEL_PREDICTION_COUNT.labels(model_name=model_name).inc()
        MODEL_CONFIDENCE.labels(model_name=model_name).set(confidence)
        MODEL_LATENCY.labels(model_name=model_name).observe(time.time() - t0)
        update_accuracy_metrics(model_name, confidence)
        LAST_REQUEST_TIME[model_name] = time.time()

        if n_anomalies > 0:
            logger.warning(f"[ANOMALY] {n_anomalies}/{len(txns)} transactions flagged")

        return {
            "model": model_name,
            "generated_at": datetime.utcnow().isoformat(),
            "total_checked": len(txns),
            "anomalies_found": n_anomalies,
            "anomaly_rate": round(n_anomalies / len(txns), 4),
            "confidence": round(confidence, 4),
            "anomalies": anomalies,
        }
    except Exception as e:
        MODEL_ERROR_COUNT.labels(model_name=model_name).inc()
        logger.error(f"[{model_name}] Error: {e}")
        raise


def _classification(payload: dict) -> dict:
    model_name = "rf_classifier"
    t0 = time.time()
    try:
        model    = load_model(model_name)
        features = payload.get("features", {})
        expected = ["Frequency", "TotalRevenue", "AvgBasket", "Recency",
                    "Returns", "Discounts", "Tenure", "NbCategories"]

        # Missing value tracking
        missing = sum(1 for k in expected if k not in features or features[k] is None)
        DATA_MISSING_VALUES.labels(model_name=model_name).set(missing / len(expected))

        # Drift detection
        detect_drift(model_name, {k: features.get(k, 0.0) for k in expected[:4]})

        X = np.array([[features.get(k, 0.0) for k in expected]])
        classes = ["Low", "Medium", "High"]
        probs   = model.predict_proba(X)[0].tolist()
        confidence = float(max(probs))

        MODEL_PREDICTION_COUNT.labels(model_name=model_name).inc()
        MODEL_CONFIDENCE.labels(model_name=model_name).set(confidence)
        MODEL_LATENCY.labels(model_name=model_name).observe(time.time() - t0)
        update_accuracy_metrics(model_name, confidence)
        LAST_REQUEST_TIME[model_name] = time.time()

        return {
            "model": model_name,
            "generated_at": datetime.utcnow().isoformat(),
            "customer_id": payload.get("customer_id", "unknown"),
            "predicted_risk_level": classes[int(np.argmax(probs))],
            "probabilities": {c: round(p, 4) for c, p in zip(classes, probs)},
            "confidence": round(confidence, 4),
        }
    except Exception as e:
        MODEL_ERROR_COUNT.labels(model_name=model_name).inc()
        logger.error(f"[{model_name}] Error: {e}")
        raise


def _clustering(payload: dict) -> dict:
    model_name = "kmeans"
    t0 = time.time()
    try:
        bundle   = load_model(model_name)
        model    = bundle["model"] if isinstance(bundle, dict) else bundle
        scaler   = bundle.get("scaler") if isinstance(bundle, dict) else None
        customers = payload.get("customers", [])
        if not customers:
            return {"model": model_name, "segments": []}

        expected = ["Recency", "Frequency", "Monetary", "Tenure"]
        df = pd.DataFrame(customers)
        for col in expected:
            if col not in df.columns:
                df[col] = 0.0
        X = df[expected].values
        if scaler:
            X = scaler.transform(X)

        labels = model.predict(X).tolist()
        confidence = float(np.mean(model.transform(X).min(axis=1) /
                                   (model.transform(X).sum(axis=1) + 1e-9)))
        confidence = float(np.clip(1 - confidence, 0, 1))

        MODEL_PREDICTION_COUNT.labels(model_name=model_name).inc()
        MODEL_CONFIDENCE.labels(model_name=model_name).set(confidence)
        MODEL_LATENCY.labels(model_name=model_name).observe(time.time() - t0)
        update_accuracy_metrics(model_name, confidence)
        LAST_REQUEST_TIME[model_name] = time.time()

        SEGMENT_NAMES = {0: "Champions", 1: "Loyal", 2: "At Risk", 3: "Lost"}
        return {
            "model": model_name,
            "generated_at": datetime.utcnow().isoformat(),
            "confidence": round(confidence, 4),
            "segments": [
                {"customer_id": customers[i].get("customer_id", f"C{i}"),
                 "cluster": int(labels[i]),
                 "segment": SEGMENT_NAMES.get(int(labels[i]), f"Segment {labels[i]}")}
                for i in range(len(customers))
            ],
        }
    except Exception as e:
        MODEL_ERROR_COUNT.labels(model_name=model_name).inc()
        raise


def _regression(payload: dict) -> dict:
    model_name = "xgb_regressor"
    t0 = time.time()
    try:
        model    = load_model(model_name)
        features = payload.get("features", {})
        expected = ["UnitCost", "Quantity", "Discount", "Category", "Season", "Supplier"]
        X    = np.array([[features.get(k, 0.0) for k in expected]])
        pred = float(model.predict(X)[0])
        confidence = float(np.clip(1 - abs(pred) / (abs(pred) + 1000), 0, 1))

        MODEL_PREDICTION_COUNT.labels(model_name=model_name).inc()
        MODEL_CONFIDENCE.labels(model_name=model_name).set(confidence)
        MODEL_LATENCY.labels(model_name=model_name).observe(time.time() - t0)
        update_accuracy_metrics(model_name, confidence)
        LAST_REQUEST_TIME[model_name] = time.time()

        return {
            "model": model_name,
            "generated_at": datetime.utcnow().isoformat(),
            "predicted_margin": round(pred * 0.3, 2),
            "predicted_price": round(abs(pred), 2),
            "confidence": round(confidence, 4),
        }
    except Exception as e:
        MODEL_ERROR_COUNT.labels(model_name=model_name).inc()
        raise


def _recommendation(payload: dict) -> dict:
    model_name = "svd_recommender"
    t0 = time.time()
    try:
        bundle = load_model(model_name)
        svd    = bundle["model"] if isinstance(bundle, dict) else bundle
        top_k  = int(payload.get("top_k", 5))

        user_vec = np.random.rand(1, svd.components_.shape[1])
        scores   = user_vec @ svd.components_.T
        top_idx  = np.argsort(scores[0])[::-1][:top_k]
        confidence = float(np.clip(scores[0][top_idx[0]] / (scores[0].max() + 1e-9), 0, 1))

        MODEL_PREDICTION_COUNT.labels(model_name=model_name).inc()
        MODEL_CONFIDENCE.labels(model_name=model_name).set(confidence)
        MODEL_LATENCY.labels(model_name=model_name).observe(time.time() - t0)
        update_accuracy_metrics(model_name, confidence)
        LAST_REQUEST_TIME[model_name] = time.time()

        return {
            "model": model_name,
            "generated_at": datetime.utcnow().isoformat(),
            "customer_id": payload.get("customer_id", "C0"),
            "confidence": round(confidence, 4),
            "recommendations": [
                {"product_id": f"P{i+100}", "score": round(float(scores[0][i]), 4)}
                for i in top_idx
            ],
        }
    except Exception as e:
        MODEL_ERROR_COUNT.labels(model_name=model_name).inc()
        raise
