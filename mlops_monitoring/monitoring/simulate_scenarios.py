"""
simulate_scenarios.py
=====================
Demonstrates all 4 mandatory monitoring scenarios:
  1. High Traffic     → observe latency impact
  2. API Errors       → observe error spikes
  3. Model Drift      → observe performance degradation
  4. Data Issues      → observe data quality problems

Run AFTER starting docker-compose:
    python simulate_scenarios.py

Then open Grafana at http://localhost:3000 to observe the impact.
"""

import time
import requests
import random
import json
from datetime import datetime

API_BASE = "http://localhost:8000"

def separator(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

def log(msg):
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {msg}")


# ══════════════════════════════════════════════════════════════════════
#  WARMUP — Generate normal baseline traffic first
# ══════════════════════════════════════════════════════════════════════

def warmup():
    separator("WARMUP — Establishing baseline (2 minutes)")
    log("Sending normal traffic for 2 minutes to establish baseline...")

    end_time = time.time() + 120  # 2 minutes
    count = 0

    while time.time() < end_time:
        try:
            # Classification request
            requests.post(f"{API_BASE}/predict", json={
                "model_name": "classification",
                "payload": {
                    "customer_id": f"C{random.randint(1,100)}",
                    "features": {
                        "Frequency": random.uniform(5, 15),
                        "TotalRevenue": random.uniform(3000, 8000),
                        "AvgBasket": random.uniform(300, 700),
                        "Recency": random.uniform(10, 60),
                        "Returns": random.uniform(0, 5),
                        "Discounts": random.uniform(100, 500),
                        "Tenure": random.uniform(12, 36),
                        "NbCategories": random.uniform(2, 8)
                    }
                }
            }, timeout=5)

            # Anomaly detection request
            requests.post(f"{API_BASE}/predict", json={
                "model_name": "anomaly",
                "payload": {
                    "transactions": [
                        {"DocumentTotalTtc": random.uniform(800, 1200),
                         "ItemQuantity": random.uniform(8, 12)}
                        for _ in range(5)
                    ]
                }
            }, timeout=5)

            count += 1
            time.sleep(0.5)  # 2 req/sec

        except Exception as e:
            log(f"  Request failed: {e}")
            time.sleep(1)

    log(f"✅ Warmup complete — {count} requests sent")


# ══════════════════════════════════════════════════════════════════════
#  SCENARIO 1 — HIGH TRAFFIC
# ══════════════════════════════════════════════════════════════════════

def scenario_high_traffic():
    separator("SCENARIO 1 — HIGH TRAFFIC (3 minutes)")
    log("Injecting high traffic burst...")
    log("▶ Watch Grafana: Traffic panel + Latency P95 panel")
    log("Expected: Latency increases, active requests spike")

    # Phase 1: Inject synthetic high traffic via /simulate
    response = requests.post(f"{API_BASE}/simulate", json={
        "scenario": "high_traffic",
        "intensity": 0.8
    })
    log(f"  Simulation injected: {response.json()['message']}")

    # Phase 2: Flood with real requests
    log("  Flooding API with 200 rapid requests...")
    errors = 0
    for i in range(200):
        try:
            r = requests.post(f"{API_BASE}/predict", json={
                "model_name": "classification",
                "payload": {
                    "customer_id": f"C{i}",
                    "features": {
                        "Frequency": random.uniform(1, 20),
                        "TotalRevenue": random.uniform(500, 15000),
                        "AvgBasket": random.uniform(50, 1000),
                        "Recency": random.uniform(1, 365),
                        "Returns": random.uniform(0, 20),
                        "Discounts": random.uniform(0, 2000),
                        "Tenure": random.uniform(1, 60),
                        "NbCategories": random.uniform(1, 15)
                    }
                }
            }, timeout=10)
            if i % 50 == 0:
                log(f"  {i}/200 requests sent — status {r.status_code}")
        except Exception:
            errors += 1
        time.sleep(0.05)  # ~20 req/sec

    log(f"✅ High traffic scenario complete — {200-errors}/200 succeeded")
    log("  → Check Grafana: Traffic panel should show spike")
    log("  → Check Grafana: Latency P95 should have increased")
    time.sleep(30)  # Let Prometheus scrape the data


# ══════════════════════════════════════════════════════════════════════
#  SCENARIO 2 — API ERRORS
# ══════════════════════════════════════════════════════════════════════

def scenario_api_errors():
    separator("SCENARIO 2 — API ERRORS (2 minutes)")
    log("Injecting error spike...")
    log("▶ Watch Grafana: Error Rate panel")
    log("Expected: Error rate climbs above 5% (yellow) then 20% (red)")

    # Inject synthetic errors
    response = requests.post(f"{API_BASE}/simulate", json={
        "scenario": "api_errors",
        "intensity": 0.7
    })
    log(f"  Simulation injected: {response.json()['message']}")

    # Send real bad requests
    log("  Sending malformed requests to generate real 422/500 errors...")
    for i in range(50):
        try:
            # Wrong model name
            requests.post(f"{API_BASE}/predict", json={
                "model_name": "nonexistent_model",
                "payload": {}
            }, timeout=3)

            # Missing required fields
            requests.post(f"{API_BASE}/predict/classification", json={
                "customer_id": "C1"
                # Missing 'features' field
            }, timeout=3)

        except Exception:
            pass
        time.sleep(0.1)

    log(f"✅ Error scenario complete")
    log("  → Check Grafana: Error Rate panel should show spike > 5%")
    log("  → Check Prometheus: api_errors_total counter should have increased")
    time.sleep(30)


# ══════════════════════════════════════════════════════════════════════
#  SCENARIO 3 — MODEL DRIFT
# ══════════════════════════════════════════════════════════════════════

def scenario_model_drift():
    separator("SCENARIO 3 — MODEL DRIFT (3 minutes)")
    log("Injecting data distribution shift...")
    log("▶ Watch Grafana: Drift Detection + Confidence + Accuracy vs Baseline panels")
    log("Expected: Drift flag goes to 1, confidence drops, accuracy drops below baseline")

    # Inject drift simulation
    response = requests.post(f"{API_BASE}/simulate", json={
        "scenario": "model_drift",
        "intensity": 0.7
    })
    log(f"  Simulation injected: {response.json()['message']}")
    log(f"  Models affected: {response.json()['models_affected']}")

    # Send requests with drifted feature values (far from reference distribution)
    log("  Sending requests with OUT-OF-DISTRIBUTION data...")
    for i in range(100):
        try:
            # Extreme values that cause real drift detection in the API
            requests.post(f"{API_BASE}/predict", json={
                "model_name": "classification",
                "payload": {
                    "customer_id": f"DRIFT_{i}",
                    "features": {
                        "Frequency": random.uniform(100, 500),   # Normal: 5-15
                        "TotalRevenue": random.uniform(50000, 200000),  # Normal: 3000-8000
                        "AvgBasket": random.uniform(5000, 20000),  # Normal: 300-700
                        "Recency": random.uniform(500, 1000),    # Normal: 10-60
                        "Returns": random.uniform(50, 200),
                        "Discounts": random.uniform(10000, 50000),
                        "Tenure": random.uniform(100, 500),
                        "NbCategories": random.uniform(50, 200)
                    }
                }
            }, timeout=5)

            requests.post(f"{API_BASE}/predict", json={
                "model_name": "anomaly",
                "payload": {
                    "transactions": [
                        {"DocumentTotalTtc": random.uniform(50000, 500000),  # Normal: 800-1200
                         "ItemQuantity": random.uniform(500, 2000)}           # Normal: 8-12
                        for _ in range(10)
                    ]
                }
            }, timeout=5)

            if i % 25 == 0:
                log(f"  {i}/100 drift requests sent")

        except Exception as e:
            pass
        time.sleep(0.2)

    log(f"✅ Drift scenario complete")
    log("  → Check Grafana: drift_detected should be 1 for all models")
    log("  → Check Grafana: accuracy_drop_ratio should be > 0.05")
    log("  → Check Prometheus alerts: DataDriftDetected should be firing")
    time.sleep(30)


# ══════════════════════════════════════════════════════════════════════
#  SCENARIO 4 — DATA ISSUES
# ══════════════════════════════════════════════════════════════════════

def scenario_data_issues():
    separator("SCENARIO 4 — DATA ISSUES (2 minutes)")
    log("Injecting data quality problems...")
    log("▶ Watch Grafana: Missing Values panel + Data Health panel")
    log("Expected: Missing values ratio increases above 10% threshold")

    # Inject data issue simulation
    response = requests.post(f"{API_BASE}/simulate", json={
        "scenario": "data_issues",
        "intensity": 0.8
    })
    log(f"  Simulation injected: {response.json()['message']}")

    # Send requests with missing/null data
    log("  Sending requests with heavy missing data...")
    for i in range(60):
        try:
            # Sparse features (many missing)
            requests.post(f"{API_BASE}/predict", json={
                "model_name": "classification",
                "payload": {
                    "customer_id": f"MISSING_{i}",
                    "features": {
                        "Frequency": random.choice([None, 0, random.uniform(1, 5)]),
                        "TotalRevenue": 0,
                        # Missing: AvgBasket, Recency, Returns, Discounts, Tenure, NbCategories
                    }
                }
            }, timeout=5)

            # Anomaly detection with sparse data
            requests.post(f"{API_BASE}/predict", json={
                "model_name": "anomaly",
                "payload": {
                    "transactions": [
                        {"DocumentTotalTtc": None if random.random() < 0.5 else random.uniform(100, 2000)}
                        for _ in range(8)
                    ]
                }
            }, timeout=5)

        except Exception:
            pass
        time.sleep(0.3)

    log(f"✅ Data issues scenario complete")
    log("  → Check Grafana: data_missing_values_ratio should exceed 10%")
    log("  → Check Prometheus alerts: HighMissingValues should be firing")
    time.sleep(30)


# ══════════════════════════════════════════════════════════════════════
#  RECOVERY — Return to normal
# ══════════════════════════════════════════════════════════════════════

def recovery():
    separator("RECOVERY — Return to normal baseline (2 minutes)")
    log("Sending normal traffic to show system recovery...")

    for i in range(60):
        try:
            requests.post(f"{API_BASE}/predict", json={
                "model_name": "classification",
                "payload": {
                    "customer_id": f"NORMAL_{i}",
                    "features": {
                        "Frequency": random.uniform(5, 15),
                        "TotalRevenue": random.uniform(3000, 8000),
                        "AvgBasket": random.uniform(300, 700),
                        "Recency": random.uniform(10, 60),
                        "Returns": random.uniform(0, 5),
                        "Discounts": random.uniform(100, 500),
                        "Tenure": random.uniform(12, 36),
                        "NbCategories": random.uniform(2, 8)
                    }
                }
            }, timeout=5)
        except Exception:
            pass
        time.sleep(2)

    log("✅ Recovery complete — system back to normal")
    log("  → Check Grafana: all panels should return to green")


# ══════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    separator("DW_PARA — Monitoring Simulation Scenarios")
    log("Make sure docker-compose is running first:")
    log("  docker-compose up -d")
    log("  Open Grafana: http://localhost:3000 (admin/admin123)")
    log("  Open Prometheus: http://localhost:9090")
    print()

    # Check API is reachable
    try:
        r = requests.get(f"{API_BASE}/health", timeout=5)
        log(f"✅ API is reachable — {r.json()['status']}")
    except Exception as e:
        log(f"❌ API not reachable: {e}")
        log("  Make sure docker-compose is running!")
        exit(1)

    print("\nStarting simulation in 5 seconds...")
    print("Keep Grafana open and watch the panels change in real time!\n")
    time.sleep(5)

    try:
        warmup()
        scenario_high_traffic()
        scenario_api_errors()
        scenario_model_drift()
        scenario_data_issues()
        recovery()

        separator("✅ ALL SCENARIOS COMPLETE")
        log("Summary of what happened:")
        log("  1. BASELINE: Normal traffic established metrics baseline")
        log("  2. HIGH TRAFFIC: Latency P95 spiked, active requests increased")
        log("  3. API ERRORS: Error rate exceeded 5% threshold")
        log("  4. MODEL DRIFT: drift_detected=1, confidence dropped, accuracy degraded")
        log("  5. DATA ISSUES: missing_values_ratio exceeded 10%")
        log("  6. RECOVERY: System returned to normal baseline")
        log("")
        log("Evidence for evaluation:")
        log("  • Grafana screenshots showing each scenario")
        log("  • Prometheus alert rules firing (check localhost:9090/alerts)")
        log("  • Logs in logs/api.log with DRIFT, DEGRADATION, SIMULATION entries")
        log("  • Retraining triggers logged when drift > 50% or drop > 10%")

    except KeyboardInterrupt:
        log("\nSimulation interrupted by user")
