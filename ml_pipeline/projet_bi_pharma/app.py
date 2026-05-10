# ── app.py — TOUS LES MODÈLES PARAPHARMACIE ────────────
from fastapi import FastAPI, HTTPException, Request
import pickle, numpy as np, pyodbc, logging, json
from datetime import datetime

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(title="API Parapharmacie — Tous les Modèles ML")

# ── SQL Server ──────────────────────────────────────────
SERVER   = r'DESKTOP-TRG6BMQ'
DATABASE = 'dwh_parapharmacie'

def get_db():
    return pyodbc.connect(
        f"DRIVER={{ODBC Driver 17 for SQL Server}};"
        f"SERVER={SERVER};DATABASE={DATABASE};"
        f"Trusted_Connection=yes;TrustServerCertificate=yes;")

def load(name):
    try:
        with open(f"{name}.pkl","rb") as f:
            return pickle.load(f)
    except Exception as e:
        logger.warning(f"⚠ {name}.pkl non trouvé : {e}")
        return None

# ── Charger TOUS les modèles ────────────────────────────
logger.info("Chargement des modèles...")

model               = load("model")
scaler              = load("scaler")
features            = load("features")
last_week           = load("last_week")

model_credit        = load("model_credit")
le_credit           = load("le_credit")
feature_cols_credit = load("feature_cols_credit")

model_margin        = load("model_margin")
all_features_margin = load("all_features_margin")

model_kmeans        = load("model_kmeans")
scaler_kmeans       = load("scaler_kmeans")
segment_map         = load("segment_map")

model_isoforest     = load("model_isoforest")
scaler_anomaly      = load("scaler_anomaly")
ano_feature_cols    = load("ano_feature_cols")

model_svd           = load("model_svd")
R_hat               = load("R_hat")
ui_log              = load("ui_log")

logger.info("✅ TOUS LES MODÈLES CHARGÉS !")

# ════════════════════════════════════════════════════════
# HEALTH — état de tous les modèles
# ════════════════════════════════════════════════════════
@app.get("/health")
def health():
    return {
        "status": "ok",
        "heure":  datetime.now().isoformat(),
        "modeles_charges": {
            "goal1_xgboost_ventes":    model is not None,
            "goal2_kmeans_segment":    model_kmeans is not None,
            "goal3_rf_credit":         model_credit is not None,
            "goal4_xgboost_marges":    model_margin is not None,
            "advA_svd_recommandation": model_svd is not None,
            "advB_isoforest_anomalie": model_isoforest is not None,
        }
    }

# ════════════════════════════════════════════════════════
# GOAL 1 — Prévision des ventes (XGBoost)
# ════════════════════════════════════════════════════════
@app.get("/predict/ventes")
def predict_ventes():
    if model is None:
        raise HTTPException(500, "Modèle Goal 1 non disponible")
    try:
        X        = np.array([[last_week[f] for f in features]])
        X_scaled = scaler.transform(X)
        pred     = round(float(model.predict(X_scaled)[0]), 2)
        logger.info(f"[Goal1] Ventes prévues : {pred} TND")
        return {
            "goal":               "Goal 1 — Prévision des ventes",
            "modele":             "XGBoost Regressor",
            "ventes_prevues_tnd": pred,
            "semaine":            int(last_week.get("week_num", 0)) + 1,
            "date_prediction":    datetime.now().isoformat(),
            "features_utilisees": {
                k: round(float(v), 4) if isinstance(v, (int, float)) else str(v)
                for k, v in last_week.items()
            },
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(400, str(e))

# Compatibilité avec n8n existant
@app.get("/predict/auto")
def predict_auto():
    return predict_ventes()

# ════════════════════════════════════════════════════════
# GOAL 2 — Segmentation clients (K-Means)
# ════════════════════════════════════════════════════════
@app.get("/predict/segmentation")
def predict_segmentation():
    if model_kmeans is None:
        raise HTTPException(500, "Modèle Goal 2 non disponible")
    try:
        n_features = scaler_kmeans.n_features_in_
        sample     = np.zeros((1, n_features))
        typical    = [45.0, 8.0, 3200.0, 400.0, 5.0, 3.5, 1.0, 0.85, 180.0]
        for i in range(min(len(typical), n_features)):
            sample[0, i] = typical[i]
        X_scaled = scaler_kmeans.transform(sample)
        cluster  = int(model_kmeans.predict(X_scaled)[0])
        label    = segment_map.get(cluster, f"Cluster {cluster}") if segment_map else f"Cluster {cluster}"
        logger.info(f"[Goal2] Cluster : {cluster} — {label}")
        return {
            "goal":          "Goal 2 — Segmentation clients",
            "modele":        "K-Means Clustering",
            "cluster_id":    cluster,
            "segment_label": str(label),
            "tous_segments": {str(k): str(v) for k, v in segment_map.items()} if segment_map else {},
            "nb_clusters":   model_kmeans.n_clusters,
            "status":        "success"
        }
    except Exception as e:
        raise HTTPException(400, str(e))

# ════════════════════════════════════════════════════════
# GOAL 3 — Solvabilité client (Random Forest / LR)
# ════════════════════════════════════════════════════════
@app.get("/predict/credit")
def predict_credit():
    if model_credit is None:
        raise HTTPException(500, "Modèle Goal 3 non disponible")
    try:
        sample = {c: 0.0 for c in feature_cols_credit}
        sample.update({
            "nb_invoices":        12,
            "total_invoiced":     5400.0,
            "total_receivable":   800.0,
            "total_sales":        5200.0,
            "nb_paid":            10,
            "avg_discount_pct":   3.5,
            "total_discount":     185.0,
            "avg_invoice_value":  450.0,
            "max_invoice_value":  1200.0,
            "total_returns":      2,
            "nb_products_bought": 8
        })
        X            = np.array([[float(sample.get(c, 0)) for c in feature_cols_credit]])
        pred_encoded = model_credit.predict(X)[0]
        pred_proba   = model_credit.predict_proba(X)[0]
        risk_label   = le_credit.inverse_transform([pred_encoded])[0]
        classes      = list(le_credit.classes_)
        probas       = {cls: round(float(p), 3) for cls, p in zip(classes, pred_proba)}
        logger.info(f"[Goal3] Risque : {risk_label}")
        return {
            "goal":           "Goal 3 — Solvabilité client",
            "modele":         type(model_credit.named_steps.get('clf', model_credit)).__name__,
            "risk_label":     str(risk_label),
            "probabilities":  probas,
            "features_used":  feature_cols_credit,
            "interpretation": {
                "High":   "Client à risque élevé — limiter le crédit",
                "Medium": "Client à risque modéré — surveiller",
                "Low":    "Client fiable — crédit autorisé"
            }.get(str(risk_label), ""),
            "status": "success"
        }
    except Exception as e:
        raise HTTPException(400, str(e))

@app.post("/predict/credit")
def predict_credit_post(data: dict):
    if model_credit is None:
        raise HTTPException(500, "Modèle Goal 3 non disponible")
    try:
        X            = np.array([[float(data.get(c, 0)) for c in feature_cols_credit]])
        pred_encoded = model_credit.predict(X)[0]
        pred_proba   = model_credit.predict_proba(X)[0]
        risk_label   = le_credit.inverse_transform([pred_encoded])[0]
        classes      = list(le_credit.classes_)
        probas       = {cls: round(float(p), 3) for cls, p in zip(classes, pred_proba)}
        return {
            "goal":          "Goal 3 — Solvabilité client",
            "risk_label":    str(risk_label),
            "probabilities": probas,
            "status":        "success"
        }
    except Exception as e:
        raise HTTPException(400, str(e))

# ════════════════════════════════════════════════════════
# GOAL 4 — Prédiction marges (XGBoost / Ridge)
# ════════════════════════════════════════════════════════
@app.get("/predict/marges")
def predict_marges():
    if model_margin is None:
        raise HTTPException(500, "Modèle Goal 4 non disponible")
    try:
        sample = {c: 0.0 for c in all_features_margin}
        sample.update({
            "price_cost_spread": 15.0,
            "price_markup_pct":  35.0,
            "avg_discount_pct":  4.0,
            "discount_impact":   12.0,
            "stock_coverage":    2.5,
            "revenue_per_unit":  48.0,
        })
        X    = np.array([[float(sample.get(c, 0)) for c in all_features_margin]])
        pred = float(model_margin.predict(X)[0])
        logger.info(f"[Goal4] Marge prédite : {pred:.4f}")
        return {
            "goal":                     "Goal 4 — Prédiction des marges",
            "modele":                   type(model_margin.named_steps.get('reg', model_margin)).__name__,
            "predicted_margin_pct":     round(pred, 4),
            "predicted_margin_display": f"{pred*100:.2f}%" if abs(pred) < 1 else f"{pred:.2f}%",
            "nb_features":              len(all_features_margin),
            "status":                   "success"
        }
    except Exception as e:
        raise HTTPException(400, str(e))

# ════════════════════════════════════════════════════════
# ADVANCED A — Recommandation produits (SVD)
# ════════════════════════════════════════════════════════
@app.get("/predict/recommandation/{client_id}")
def predict_recommandation(client_id: str, top_n: int = 5):
    if R_hat is None:
        raise HTTPException(500, "Modèle SVD non disponible")
    try:
        if client_id not in R_hat.index:
            top  = R_hat.mean().sort_values(ascending=False).head(top_n)
            recs = [{"ProductID": str(pid), "score": round(float(s), 3)}
                    for pid, s in top.items()]
            return {
                "goal":            "Advanced A — Recommandation produits",
                "modele":          "SVD (Matrix Factorization)",
                "client_id":       client_id,
                "note":            "Client inconnu — top produits populaires",
                "recommendations": recs,
                "status":          "success"
            }
        deja    = ui_log.loc[client_id][ui_log.loc[client_id] > 0].index.tolist()
        preds   = R_hat.loc[client_id].drop(index=deja, errors='ignore')
        top     = preds.sort_values(ascending=False).head(top_n)
        recs    = [{"ProductID": str(pid), "score": round(float(s), 3)}
                   for pid, s in top.items()]
        logger.info(f"[AdvA] {top_n} reco pour client {client_id}")
        return {
            "goal":            "Advanced A — Recommandation produits",
            "modele":          "SVD (Matrix Factorization)",
            "client_id":       client_id,
            "recommendations": recs,
            "nb_deja_achetes": len(deja),
            "status":          "success"
        }
    except Exception as e:
        raise HTTPException(400, str(e))

# ════════════════════════════════════════════════════════
# ADVANCED B — Détection anomalies (Isolation Forest)
# ════════════════════════════════════════════════════════
@app.get("/predict/anomalie")
def predict_anomalie():
    if model_isoforest is None:
        raise HTTPException(500, "Modèle Isolation Forest non disponible")
    try:
        n      = len(ano_feature_cols)
        sample = np.zeros((1, n))
        typ    = [5800.0, 145.0, 72.0, 0.0, 25.0]
        for i in range(min(len(typ), n)):
            sample[0, i] = typ[i]
        X_scaled   = scaler_anomaly.transform(sample)
        label      = int(model_isoforest.predict(X_scaled)[0])
        score      = round(float(model_isoforest.decision_function(X_scaled)[0]), 4)
        is_anomaly = (label == -1)
        logger.info(f"[AdvB] Anomalie : {is_anomaly} (score={score})")
        return {
            "goal":           "Advanced B — Détection d'anomalies",
            "modele":         "Isolation Forest",
            "is_anomaly":     is_anomaly,
            "anomaly_label":  "ANOMALIE" if is_anomaly else "NORMAL",
            "anomaly_score":  score,
            "interpretation": "Jour anormal — vérifier les ventes" if is_anomaly
                              else "Journée normale — aucune anomalie",
            "nb_features":    n,
            "status":         "success"
        }
    except Exception as e:
        raise HTTPException(400, str(e))

# ════════════════════════════════════════════════════════
# /predict/all — TOUS les modèles en un seul appel
# ════════════════════════════════════════════════════════
@app.get("/predict/all")
def predict_all():
    results = {"date": datetime.now().isoformat()}
    for nom, fn in [
        ("goal1_ventes",       predict_ventes),
        ("goal2_segmentation", predict_segmentation),
        ("goal3_credit",       predict_credit),
        ("goal4_marges",       predict_marges),
        ("advB_anomalie",      predict_anomalie),
    ]:
        try:
            results[nom] = fn()
        except Exception as e:
            results[nom] = {"error": str(e), "status": "failed"}
    try:
        first_client = str(R_hat.index[0]) if R_hat is not None else "unknown"
        results["advA_recommandation"] = predict_recommandation(first_client)
    except Exception as e:
        results["advA_recommandation"] = {"error": str(e)}
    results["status"] = "all_models_executed"
    return results

# ════════════════════════════════════════════════════════
# SAVE + GET — SQL Server
# ════════════════════════════════════════════════════════
@app.post("/save-all-predictions")
def save_all_predictions(data: dict):
    try:
        conn   = get_db()
        cursor = conn.cursor()
        g1 = data.get("goal1_ventes",       {})
        g2 = data.get("goal2_segmentation", {})
        g3 = data.get("goal3_credit",       {})
        g4 = data.get("goal4_marges",       {})
        ab = data.get("advB_anomalie",      {})
        p  = g3.get("probabilities", {})
        cursor.execute("""
            INSERT INTO Predictions_All_Models
            (semaine, ventes_prevues,
             segment_label, nb_clusters,
             risk_label, prob_high, prob_medium, prob_low,
             marge_pct, marge_display,
             is_anomaly, anomaly_score,
             analyse_ia, date_prediction, statut)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            g1.get("semaine"),
            float(g1.get("ventes_prevues_tnd") or 0),
            str(g2.get("segment_label","")),
            int(g2.get("nb_clusters") or 0),
            str(g3.get("risk_label","")),
            float(p.get("High")   or 0),
            float(p.get("Medium") or 0),
            float(p.get("Low")    or 0),
            float(g4.get("predicted_margin_pct") or 0),
            str(g4.get("predicted_margin_display","")),
            1 if ab.get("is_anomaly") else 0,
            float(ab.get("anomaly_score") or 0),
            str(data.get("analyse_ia",""))[:4000],
            str(data.get("date_prediction",""))[:19],
            "all_models_executed"
        )
        conn.commit(); conn.close()
        return {"message": "Tous les modèles sauvegardés !"}
    except Exception as e:
        raise HTTPException(500, str(e))

@app.get("/predictions/latest")
def get_latest():
    try:
        conn = get_db(); cursor = conn.cursor()
        cursor.execute("SELECT TOP 1 * FROM Predictions_ML ORDER BY saved_at DESC")
        cols = [c[0] for c in cursor.description]
        row  = cursor.fetchone(); conn.close()
        if row:
            return {c: (v.isoformat() if hasattr(v, 'isoformat') else v)
                    for c, v in zip(cols, row)}
        return {"message": "Aucune prédiction"}
    except Exception as e:
        raise HTTPException(500, str(e))

@app.get("/predictions")
def get_predictions():
    try:
        conn = get_db(); cursor = conn.cursor()
        cursor.execute("SELECT * FROM Predictions_ML ORDER BY saved_at DESC")
        cols   = [c[0] for c in cursor.description]
        rows   = cursor.fetchall(); conn.close()
        result = [{c: (v.isoformat() if hasattr(v, 'isoformat') else v)
                   for c, v in zip(cols, row)} for row in rows]
        return {"total": len(result), "predictions": result}
    except Exception as e:
        raise HTTPException(500, str(e))

@app.post("/log-error")
async def log_error(request: Request):
    data = await request.json()
    try:
        # Utilisation de ta fonction de connexion existante
        conn = get_db() 
        cursor = conn.cursor()
        
        cursor.execute("""
            INSERT INTO pipeline_logs (timestamp_err, workflow_name, node_name, error_message, statut)
            VALUES (?, ?, ?, ?, ?)
        """, (
            datetime.now(),
            data.get("workflow", "Pipeline ML"),
            data.get("node", "inconnu"),
            data.get("message", "Erreur inconnue"),
            "ERROR"
        ))
        
        conn.commit()
        conn.close()
        return {"status": "success", "message": "Erreur enregistrée dans SSMS"}
    except Exception as e:
        logger.error(f"Erreur lors du log SQL: {e}")
        return {"status": "error", "message": str(e)}

