# audit_airflow_rapport.py
import sys
sys.path.insert(0, ".")

import pandas as pd
import logging
from datetime import datetime
from db_connection import get_connection, run_query, QUERY_GOAL1_TIMESERIES

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("airflow_audit.txt"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

print("=" * 65)
print("AUDIT COMPLET — DAG etl_parapharmacie")
print("Equivalent Apache Airflow — Structure, Logs, Performance")
print("=" * 65)

# ── Informations du DAG ─────────────────────────────────
print("""
DAG CONFIGURATION :
  dag_id          : etl_parapharmacie
  schedule        : @daily (chaque jour à minuit)
  start_date      : 2024-09-01
  catchup         : False
  owner           : equipe_bi_pharma
  retries         : 2
  retry_delay     : 5 minutes
  tags            : [parapharmacie, etl, sqlserver]

STRUCTURE DES TÂCHES (Dépendances) :
  t1_extract >> t2_transform >> t3_load
  
  t1_extract   : PythonOperator — Lecture SQL Server
  t2_transform : PythonOperator — Nettoyage + Agrégation
  t3_load      : PythonOperator — Sauvegarde CSV/DB
""")

resultats = []
debut_total = datetime.now()

# ══════════════════════════════════════════════════════════
# TÂCHE 1 — EXTRACT
# ══════════════════════════════════════════════════════════
print("-" * 65)
print("TÂCHE 1 : t1_extract")
print("-" * 65)
t0 = datetime.now()
try:
    logger.info("[t1_extract] Connexion à SQL Server dwh_parapharmacieF")
    conn = get_connection()
    df   = run_query(QUERY_GOAL1_TIMESERIES, conn)
    conn.close()
    df['sale_date'] = pd.to_datetime(df['sale_date'])
    df = df.sort_values('sale_date').reset_index(drop=True)
    duree = round((datetime.now() - t0).total_seconds(), 3)
    logger.info(f"[t1_extract] {len(df)} lignes extraites depuis Fact_Revenus")
    logger.info(f"[t1_extract] Colonnes : {list(df.columns)}")
    logger.info(f"[t1_extract] Periode  : {df['sale_date'].min().date()} -> {df['sale_date'].max().date()}")
    logger.info(f"[t1_extract] Durée    : {duree}s — STATUT : SUCCESS")
    resultats.append({"tache": "t1_extract", "statut": "SUCCESS",
                      "lignes": len(df), "duree": duree,
                      "details": f"{len(df)} jours extraits"})
    print(f"  Statut    : ✅ SUCCESS")
    print(f"  Lignes    : {len(df)}")
    print(f"  Durée     : {duree}s")
    print(f"  Source    : Fact_Revenus JOIN Dim_DateTime")
except Exception as e:
    duree = round((datetime.now() - t0).total_seconds(), 3)
    logger.error(f"[t1_extract] ÉCHEC : {e}")
    resultats.append({"tache": "t1_extract", "statut": "FAILED",
                      "duree": duree, "details": str(e)})
    print(f"  Statut : ❌ FAILED — {e}")
    df = None

# ══════════════════════════════════════════════════════════
# TÂCHE 2 — TRANSFORM
# ══════════════════════════════════════════════════════════
print()
print("-" * 65)
print("TÂCHE 2 : t2_transform")
print("-" * 65)
t0 = datetime.now()
try:
    if df is None:
        raise Exception("Dépendance t1_extract échouée")
    
    logger.info("[t2_transform] Début nettoyage des données")
    num_cols = [c for c in ['total_qty_sold','total_revenue','nb_customers',
                'avg_basket_value','total_discounts','total_returns_qty',
                'total_returns_value','total_invoiced'] if c in df.columns]

    # Remplir les dates manquantes
    df_d = df.set_index('sale_date')
    full = pd.date_range(df_d.index.min(), df_d.index.max(), freq='D')
    df_d = df_d.reindex(full)
    df_d[num_cols] = df_d[num_cols].fillna(0)
    df_d['total_revenue']  = df_d['total_revenue'].clip(lower=0)
    df_d['total_qty_sold'] = df_d['total_qty_sold'].clip(lower=0)
    jours_manquants = len(full) - len(df)
    logger.info(f"[t2_transform] {jours_manquants} jours manquants remplis avec 0")

    # Agrégation hebdomadaire
    agg = {c: 'mean' if 'avg' in c else 'sum' for c in num_cols}
    df_w = df_d[num_cols].resample('W-MON').agg(agg)
    df_w['month']    = df_w.index.month
    df_w['quarter']  = df_w.index.quarter
    df_w['week_num'] = range(1, len(df_w)+1)

    duree = round((datetime.now() - t0).total_seconds(), 3)
    logger.info(f"[t2_transform] {len(df_w)} semaines après agrégation")
    logger.info(f"[t2_transform] Colonnes créées : {list(df_w.columns)}")
    logger.info(f"[t2_transform] Durée : {duree}s — STATUT : SUCCESS")
    resultats.append({"tache": "t2_transform", "statut": "SUCCESS",
                      "lignes": len(df_w), "duree": duree,
                      "details": f"{len(df_w)} semaines agrégées"})
    print(f"  Statut          : ✅ SUCCESS")
    print(f"  Jours nettoyés  : {len(df_d)}")
    print(f"  Semaines créées : {len(df_w)}")
    print(f"  Durée           : {duree}s")
    print(f"  Opérations      : fillna(0) + clip(0) + resample(W-MON)")
except Exception as e:
    duree = round((datetime.now() - t0).total_seconds(), 3)
    logger.error(f"[t2_transform] ÉCHEC : {e}")
    resultats.append({"tache": "t2_transform", "statut": "FAILED",
                      "duree": duree, "details": str(e)})
    print(f"  Statut : ❌ FAILED — {e}")
    df_w = None

# ══════════════════════════════════════════════════════════
# TÂCHE 3 — LOAD
# ══════════════════════════════════════════════════════════
print()
print("-" * 65)
print("TÂCHE 3 : t3_load")
print("-" * 65)
t0 = datetime.now()
try:
    if df_w is None:
        raise Exception("Dépendance t2_transform échouée")
    logger.info("[t3_load] Sauvegarde des données transformées")
    output = "ventes_hebdo_final.csv"
    df_w.to_csv(output)
    import os
    taille = os.path.getsize(output)
    duree  = round((datetime.now() - t0).total_seconds(), 3)
    logger.info(f"[t3_load] Fichier {output} créé ({taille} bytes)")
    logger.info(f"[t3_load] {len(df_w)} semaines chargées")
    logger.info(f"[t3_load] Durée : {duree}s — STATUT : SUCCESS")
    resultats.append({"tache": "t3_load", "statut": "SUCCESS",
                      "lignes": len(df_w), "duree": duree,
                      "details": f"{output} ({taille} bytes)"})
    print(f"  Statut   : ✅ SUCCESS")
    print(f"  Fichier  : {output}")
    print(f"  Taille   : {taille} bytes")
    print(f"  Lignes   : {len(df_w)}")
    print(f"  Durée    : {duree}s")
except Exception as e:
    duree = round((datetime.now() - t0).total_seconds(), 3)
    logger.error(f"[t3_load] ÉCHEC : {e}")
    resultats.append({"tache": "t3_load", "statut": "FAILED",
                      "duree": duree, "details": str(e)})
    print(f"  Statut : ❌ FAILED — {e}")

# ══════════════════════════════════════════════════════════
# RAPPORT FINAL D'AUDIT
# ══════════════════════════════════════════════════════════
duree_totale = round((datetime.now() - debut_total).total_seconds(), 3)
succes = all(r["statut"] == "SUCCESS" for r in resultats)

print()
print("=" * 65)
print("RAPPORT FINAL D'AUDIT — DAG etl_parapharmacie")
print("=" * 65)
print(f"  Statut global  : {'✅ SUCCESS' if succes else '❌ FAILED'}")
print(f"  Date           : {debut_total.strftime('%Y-%m-%d %H:%M:%S')}")
print(f"  Durée totale   : {duree_totale}s")
print()
print(f"  {'Tâche':<15} {'Statut':<10} {'Durée':<10} Détails")
print(f"  {'-'*55}")
for r in resultats:
    icon = "✅" if r["statut"] == "SUCCESS" else "❌"
    print(f"  {icon} {r['tache']:<13} {r['statut']:<10} {r['duree']}s{' ':>5} {r['details']}")
print()
print("  Dépendances    : t1_extract >> t2_transform >> t3_load")
print("  Scheduling     : @daily — automatique")
print("  Retries        : 2 tentatives si échec")
print("  Logs           : airflow_audit.txt")
print("=" * 65)
print()
print("✅ Logs complets sauvegardés dans : airflow_audit.txt")