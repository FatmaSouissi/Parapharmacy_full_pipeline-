# ── test_connexion.py ──────────────────────────────────
import sys
sys.path.insert(0, ".")

from db_connection import get_connection, run_query, QUERY_GOAL1_TIMESERIES

print("=== TEST DE CONNEXION À SQL SERVER ===")
print()

# Test 1 : connexion simple
print("Test 1 : Connexion à la base...")
try:
    conn = get_connection()
    print("RÉSULTAT : CONNEXION RÉUSSIE !")
except Exception as e:
    print(f"RÉSULTAT : ERREUR → {e}")
    print()
    print("Solutions possibles :")
    print("  1. Vérifiez que SQL Server est démarré dans les services Windows")
    print("  2. Vérifiez le nom du serveur dans db_connection.py")
    print("  3. Installez ODBC Driver 17 depuis le site Microsoft")
    sys.exit()

print()

# Test 2 : requête simple pour vérifier la base
print("Test 2 : Vérification de la base de données...")
try:
    df_test = run_query(
        "SELECT DB_NAME() AS base, GETDATE() AS heure_serveur",
        conn
    )
    print(f"Base connectée : {df_test['base'][0]}")
    print(f"Heure serveur  : {df_test['heure_serveur'][0]}")
    print("RÉSULTAT : BASE ACCESSIBLE !")
except Exception as e:
    print(f"RÉSULTAT : ERREUR → {e}")

print()

# Test 3 : vérifier que la table Fact_Revenus existe
print("Test 3 : Vérification de la table Fact_Revenus...")
try:
    df_count = run_query(
        "SELECT COUNT(*) AS nb_lignes FROM Fact_Revenus",
        conn
    )
    print(f"Nombre de lignes dans Fact_Revenus : {df_count['nb_lignes'][0]:,}")
    print("RÉSULTAT : TABLE TROUVÉE !")
except Exception as e:
    print(f"RÉSULTAT : ERREUR → {e}")

print()

# Test 4 : charger les vraies données du Goal 1
print("Test 4 : Chargement des données de ventes (Goal 1)...")
try:
    df_ventes = run_query(QUERY_GOAL1_TIMESERIES, conn)
    print(f"Nombre de jours   : {len(df_ventes)}")
    print(f"Colonnes          : {list(df_ventes.columns)}")
    print(f"Période           : {df_ventes['sale_date'].min()} → {df_ventes['sale_date'].max()}")
    print()
    print("Aperçu des premières lignes :")
    print(df_ventes.head(3).to_string())
    print()
    print("RÉSULTAT : DONNÉES CHARGÉES AVEC SUCCÈS !")

    # Sauvegarder en CSV pour les étapes suivantes
    df_ventes.to_csv("ventes_pharma.csv", index=False)
    print()
    print("Fichier ventes_pharma.csv créé dans votre dossier !")

except Exception as e:
    print(f"RÉSULTAT : ERREUR → {e}")

conn.close()
print()
print("=== FIN DES TESTS ===")