"""Saint-Honore — calcul du CA expose au depart par groupe d'action.

Ce script est compatible avec la feuille de route exportee par 10_synthese.ipynb.
Il ne recalcule aucun modele : il reprend les groupes, predictions et probabilites
produits par le notebook afin de conserver une seule methode officielle.

Execution depuis la racine du depot :
    python src/ca_en_jeu.py

Entree : data/results/feuille_de_route_clients.csv
Sorties :
    data/results/ca_en_jeu_par_groupe.csv
    data/results/ca_en_jeu_par_decision.csv

Definition : CA expose au depart = CA des 12 derniers mois x probabilite de depart.
L'extrapolation a 6 400 clients est indicative et suppose l'echantillon representatif.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ENTREE = ROOT / "data" / "results" / "feuille_de_route_clients.csv"
DOSSIER_SORTIE = ROOT / "data" / "results"

ORDRE = [
    "1. À vérifier d'abord",
    "2. À rappeler",
    "3. Avant-première",
    "4. Invitation",
    "5. Relance",
    "6. Laisser tranquille",
]


def main():
    if not ENTREE.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {ENTREE}. Lance d'abord toutes les cellules de 10_synthese.ipynb."
        )

    df = pd.read_csv(ENTREE, encoding="utf-8-sig")
    requises = {
        "client_id", "groupe_action", "action_recommandee",
        "proba_depart", "prochain_achat_prevu_eur", "montant_total_eur",
    }
    manquantes = requises - set(df.columns)
    if manquantes:
        raise ValueError(
            "Colonnes absentes de la feuille de route : " + ", ".join(sorted(manquantes))
            + ". Vérifie que le CSV vient bien de 10_synthese.ipynb."
        )

    for col in ["proba_depart", "prochain_achat_prevu_eur", "montant_total_eur"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if df[list(requises - {"client_id", "groupe_action", "action_recommandee"})].isna().any().any():
        raise ValueError("Valeurs numériques manquantes ou non numériques dans la feuille de route.")
    if not df["proba_depart"].between(0, 1).all():
        raise ValueError("proba_depart doit être comprise entre 0 et 1.")

    # Même définition que dans 10_synthese.ipynb (perte_attendue).
    df["ca_expose_depart_eur"] = df["montant_total_eur"] * df["proba_depart"]
    n = len(df)
    facteur = 6400 / n

    par_groupe = (
        df.groupby(["groupe_action", "action_recommandee"], as_index=False)
        .agg(
            nb_clients=("client_id", "nunique"),
            ca_12_mois_eur=("montant_total_eur", "sum"),
            prochain_achat_prevu_eur=("prochain_achat_prevu_eur", "sum"),
            ca_expose_depart_eur=("ca_expose_depart_eur", "sum"),
            risque_depart_moyen=("proba_depart", "mean"),
        )
    )
    par_groupe["part_ca_expose_pct"] = (
        100 * par_groupe["ca_expose_depart_eur"] / par_groupe["ca_expose_depart_eur"].sum()
    ).round(1)
    par_groupe["ca_expose_depart_extrapole_6400_eur"] = (
        par_groupe["ca_expose_depart_eur"] * facteur
    ).round(0)
    par_groupe["ca_12_mois_extrapole_6400_eur"] = (
        par_groupe["ca_12_mois_eur"] * facteur
    ).round(0)
    par_groupe["prochain_achat_extrapole_6400_eur"] = (
        par_groupe["prochain_achat_prevu_eur"] * facteur
    ).round(0)
    par_groupe["risque_depart_moyen"] = par_groupe["risque_depart_moyen"].round(3)
    par_groupe = par_groupe.sort_values(
        "groupe_action", key=lambda s: s.map({g: i for i, g in enumerate(ORDRE)})
    )

    par_decision = (
        df.groupby("action_recommandee", as_index=False)
        .agg(
            nb_clients=("client_id", "nunique"),
            ca_12_mois_eur=("montant_total_eur", "sum"),
            ca_expose_depart_eur=("ca_expose_depart_eur", "sum"),
            risque_depart_moyen=("proba_depart", "mean"),
        )
    )
    par_decision["ca_expose_depart_extrapole_6400_eur"] = (
        par_decision["ca_expose_depart_eur"] * facteur
    ).round(0)
    par_decision["risque_depart_moyen"] = par_decision["risque_depart_moyen"].round(3)

    DOSSIER_SORTIE.mkdir(parents=True, exist_ok=True)
    par_groupe.round(2).to_csv(DOSSIER_SORTIE / "ca_en_jeu_par_groupe.csv", index=False, encoding="utf-8-sig")
    par_decision.round(2).to_csv(DOSSIER_SORTIE / "ca_en_jeu_par_decision.csv", index=False, encoding="utf-8-sig")

    print(f"Clients traités : {df['client_id'].nunique()} (facteur d'extrapolation : {facteur:.2f})")
    print("CA exposé au départ — échantillon :", round(df["ca_expose_depart_eur"].sum()), "€")
    print("CA exposé au départ — extrapolé à 6 400 :", round(df["ca_expose_depart_eur"].sum() * facteur), "€")
    print("Fichiers créés : ca_en_jeu_par_groupe.csv et ca_en_jeu_par_decision.csv")
    print(par_groupe[["groupe_action", "nb_clients", "ca_expose_depart_eur", "ca_expose_depart_extrapole_6400_eur"]].to_string(index=False))


if __name__ == "__main__":
    main()
