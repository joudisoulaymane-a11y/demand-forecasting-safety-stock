"""Résume la robustesse des résultats sur plusieurs tirages de séries (graines).

    python run_pipeline.py --seed 0                                    # -> results/
    python run_pipeline.py --seed 1 --out results_seed1                # -> results_seed1/
    python run_pipeline.py --seed 2 --out results_seed2                # -> results_seed2/
    python resume_graines.py

Affiche, pour chaque graine et chaque modèle, la précision en test et le résultat du rejeu à 95 % de service cible.
"""
import os

import pandas as pd

RUNS = [(0, "results"), (1, "results_seed1"), (2, "results_seed2")]
MODELS = ["Naïf saisonnier", "Holt-Winters", "LightGBM"]

rows = []
for seed, folder in RUNS:
    if not os.path.exists(f"{folder}/rejeu.csv"):
        continue
    acc = pd.read_csv(f"{folder}/precision_previsions.csv")
    rej = pd.read_csv(f"{folder}/rejeu.csv")
    for m in MODELS:
        wape = acc[(acc.modele == m) & (acc.periode == "test")]["WAPE"].iloc[0]
        r = rej[(rej.modele == m) & (rej.service_cible == 0.95)].iloc[0]
        rows.append({"graine": seed, "modele": m, "WAPE_test": wape,
                     "stock_securite_jours": r["stock_securite_jours"],
                     "stock_moyen_jours": r["stock_moyen_jours"],
                     "service_obtenu": r["service_cycle_obtenu"]})
df = pd.DataFrame(rows)
os.makedirs("results", exist_ok=True)
df.to_csv("results/robustesse_graines.csv", index=False)
print(df.round(3).to_string(index=False))
for col, label in (("stock_securite_jours", "stock de sécurité"), ("stock_moyen_jours", "stock moyen")):
    piv = df.pivot(index="graine", columns="modele", values=col)
    red = (1 - piv["LightGBM"] / piv["Naïf saisonnier"]) * 100
    print(f"Réduction du {label}, LightGBM contre naïf (%) :", red.round(0).tolist())
