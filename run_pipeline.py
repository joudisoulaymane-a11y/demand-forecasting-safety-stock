"""Pipeline : prévision de la demande -> stock de sécurité -> rejeu sur la demande réelle.

    python run_pipeline.py                       # 20 séries tirées au hasard dans data/train.csv
    python run_pipeline.py --series 10           # plus rapide

Étapes :
  1. ABC/XYZ sur l'année qui précède la période de test ;
  2. prévisions de la demande cumulée sur H = L + R jours, chaque semaine, par trois modèles
     (naïf saisonnier, Holt-Winters, LightGBM), sur une période de VALIDATION puis sur la période de TEST ;
  3. stock de sécurité = z x erreur (RMSE) du modèle sur la période de validation ;
  4. rejeu d'une politique (R, S) sur la demande réelle de la période de test, pour plusieurs niveaux
     de service cibles : stock moyen et service obtenus par chaque modèle.

Découpage dans le temps (jamais aléatoire) : entraînement < validation (364 jours) < test (91 jours).
"""
import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

from forecasting import (T_MIN, abc_xyz, fit_lgbm, holt_winters, lgbm_predict, load_series, metrics,
                         naive_seasonal)
from replay import replay

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/train.csv")
ap.add_argument("--series", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--L", type=int, default=5, help="délai de livraison (jours)")
ap.add_argument("--R", type=int, default=7, help="période de revue (jours)")
ap.add_argument("--test-days", type=int, default=91)
ap.add_argument("--val-days", type=int, default=364)
ap.add_argument("--out", default="results")
args = ap.parse_args()

L, R = args.L, args.R
H = L + R
TARGETS = [0.90, 0.95, 0.98]
MODELS = ["Naïf saisonnier", "Holt-Winters", "LightGBM"]
os.makedirs(args.out, exist_ok=True)
t0 = time.time()

dates, names, Y = load_series(args.data, args.series, args.seed)
n, T = Y.shape
test_start = T - args.test_days
val_start = test_start - args.val_days
assert val_start - 1 - H >= T_MIN + 365, "Pas assez d'historique pour entraîner le modèle LightGBM."
print(f"{n} séries, {T} jours ({dates[0].date()} -> {dates[-1].date()})")
print(f"entraînement : jusqu'au {dates[val_start - 1].date()} | validation : {dates[val_start].date()} -> "
      f"{dates[test_start - 1].date()} | test : {dates[test_start].date()} -> {dates[-1].date()}")
print(f"H = L + R = {L} + {R} = {H} jours\n")

# ----------------------------------------------------------------------------- 1. ABC / XYZ
classes = abc_xyz(Y, test_start, names)
classes.to_csv(f"{args.out}/abc_xyz.csv", index=False)
print("ABC :", {k: int(v) for k, v in classes["ABC"].value_counts().sort_index().items()},
      "| XYZ :", {k: int(v) for k, v in classes["XYZ"].value_counts().sort_index().items()})

# ----------------------------------------------------------------------------- 2. prévisions
val_origins = [val_start - 1 + 7 * k for k in range(0, (args.val_days - H) // 7 + 1)]
test_origins = [test_start - 1 + 7 * k for k in range(0, args.test_days // 7 + 1)]
actual_sum = lambda s, t: Y[s, t + 1:t + H + 1].sum() if t + H <= T - 1 else np.nan
A_val = np.array([[actual_sum(s, t) for t in val_origins] for s in range(n)])
A_test = np.array([[actual_sum(s, t) for t in test_origins] for s in range(n)])

F_val = {m: np.zeros((n, len(val_origins))) for m in MODELS}
F_test = {m: np.zeros((n, len(test_origins))) for m in MODELS}

print("\nPrévisions naïves et Holt-Winters ...")
for s in range(n):
    for j, t in enumerate(val_origins):
        F_val["Naïf saisonnier"][s, j] = naive_seasonal(Y[s], t, H)
        F_val["Holt-Winters"][s, j] = holt_winters(Y[s], t, H)
    for j, t in enumerate(test_origins):
        F_test["Naïf saisonnier"][s, j] = naive_seasonal(Y[s], t, H)
        F_test["Holt-Winters"][s, j] = holt_winters(Y[s], t, H)
    print(f"  série {s + 1}/{n} ({time.time() - t0:.0f} s)", end="\r")
print()

print("Entraînement de LightGBM (deux modèles : avant la validation, puis avant le test) ...")
model_val = fit_lgbm(Y, dates, H, t_end=val_start - 1)
model_test = fit_lgbm(Y, dates, H, t_end=test_start - 1)
for s in range(n):
    for j, t in enumerate(val_origins):
        F_val["LightGBM"][s, j] = lgbm_predict(model_val, Y[s], t, H, dates)
    for j, t in enumerate(test_origins):
        F_test["LightGBM"][s, j] = lgbm_predict(model_test, Y[s], t, H, dates)

# ----------------------------------------------------------------------------- 3. précision et stock de sécurité
rows, sigma = [], {}
for m in MODELS:
    e_val = A_val - F_val[m]
    sigma[m] = np.sqrt((e_val ** 2).mean(axis=1))                         # erreur-type par série (RMSE)
    for label, A, F in (("validation", A_val, F_val[m]), ("test", A_test, F_test[m])):
        ok = ~np.isnan(A)
        rows.append({"modele": m, "periode": label, **metrics(A[ok], F[:, :A.shape[1]][ok])})
acc = pd.DataFrame(rows)
acc.to_csv(f"{args.out}/precision_previsions.csv", index=False)
print("\nPrécision des prévisions de la demande cumulée sur", H, "jours (toutes séries)")
print(acc.round(3).to_string(index=False))

detail = []
for lab, origins, A, F in (("validation", val_origins, A_val, F_val), ("test", test_origins, A_test, F_test)):
    for m in MODELS:
        for s in range(n):
            for j, t in enumerate(origins):
                detail.append({"serie": names[s], "periode": lab, "origine": dates[t].date(), "modele": m,
                               "prevision": F[m][s, j], "reel": A[s, j]})
pd.DataFrame(detail).to_csv(f"{args.out}/previsions.csv", index=False)

# ----------------------------------------------------------------------------- 4. rejeu
mean_demand = Y[:, test_start - 364:test_start].mean(axis=1)             # demande moyenne de l'année précédente
rej, ss_rows = [], []
for target in TARGETS:
    z = norm.ppf(target)
    for m in MODELS:
        inv = ss = dem = lost = 0.0
        ok_all = []
        for s in range(n):
            res = replay(Y[s, test_start:], F_test[m][s], z * sigma[m][s], L=L, R=R)
            inv += res["avg_inventory"]
            ss += z * sigma[m][s]
            dem += res["mean_demand"]
            lost += (1 - res["fill_rate"]) * res["mean_demand"]
            ok_all += res["cycle_ok"]
            if abs(target - 0.95) < 1e-9:
                ss_rows.append({"serie": names[s], "ABC": classes["ABC"][s], "XYZ": classes["XYZ"][s],
                                "modele": m, "erreur_type": sigma[m][s], "stock_securite": z * sigma[m][s],
                                "stock_securite_jours": z * sigma[m][s] / mean_demand[s]})
        rej.append({"service_cible": target, "modele": m,
                    "stock_securite_jours": ss / mean_demand.sum(),
                    "stock_moyen_jours": inv / dem,
                    "service_cycle_obtenu": float(np.mean(ok_all)), "n_cycles": len(ok_all),
                    "taux_remplissage_obtenu": 1 - lost / dem})
rej = pd.DataFrame(rej)
rej.to_csv(f"{args.out}/rejeu.csv", index=False)
ssdf = pd.DataFrame(ss_rows)
ssdf.to_csv(f"{args.out}/stock_securite.csv", index=False)

print("\nRejeu sur la demande réelle de la période de test (stocks en jours de demande moyenne)")
print(rej.round(3).to_string(index=False))

tmp = ssdf.assign(demande=ssdf["stock_securite"] / ssdf["stock_securite_jours"])      # demande moyenne de la série
by_class = tmp.groupby(["modele", "ABC"])[["stock_securite", "demande"]].sum()
cls = (by_class["stock_securite"] / by_class["demande"]).unstack().round(2)
print("\nStock de sécurité (jours de demande) à 95 % de service, par classe ABC")
print(cls.to_string())
cls.to_csv(f"{args.out}/stock_securite_par_classe_abc.csv")

# ----------------------------------------------------------------------------- figures
colors = {"Naïf saisonnier": "#d62728", "Holt-Winters": "#2ca02c", "LightGBM": "#1f77b4"}
fig, ax = plt.subplots(figsize=(6.5, 4.2))
sub = rej[rej["service_cible"] == 0.95]
ax.bar(sub["modele"], sub["stock_securite_jours"], color=[colors[m] for m in sub["modele"]])
ax.set_ylabel("Stock de sécurité (jours de demande)")
ax.set_title("Stock de sécurité requis pour 95 % de service cible")
for i, v in enumerate(sub["stock_securite_jours"]):
    ax.text(i, v, f"{v:.2f}", ha="center", va="bottom")
fig.tight_layout()
fig.savefig(f"{args.out}/fig_stock_securite.png", dpi=150)

fig, ax = plt.subplots(figsize=(7, 4.5))
for m in MODELS:
    d = rej[rej["modele"] == m].sort_values("service_cible")
    ax.plot(d["service_cycle_obtenu"], d["stock_moyen_jours"], "o-", color=colors[m], label=m)
ax.set_xlabel("Taux de service par cycle obtenu (rejeu)")
ax.set_ylabel("Stock moyen (jours de demande)")
ax.set_title("Stock moyen en fonction du service obtenu")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(f"{args.out}/fig_stock_vs_service.png", dpi=150)

print(f"\nTerminé en {time.time() - t0:.0f} s. Résultats dans {args.out}/")
