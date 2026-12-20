"""Tests de validation : à lancer AVANT le pipeline.

    python validation.py
"""
import numpy as np
import pandas as pd

from forecasting import abc_xyz, lgb_features, naive_seasonal
from replay import replay

L, R = 5, 7
H = L + R
dates = pd.date_range("2013-01-01", periods=1500, freq="D")
dow, doy = dates.dayofweek.to_numpy(), dates.dayofyear.to_numpy()

# ---------------------------------------------------------------------------
# Test 1 : sur une demande parfaitement périodique (période 7 jours), la prévision naïve saisonnière
# est exacte, à toute origine.
# ---------------------------------------------------------------------------
pattern = np.array([10, 12, 14, 16, 20, 30, 28], float)
y = np.tile(pattern, 300)
for t in (400, 401, 402, 777):
    assert naive_seasonal(y, t, H) == y[t + 1:t + H + 1].sum()
print("Test 1 - naïf saisonnier exact sur demande périodique : OK")

# ---------------------------------------------------------------------------
# Test 2 : rejeu avec prévisions PARFAITES et stock de sécurité nul.
# La remise à niveau couvre exactement la demande de la période de protection :
# aucune vente perdue, taux de service par cycle de 100 %.
# ---------------------------------------------------------------------------
D = 91
y_test = y[:D + 30]                                              # demande réelle, avec marge pour les fenêtres
oracle = [y_test[7 * k:7 * k + H].sum() for k in range(0, D // 7 + 2)]
res = replay(y_test[:D], oracle, safety=0.0, L=L, R=R)
print(f"Test 2 - prévisions parfaites : remplissage = {res['fill_rate']:.3f}, "
      f"cycles sans rupture = {np.mean(res['cycle_ok']):.3f}  (attendu : 1.000 et 1.000)")
assert abs(res["fill_rate"] - 1.0) < 1e-9 and all(res["cycle_ok"])

# ---------------------------------------------------------------------------
# Test 3 : le rejeu se dégrade quand la prévision est trop basse (et reste à 100 % avec un gros stock).
# ---------------------------------------------------------------------------
low = [0.6 * f for f in oracle]
res_low = replay(y_test[:D], low, safety=0.0, L=L, R=R)
res_big = replay(y_test[:D], low, safety=500.0, L=L, R=R)
print(f"Test 3 - prévisions trop basses : remplissage = {res_low['fill_rate']:.3f} (attendu < 1) ; "
      f"avec 500 unités de stock de sécurité : {res_big['fill_rate']:.3f} (attendu 1.000)")
assert res_low["fill_rate"] < 0.99 and res_big["fill_rate"] > 0.999

# ---------------------------------------------------------------------------
# Test 4 : absence de fuite de données. Les variables de LightGBM à l'origine t ne doivent pas changer
# quand on modifie les ventes APRÈS t.
# ---------------------------------------------------------------------------
rng = np.random.default_rng(0)
y_noisy = rng.poisson(20, size=1500).astype(float)
t = 800
f1, m1 = lgb_features(y_noisy, t, H, dow, doy)
y_changed = y_noisy.copy()
y_changed[t + 1:] = rng.poisson(500, size=len(y_changed) - t - 1)
f2, m2 = lgb_features(y_changed, t, H, dow, doy)
assert np.allclose(f1, f2) and m1 == m2
print("Test 4 - variables LightGBM insensibles aux ventes futures : OK")

# ---------------------------------------------------------------------------
# Test 5 : ABC/XYZ n'utilise que les 364 jours avant la date de coupure.
# ---------------------------------------------------------------------------
Y = rng.poisson(rng.uniform(5, 50, size=(12, 1))[:, [0]] * np.ones((12, 800)))
names = [f"s{i}" for i in range(12)]
c1 = abc_xyz(Y, 600, names)
Y2 = Y.copy()
Y2[:, 600:] *= 7
c2 = abc_xyz(Y2, 600, names)
assert (c1["ABC"] == c2["ABC"]).all() and (c1["XYZ"] == c2["XYZ"]).all()
print("Test 5 - ABC/XYZ indépendants des données postérieures à la coupure : OK")

print("\nTous les tests de validation sont passés.")
