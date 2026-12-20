"""Prévision de la demande cumulée sur H jours, ABC/XYZ et métriques.

Idée centrale : pour une politique de revue périodique tous les R jours avec un délai L, ce qui compte
n'est pas la prévision d'un jour, mais la demande cumulée sur la période de protection H = L + R jours.
Chaque modèle prévoit donc, à une date d'origine t (fin du jour t), la SOMME de la demande des jours
t+1, ..., t+H. L'erreur de cette somme (et non l'erreur journalière) sert à calculer le stock de sécurité,
ce qui tient compte automatiquement de la corrélation des erreurs d'un jour à l'autre.

Aucune de ces fonctions n'utilise de données postérieures à l'origine t pour construire une prévision.
"""
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

T_MIN = 363          # première origine possible (le modèle LightGBM utilise l'année précédente)


# ----------------------------------------------------------------------------- données
def load_series(path, n_series, seed):
    """Charge train.csv (date, store, item, sales) et tire n_series séries au hasard (graine fixée)."""
    df = pd.read_csv(path, parse_dates=["date"])
    wide = df.pivot_table(index="date", columns=["store", "item"], values="sales", aggfunc="sum").asfreq("D")
    keys = list(wide.columns)
    rng = np.random.default_rng(seed)
    pick = sorted(rng.choice(len(keys), size=min(n_series, len(keys)), replace=False))
    chosen = [keys[i] for i in pick]
    Y = np.nan_to_num(wide[chosen].to_numpy(dtype=float).T)               # (séries, jours)
    names = [f"magasin{s}-article{i}" for s, i in chosen]
    return wide.index, names, Y


# ----------------------------------------------------------------------------- ABC / XYZ
def abc_xyz(Y, end, names, a_share=0.80, b_share=0.95):
    """Classification ABC (part cumulée du volume) et XYZ (coefficient de variation hebdomadaire).

    Calculée sur les 364 jours qui précèdent `end` (exclu) : aucune donnée de la période de test.
    ABC : A = séries qui font les 80 % premiers du volume, B = jusqu'à 95 %, C = le reste.
    XYZ : coefficient de variation des ventes hebdomadaires ; X, Y, Z = tiers inférieur, médian, supérieur
    des séries (les seuils dépendent donc de la distribution observée).
    """
    window = Y[:, end - 364:end]
    volume = window.sum(axis=1)
    order = np.argsort(-volume)
    cum = np.cumsum(volume[order]) / volume.sum()
    abc = np.empty(len(names), dtype=object)
    for rank, s in enumerate(order):
        before = cum[rank] - volume[s] / volume.sum()
        abc[s] = "A" if before < a_share else ("B" if before < b_share else "C")
    weekly = window.reshape(len(names), 52, 7).sum(axis=2)
    cv = weekly.std(axis=1, ddof=1) / weekly.mean(axis=1)
    q1, q2 = np.quantile(cv, [1 / 3, 2 / 3])
    xyz = np.where(cv <= q1, "X", np.where(cv <= q2, "Y", "Z"))
    return pd.DataFrame({"serie": names, "volume_annuel": volume, "part_volume": volume / volume.sum(),
                         "ABC": abc, "cv_hebdo": cv, "XYZ": xyz})


# ----------------------------------------------------------------------------- modèles de prévision
def naive_seasonal(y, t, H):
    """Naïf saisonnier : chaque jour t+j est prévu par le même jour de la semaine déjà observé."""
    return float(sum(y[t + j - 7 * int(np.ceil(j / 7))] for j in range(1, H + 1)))


def holt_winters(y, t, H, max_hist=730):
    """Holt-Winters additif (tendance amortie, saisonnalité hebdomadaire), ajusté sur les données jusqu'à t."""
    hist = y[max(0, t + 1 - max_hist):t + 1]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ExponentialSmoothing(hist, trend="add", damped_trend=True, seasonal="add",
                                       seasonal_periods=7, initialization_method="estimated").fit()
            f = np.clip(fit.forecast(H), 0, None).sum()
        return float(f) if np.isfinite(f) else naive_seasonal(y, t, H)
    except Exception:
        return naive_seasonal(y, t, H)


def lgb_features(y, t, H, dow, doy):
    """Variables du modèle LightGBM à l'origine t, toutes calculées avec des données jusqu'à t inclus.

    Les valeurs sont normalisées par la moyenne des 28 derniers jours pour qu'un seul modèle serve
    toutes les séries, quel que soit leur volume.
    """
    m28 = y[t - 27:t + 1].mean()
    base = m28 + 1e-6
    lags = [y[t - i] / base for i in range(14)]
    s7 = y[t - 6:t + 1].sum() / (7 * base)
    s14 = y[t - 13:t + 1].sum() / (14 * base)
    s91 = y[t - 90:t + 1].sum() / (91 * base)
    last_year = y[t + 1 - 364:t + H + 1 - 364].sum() / (H * base)      # même fenêtre l'an dernier (52 semaines)
    ang = 2 * np.pi * (doy[t] + H / 2) / 365.25
    return lags + [s7, s14, s91, last_year, dow[t], np.sin(ang), np.cos(ang), np.log(m28 + 1)], m28


def fit_lgbm(Y, dates, H, t_end):
    """Entraîne un modèle direct (cible = demande cumulée sur H jours / (H x m28)) sur les origines t
    dont la fenêtre cible t+1..t+H est entièrement connue à la date t_end (incluse)."""
    dow, doy = dates.dayofweek.to_numpy(), dates.dayofyear.to_numpy()
    X, target = [], []
    for y in Y:
        for t in range(T_MIN, t_end - H + 1):
            f, m28 = lgb_features(y, t, H, dow, doy)
            X.append(f)
            target.append(y[t + 1:t + H + 1].sum() / (H * (m28 + 1e-6)))
    model = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=40,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=0,
                              n_jobs=1, verbose=-1)
    model.fit(np.array(X), np.array(target))
    return model


def lgbm_predict(model, y, t, H, dates):
    dow, doy = dates.dayofweek.to_numpy(), dates.dayofyear.to_numpy()
    f, m28 = lgb_features(y, t, H, dow, doy)
    return float(max(model.predict(np.array([f]))[0], 0.0) * H * (m28 + 1e-6))


# ----------------------------------------------------------------------------- métriques
def metrics(actual, forecast):
    """MAE, RMSE et WAPE (somme des |erreurs| / somme des ventes) sur les demandes cumulées sur H jours."""
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    e = a - f
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e ** 2).mean())),
            "WAPE": float(np.abs(e).sum() / a.sum())}
