"""Rejeu d'une politique (R, S) sur la demande RÉELLE de la période de test.

Règles (mêmes conventions que le projet Simulation-de-politiques-de-stock, ventes perdues) :
  - revue en fin de jour d = 7k - 1 (k = 1, 2, ...), c'est-à-dire tous les R = 7 jours ;
  - niveau de remise à niveau S_k = prévision de la demande cumulée sur les H = L + R jours suivants
    + stock de sécurité (z x erreur-type des prévisions) ;
  - on commande S_k - IP (si positif), IP = stock physique + commandes en cours ;
  - une commande passée en fin de jour d arrive au début du jour d + L + 1 ;
  - le stock initial est S_0, calculé à partir de la prévision faite à la veille du premier jour de test.

Taux de service par cycle : pour chaque revue, "aucune vente perdue le jour d + L" (dernier jour avant
l'arrivée de la commande), comme dans le projet 1.
"""
import numpy as np


def replay(y_test, forecasts, safety, L=5, R=7):
    """y_test : demande quotidienne réelle sur la période de test (longueur D).
    forecasts : prévisions de la demande cumulée sur H jours aux origines k = 0, 1, 2, ... (origine k = fin du
    jour 7k - 1 de test ; l'origine 0 est la veille du premier jour de test).
    safety : stock de sécurité (en unités), le même pour toutes les origines.

    Renvoie un dictionnaire d'indicateurs."""
    y = np.asarray(y_test, float)
    D = len(y)
    pipeline = np.zeros(D + L + 2)
    on_hand = float(forecasts[0] + safety)
    on_order = 0.0
    lost_total = 0.0
    inv_sum = 0.0
    stockout = np.zeros(D, dtype=bool)
    review_days = []
    for d in range(D):
        arrived = pipeline[d]
        on_hand += arrived
        on_order -= arrived
        sold = min(on_hand, y[d])
        lost = y[d] - sold
        on_hand -= sold
        lost_total += lost
        inv_sum += on_hand
        stockout[d] = lost > 0
        if (d + 1) % R == 0:
            k = (d + 1) // R
            if k < len(forecasts):
                target = forecasts[k] + safety
                q = max(target - (on_hand + on_order), 0.0)
                pipeline[d + L + 1] += q
                on_order += q
                review_days.append(d)
    cycle_ok = [not stockout[d + L] for d in review_days if d + L <= D - 1]
    return {"fill_rate": 1.0 - lost_total / y.sum(), "avg_inventory": inv_sum / D,
            "mean_demand": float(y.mean()), "cycle_ok": cycle_ok}
