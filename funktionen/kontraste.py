"""Bereichsunterschiede und zweifach geclusterte Standardfehler (4.4.1)."""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.sandwich_covariance import cov_cluster_2groups


def kovarianz(fit, d):
    personen = pd.factorize(d.person)[0]
    aufgaben = pd.factorize(d.aufgabe)[0]
    return cov_cluster_2groups(fit, personen, aufgaben)[0]


def wald(delta, gradient, cov):
    se = np.sqrt(gradient @ cov @ gradient)
    return dict(
        delta=delta,
        se=se,
        unten=delta - 1.96 * se,
        oben=delta + 1.96 * se,
        p=2 * stats.norm.sf(abs(delta / se)),
    )


def kontrast(d, gewichtet):
    formel = "energie ~ generalisiert + C(person)"
    if gewichtet:
        formel = "energie ~ generalisiert * valide + C(person)"
    fit = smf.ols(formel, d).fit()
    c = pd.Series(0.0, index=fit.params.index)
    c["generalisiert"] = 1
    if gewichtet:
        # Invalide und valide Aufgaben tragen je zur Hälfte bei.
        c["generalisiert:valide"] = 0.5
    return wald(c @ fit.params, c.values, kovarianz(fit, d))


def beide_kontraste(d):
    ergebnis = {}
    for name, gewichtet in [("ungewichtet", False), ("gewichtet", True)]:
        for k, wert in kontrast(d, gewichtet).items():
            ergebnis[k + "_" + name] = wert
    return ergebnis
