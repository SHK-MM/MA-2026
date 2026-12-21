"""Aufbereitung und Regressionskontraste für den Feedbackdatensatz."""

import pandas as pd
import statsmodels.formula.api as smf

from .daten import TRADITIONELL, dames, matrix
from .energie import energie, KANTEN


def feedbackdaten():
    d = dames()
    y = matrix(d, "code", TRADITIONELL)
    e = energie(y, "M0")
    anzahl = (y >= 0).astype(int) @ KANTEN["M0"].T
    # Über die Personen- und Aufgabenindizes den Originalzeilen zuordnen.
    i = pd.Index(sorted(d.person.unique())).get_indexer(d.person)
    j = pd.Index(TRADITIONELL).get_indexer(d.aufgabe)
    return d.assign(energie=e[i, j], nachbarn=anzahl[i, j])


def fit(d, zusatz):
    modell = smf.ols("energie ~ feedback + C(aufgabe)" + zusatz, d)
    return modell.fit(cov_type="cluster", cov_kwds={"groups": d.person})


def kontrast(modell, term):
    test = modell.t_test(term + " = 0")
    lo, hi = test.conf_int()[0]
    return dict(b=test.effect.item(), se=test.sd.item(), unten=lo, oben=hi, p=test.pvalue.item())
