"""Die beiden Paargruppen der RSA in Abschnitt 5.3.3."""

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from statsmodels.stats.multitest import multipletests

from .daten import AUFGABEN, V
from .energie import DISTANZEN, MODELLE


def paargruppen():
    """Ungeordnete Aufgabenpaare und Teilmenge mit genau einem Quantorwechsel."""
    i, j = np.triu_indices(len(AUFGABEN), 1)
    a, b, figur = np.array([list(t) for t in AUFGABEN]).T
    wechsel = ((a[i] != a[j]) ^ (b[i] != b[j])) & (figur[i] == figur[j]) & (V[i] == V[j])
    return {"alle": (i, j), "wechsel": (i[wechsel], j[wechsel])}


def raenge(x):
    """Zentrierte, normierte Ränge. Ihr Skalarprodukt ergibt Spearmans Rho."""
    r = rankdata(x, axis=-1)
    r -= r.mean(axis=-1, keepdims=True)
    return r / np.linalg.norm(r, axis=-1, keepdims=True)


def holm_je_gruppe(zeilen, spalten):
    t = pd.DataFrame(zeilen)
    for spalte in spalten:
        t[spalte + "_Holm"] = t.groupby("gruppe")[spalte].transform(
            lambda x: multipletests(x, method="holm")[1]
        )
    return t


def aufgabenabstaende():
    return np.stack([DISTANZEN[m] for m in MODELLE])
