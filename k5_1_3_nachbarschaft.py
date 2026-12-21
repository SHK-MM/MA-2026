"""5.1.3. H1 mit den ursprünglichen sechs Nachbarn traditioneller Aufgaben (Tabelle 14)."""

from funktionen.daten import G, brand, matrix
from funktionen.energie import MODELLE, KANTEN, energie
from funktionen.kontraste import kontrast
from funktionen.statistik import speichern
import numpy as np


def nachbarschaft(d):
    y = matrix(d)
    tab14 = []
    for m in MODELLE:
        trad = energie(y, m)[:, ~G].mean(axis=1)
        # Nur für traditionelle Aufgaben die zusätzlichen Nachbarn entfernen.
        kanten = KANTEN[m].copy()
        kanten[np.ix_(~G, G)] = False
        alt = energie(y, m, kanten)
        tab14.append(
            dict(
                modell=m,
                original=alt[:, ~G].mean(),
                erweitert=trad.mean(),
                **kontrast(d.assign(energie=alt.ravel()), True),
            )
        )
    speichern("Tabelle_14", tab14)


if __name__ == "__main__":
    nachbarschaft(brand())
