"""Gemeinsame Funktionen für die Auswertungen in Kapitel 5."""

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from .daten import BASIS

AUSGABE = BASIS / "ergebnisse"


def speichern(name, zeilen, holm=()):
    t = pd.DataFrame(zeilen)
    for spalte in holm:
        t[spalte + "_Holm"] = multipletests(t[spalte], method="holm")[1]
    AUSGABE.mkdir(exist_ok=True)
    pfad = AUSGABE / (name + ".csv")
    t.to_csv(pfad, index=False)
    print(f"Gespeichert unter {pfad}")
    return t


def p_permutation(wert, null):
    """Zweiseitiger Test um den Mittelwert der Permutationsverteilung."""
    mitte = null.mean(axis=0)
    extrem = np.abs(null - mitte) >= np.abs(wert - mitte) - 1e-15
    return (1 + extrem.sum(axis=0)) / (len(null) + 1)
