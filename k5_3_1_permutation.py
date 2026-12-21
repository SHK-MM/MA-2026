"""5.3.1. Geschichtete Permutation der Antworten (Tabellen 16 und 17)."""

from funktionen.daten import G, V, brand, matrix
from funktionen.energie import MODELLE, alle_energien, energie
from funktionen.statistik import speichern, p_permutation
import numpy as np


def delta(e):
    # Die letzten beiden Achsen sind immer Personen und Aufgaben.
    unterschiede = []
    for valide in (False, True):
        gen = e[..., G & (V == valide)].mean(axis=(-2, -1))
        trad = e[..., ~G & (V == valide)].mean(axis=(-2, -1))
        unterschiede.append(gen - trad)
    return np.mean(unterschiede, axis=0)


def permutation(y, energien):
    rng = np.random.default_rng(20261028)
    schichten = [np.flatnonzero((G == g) & (V == v)) for g in (1, 0) for v in (0, 1)]
    n = len(y)
    mittel = np.empty((9999, n, 4))
    kontraste = np.empty((9999, 4))

    for b in range(9999):
        # Dieselben Zuordnungen für alle Modelle, getrennt nach Person.
        zufall = y.copy()
        for s in schichten:
            reihenfolge = rng.random((n, len(s))).argsort(axis=1)
            zufall[:, s] = np.take_along_axis(y[:, s], reihenfolge, axis=1)
        for k, m in enumerate(MODELLE):
            e = energie(zufall, m)
            mittel[b, :, k] = e.mean(axis=1)
            kontraste[b, k] = delta(e)

    rng = np.random.default_rng(20261029)
    stichproben = rng.integers(0, n, (30000, n))
    tab16, tab17 = [], []
    for k, m in enumerate(MODELLE):
        beob = energien[m].mean(axis=1)
        erw = mittel[:, :, k].mean(axis=0)
        # Beobachtung und Erwartung stets für dieselben Personen ziehen.
        boot = 100 * (1 - beob[stichproben].mean(axis=1) / erw[stichproben].mean(axis=1))
        lo, hi = np.quantile(boot, [0.025, 0.975])
        tab16.append(
            dict(
                modell=m,
                energie=beob.mean(),
                erwartet=erw.mean(),
                reduktion_prozent=100 * (1 - beob.mean() / erw.mean()),
                unten=lo,
                oben=hi,
                p=p_permutation(beob.mean(), mittel[:, :, k].mean(axis=1)),
            )
        )
        d = delta(energien[m])
        referenz = kontraste[:, k]
        tab17.append(
            dict(
                modell=m,
                delta=d,
                erwartet=referenz.mean(),
                differenz=d - referenz.mean(),
                p=p_permutation(d, referenz),
            )
        )
    speichern("Tabelle_16", tab16, ["p"])
    speichern("Tabelle_17", tab17, ["p"])


if __name__ == "__main__":
    y = matrix(brand())
    permutation(y, alle_energien(y))
