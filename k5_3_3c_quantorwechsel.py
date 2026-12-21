"""5.3.3. Vergleich von T mit A und I sowie D mit E und O im selben Kontext."""

from itertools import product

from funktionen.daten import AUFGABEN, V, QUANTOREN, brand, matrix
from funktionen.statistik import speichern
import numpy as np


def kontexte(y):
    positionen = {"T": (630075, 1498013), "D": (1931982, 2799920)}
    zeilen = []
    for stark, mitte, schwach in ["ATI", "EDO"]:
        tripel = []
        for pos, partner, figur in product([0, 1], QUANTOREN, "1234"):
            kontext = [partner, partner, figur]
            gruppe = []
            for q in (stark, mitte, schwach):
                kontext[pos] = q
                gruppe.append(AUFGABEN.index("".join(kontext)))
            tripel.append(gruppe)
        a, t, i = np.array(tripel).T
        gleich = (V[a] == V[t]) & (V[i] == V[t])
        for eingeschraenkt, start in enumerate(positionen[mitte]):
            mask = gleich if eingeschraenkt else np.ones_like(gleich)
            ds = (y[:, t[mask]] != y[:, a[mask]]).mean(axis=1)
            dw = (y[:, t[mask]] != y[:, i[mask]]).mean(axis=1)
            diff = dw - ds
            rng = np.random.default_rng(20261104)
            rng.bit_generator.advance(start // 2)
            if start % 2:
                rng.integers(0, 2, dtype=np.uint32)
            vorzeichen = rng.choice([-1, 1], (9999, len(y)))
            null = (vorzeichen * diff).mean(axis=1)
            p = (1 + (np.abs(null) >= abs(diff.mean())).sum()) / 10000
            zeilen.append(
                dict(
                    quantor=mitte,
                    gleiche_validitaet=bool(eingeschraenkt),
                    kontexte=mask.sum(),
                    universell=ds.mean(),
                    partikulaer=dw.mean(),
                    differenz=diff.mean(),
                    p=p,
                )
            )
    speichern("Quantorwechsel_Kontexte", zeilen)


if __name__ == "__main__":
    kontexte(matrix(brand()))
