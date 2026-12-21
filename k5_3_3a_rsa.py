"""5.3.3. Aufgabendistanzen und Antwortunterschiede (Tabelle 19 und Robustheitsprüfungen)."""

from itertools import product

from funktionen.daten import ANTWORTEN, AUFGABEN, G, V, brand, matrix
from funktionen.energie import MODELLE
from funktionen.rsa import aufgabenabstaende, holm_je_gruppe, paargruppen, raenge
from funktionen.statistik import speichern, p_permutation
import numpy as np


def jensen_shannon(y, i, j):
    anteile = np.column_stack([(y == k).mean(axis=0) for k in range(len(ANTWORTEN))])
    p, q = anteile[i], anteile[j]
    mitte = (p + q) / 2

    def divergence(x):
        # Nullanteile tragen nichts bei.
        faktor = np.divide(x, mitte, out=np.ones_like(x), where=x > 0)
        return (x * np.log2(faktor)).sum(axis=1)

    return np.sqrt((divergence(p) + divergence(q)) / 2)


def rsa(y):
    dist = aufgabenabstaende()
    schichten = [np.flatnonzero((G == g) & (V == v)) for g, v in product([0, 1], repeat=2)]
    n = len(y)
    tab19, robust, ausschluss = [], [], []

    for gruppe, (i, j) in paargruppen().items():
        verschieden = y[:, i] != y[:, j]
        empirisch = raenge(verschieden.mean(axis=0))
        theorie = raenge(dist[:, i, j])
        rho = theorie @ empirisch

        # Tabelle 19. Zeilen und Spalten der theoretischen Matrix gemeinsam vertauschen.
        rng = np.random.default_rng(20261104)
        null = np.empty((9999, 4))
        for k in range(9999):
            perm = np.arange(len(AUFGABEN))
            for s in schichten:
                perm[s] = rng.permutation(s)
            null[k] = raenge(dist[:, perm[i], perm[j]]) @ empirisch
        p = p_permutation(rho, null)
        js = theorie @ raenge(jensen_shannon(y, i, j))
        for k, m in enumerate(MODELLE):
            tab19.append(dict(gruppe=gruppe, paare=len(i), modell=m, rho=rho[k], p=p[k]))
            robust.append(dict(gruppe=gruppe, modell=m, rho_Jensen_Shannon=js[k]))
        for person in range(n):
            rest = np.delete(verschieden, person, axis=0)
            werte = theorie @ raenge(rest.mean(axis=0))
            ausschluss.append(
                dict(gruppe=gruppe, ausgelassen=person + 1, **dict(zip(MODELLE, werte)))
            )

    speichern("Tabelle_19", holm_je_gruppe(tab19, ["p"]))
    speichern("RSA_Jensen_Shannon", robust)
    speichern("RSA_Personenausschluss", ausschluss)


if __name__ == "__main__":
    rsa(matrix(brand()))
