"""5.3.3. Paarweise RSA-Modellvergleiche mit Bootstrap und Vorzeichenwechseltests (Tabelle 20)."""

from itertools import combinations

from funktionen.daten import brand, matrix
from funktionen.energie import MODELLE
from funktionen.rsa import aufgabenabstaende, holm_je_gruppe, paargruppen, raenge
from funktionen.statistik import speichern
import numpy as np


def modellvergleiche(y):
    dist = aufgabenabstaende()
    n = len(y)
    stichproben = np.random.default_rng(20261117).integers(0, n, (9999, n))
    tab20 = []

    for gruppe, (i, j) in paargruppen().items():
        verschieden = y[:, i] != y[:, j]
        empirisch = raenge(verschieden.mean(axis=0))
        theorie = raenge(dist[:, i, j])
        rho = theorie @ empirisch

        # Tabelle 20. Für alle Modelle gemeinsam Personen mit Zurücklegen ziehen.
        boot = np.array([theorie @ raenge(verschieden[s].mean(axis=0)) for s in stichproben])
        pro_person = raenge(verschieden) @ theorie.T
        for k, (u, v) in enumerate(combinations(range(4), 2)):
            d = rho[u] - rho[v]
            db = boot[:, u] - boot[:, v]
            lo, hi = np.quantile(db, [0.025, 0.975])
            extrem = np.abs(db - db.mean()) >= abs(d) - 1e-15
            # Ergänzender Test der individuellen Differenzen mit getrennten Zufallsfolgen.
            start = 20262104 if gruppe == "alle" else 20262122
            rng = np.random.default_rng(start + k)
            diff = pro_person[:, u] - pro_person[:, v]
            null_diff = rng.choice([-1, 1], (99999, n)) @ diff / n
            p_sign = (1 + (np.abs(null_diff) >= abs(diff.mean()) - 1e-15).sum()) / 100000
            tab20.append(
                dict(
                    gruppe=gruppe,
                    vergleich=MODELLE[u] + "-" + MODELLE[v],
                    delta_rho=d,
                    unten=lo,
                    oben=hi,
                    p=(1 + extrem.sum()) / 10000,
                    mittlere_differenz_personen=diff.mean(),
                    p_vorzeichen=p_sign,
                )
            )

    speichern("Tabelle_20", holm_je_gruppe(tab20, ["p", "p_vorzeichen"]))


if __name__ == "__main__":
    modellvergleiche(matrix(brand()))
