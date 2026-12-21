"""5.4.1. H3a mit Gruppenvergleich, Effektstärke und Sensitivitätsanalyse (Tabelle 21)."""

from funktionen.feedback import feedbackdaten
from funktionen.statistik import speichern
import numpy as np
from scipy import stats


def gruppenvergleich(d):
    # H3a. Jede Person erhält dasselbe Gewicht, auch bei fehlenden Antworten.
    d = d.assign(vollstaendig=d.energie.where(d.nachbarn == 6))
    personen = (
        d.groupby(["feedback", "person"])
        .agg(
            antworten=("antwort", "size"),
            energie=("energie", "mean"),
            korrekt=("korrekt", "mean"),
            nvc=("nvc", "mean"),
            vollstaendig=("vollstaendig", "mean"),
        )
        .reset_index()
    )
    tab21 = []
    for gruppe, x in personen.groupby("feedback"):
        tab21.append(
            dict(
                feedback=gruppe,
                personen=len(x),
                antworten=x.antworten.sum(),
                mittel=x.energie.mean(),
                sd=x.energie.std(),
                korrekt_prozent=100 * x.korrekt.mean(),
                nvc_prozent=100 * x.nvc.mean(),
            )
        )
    speichern("Tabelle_21", tab21)

    mit = personen.feedback == 1
    a = personen.loc[mit, "energie"].to_numpy()
    b = personen.loc[~mit, "energie"].to_numpy()
    test = stats.ttest_ind(a, b, equal_var=False)
    lo, hi = test.confidence_interval()
    n = len(personen)
    sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (n - 2))
    g = (a.mean() - b.mean()) / sd * (1 - 3 / (4 * n - 9))

    # Bei jeder Neuzuordnung der Personen die Welch-Statistik neu berechnen.
    rng = np.random.default_rng(20261018)
    y = personen.energie.to_numpy()
    extrem = 0
    for _ in range(19999):
        gruppe = np.zeros(n, dtype=bool)
        gruppe[rng.choice(n, len(a), replace=False)] = True
        x1, x0 = y[gruppe], y[~gruppe]
        se = np.sqrt(x1.var(ddof=1) / len(x1) + x0.var(ddof=1) / len(x0))
        extrem += abs((x1.mean() - x0.mean()) / se) >= abs(test.statistic)

    v1 = personen.loc[mit, "vollstaendig"].dropna()
    v0 = personen.loc[~mit, "vollstaendig"].dropna()
    komplett = stats.ttest_ind(v1, v0, equal_var=False)
    speichern(
        "H3a",
        [
            dict(
                delta=a.mean() - b.mean(),
                unten=lo,
                oben=hi,
                t=test.statistic,
                df=test.df,
                p=test.pvalue,
                hedges_g=g,
                p_permutation=(extrem + 1) / 20000,
                delta_vollstaendig=v1.mean() - v0.mean(),
                p_vollstaendig=komplett.pvalue,
            )
        ],
    )


if __name__ == "__main__":
    gruppenvergleich(feedbackdaten())
