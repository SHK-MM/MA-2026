"""5.3.4. Lokale Energie innerhalb der Bearbeitungsquartile (Abbildung 10)."""

from funktionen.daten import brand, matrix
from funktionen.energie import MODELLE, energie
from funktionen.grafik import BLAU, ausgeben, komma, plt
from funktionen.statistik import speichern
import numpy as np
from scipy import stats


def zeitverlauf(d, y):
    quartil = matrix(d, "quartil")
    zeilen, tests = [], []
    for m in MODELLE:
        e = energie(y, m, quartil=quartil)
        mittel = []
        for q in range(1, 5):
            person = np.nanmean(np.where(quartil == q, e, np.nan), axis=1)
            mittel.append(person)
            lo, hi = stats.t.interval(
                0.95, len(person) - 1, loc=person.mean(), scale=stats.sem(person)
            )
            zeilen.append(dict(modell=m, quartil=q, mittel=person.mean(), unten=lo, oben=hi))
        test = stats.ttest_rel(mittel[3], mittel[0])
        tests.append(
            dict(
                modell=m,
                delta=(mittel[3] - mittel[0]).mean(),
                t=test.statistic,
                df=test.df,
                p=test.pvalue,
            )
        )
    speichern("Zeit_Q4_minus_Q1", tests, ["p"])
    return speichern("Zeit_Quartile", zeilen)


def quartile(t):
    fig, achsen = plt.subplots(2, 2, figsize=(8, 5.5), layout="constrained")
    for ax, m in zip(achsen.flat, MODELLE):
        q = t[t.modell == m]
        fehler = [q.mittel - q.unten, q.oben - q.mittel]
        ax.errorbar(q.quartil, q.mittel, yerr=fehler, fmt="o-", color=BLAU, capsize=4)
        ax.set(title=m, xticks=[1, 2, 3, 4], xlim=(0.7, 4.3), ylim=(0.9, 1.94))
        ax.yaxis.set_major_formatter(komma(1))
    fig.supxlabel("Bearbeitungsquartil")
    fig.supylabel("Mittlere lokale 2-Energie")
    ausgeben(fig, 10)


if __name__ == "__main__":
    d = brand()
    werte = zeitverlauf(d, matrix(d))
    quartile(werte)
