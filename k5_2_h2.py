"""5.2. H2a und H2b mit und ohne Kontrolle der Korrektheit (Tabelle 15, Abbildung 8)."""

from funktionen.daten import G, brand, matrix
from funktionen.energie import KANTEN, MODELLE, alle_energien, bereichsmittel, energie
from funktionen.grafik import BLAU, ausgeben, komma, plt
from funktionen.statistik import speichern
import numpy as np
from scipy import stats


def partiell(werte):
    # Spalten 1–2 sind die Energien, Spalten 3–4 die Korrektheitsanteile.
    r = stats.rankdata(werte, axis=0)
    x = np.column_stack([np.ones(len(r)), r[:, 2:]])
    b = np.linalg.lstsq(x, r[:, :2], rcond=None)[0]
    residuen = r[:, :2] - x @ b
    return np.corrcoef(residuen.T)[0, 1]


def h2(d, y, energien):
    k1, k2 = bereichsmittel(matrix(d, "korrekt"))
    n = len(y)
    stichproben = np.random.default_rng(20261109).integers(0, n, (12000, n))
    zeilen = []
    for m in MODELLE:
        e1, e2 = bereichsmittel(energien[m])
        rho, p = stats.spearmanr(e1, e2)
        intern = KANTEN[m] & (G[:, None] == G[None, :])
        a, b = bereichsmittel(energie(y, m, intern))
        werte = np.column_stack([e1, e2, k1, k2])
        r = partiell(werte)
        df = n - 4
        t = r * np.sqrt(df / (1 - r * r))
        boot = [partiell(werte[s]) for s in stichproben]
        lo, hi = np.nanquantile(boot, [0.025, 0.975])
        zeilen.append(
            dict(
                modell=m,
                rho=rho,
                p_H2a=p,
                pearson=stats.pearsonr(e1, e2).statistic,
                rho_intern=stats.spearmanr(a, b).statistic,
                rho_korrektheit=stats.spearmanr(k1, k2).statistic,
                rho_E_K_trad=stats.spearmanr(e1, k1).statistic,
                rho_E_K_gen=stats.spearmanr(e2, k2).statistic,
                partiell=r,
                unten=lo,
                oben=hi,
                t=t,
                df=df,
                p_H2b=2 * stats.t.sf(abs(t), df),
            )
        )
    speichern("Tabelle_15", zeilen, ["p_H2a", "p_H2b"])


def streuung(energien):
    fig, achsen = plt.subplots(2, 2, figsize=(7, 7), layout="constrained")
    for ax, m in zip(achsen.flat, MODELLE):
        x, y = bereichsmittel(energien[m])
        gerade = np.poly1d(np.polyfit(x, y, 1))
        grenzen = np.array([0.8, 2.6])
        ax.plot(grenzen, grenzen, color="0.7", lw=1)
        ax.plot(grenzen, gerade(grenzen), "--", color="0.3", lw=1.3)
        ax.scatter(x, y, color=BLAU, s=30, alpha=0.85, edgecolor="white", lw=0.5)
        ticks = np.arange(0.8, 2.61, 0.4)
        ax.set(title=m, xticks=ticks, yticks=ticks, xlim=grenzen, ylim=grenzen, aspect="equal")
        ax.xaxis.set_major_formatter(komma(1))
        ax.yaxis.set_major_formatter(komma(1))
    fig.supxlabel("Mittlere Energie bei traditionellen Aufgaben")
    fig.supylabel("Mittlere Energie bei generalisierten Aufgaben")
    ausgeben(fig, 8)


if __name__ == "__main__":
    d = brand()
    y = matrix(d)
    energien = alle_energien(y)
    h2(d, y, energien)
    streuung(energien)
