"""5.3.2. Sensitivität von M4 über alle 19 α-Werte (Tabelle 18, Abbildung 9)."""

from funktionen.daten import brand, matrix
from funktionen.energie import bereichsmittel, energie
from funktionen.grafik import BLAU, ORANGE, ausgeben, komma, plt
from funktionen.kontraste import beide_kontraste
from funktionen.statistik import speichern
import numpy as np
from scipy import stats


def sensitivitaet(d, y):
    zeilen = []
    for alpha in np.arange(1, 20) / 20:
        e = energie(y, "M4", alpha=alpha)
        rho = stats.spearmanr(*bereichsmittel(e)).statistic
        zeilen.append(dict(alpha=alpha, rho=rho, **beide_kontraste(d.assign(energie=e.ravel()))))
    return speichern("Tabelle_18", zeilen)


def alpha(t):
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    ax.axhline(0, color="0.4", lw=1)
    ax.axvline(0.5, color="0.4", ls=":")
    for name, farbe, stil in [("ungewichtet", ORANGE, "s--"), ("gewichtet", BLAU, "o-")]:
        ax.plot(t.alpha, t["delta_" + name], stil, color=farbe, ms=4, label=name.capitalize())
        ax.fill_between(t.alpha, t["unten_" + name], t["oben_" + name], color=farbe, alpha=0.16)
    ax.set(
        xlabel="Position der Mehrheitsquantoren (α)",
        xticks=np.arange(0, 1.01, 0.1),
        ylabel="Energiedifferenz\n(generalisiert − traditionell)",
    )
    ax.xaxis.set_major_formatter(komma(1))
    ax.yaxis.set_major_formatter(komma(2))
    ax.legend(frameon=False)
    ausgeben(fig, 9)


if __name__ == "__main__":
    d = brand()
    werte = sensitivitaet(d, matrix(d))
    alpha(werte)
