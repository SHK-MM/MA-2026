"""5.1.1. Antwortanteile und gepaarter NVC-Vergleich (Tabelle 11)."""

from funktionen.daten import brand
from funktionen.kontraste import kovarianz, wald
from funktionen.statistik import speichern
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.api import families


def anteile(d):
    """Tabelle 11. Marginale Unterschiede in Prozentpunkten."""
    zeilen = []
    for merkmal in ["nvc", "mehrheit", "korrekt"]:
        fit = smf.glm(
            merkmal + " ~ generalisiert * valide + C(person)", d, family=families.Binomial()
        ).fit()
        cov = kovarianz(fit, d)
        for v in (0, 1):
            # Jede Person bearbeitete alle Aufgaben. Dadurch sind in jeder
            # Zelle alle Personen beim Mitteln der Vorhersagen gleich gewichtet.
            anteil, gradient = [], []
            for g in (0, 1):
                maske = (d.generalisiert == g) & (d.valide == v)
                p = fit.predict()[maske]
                x = fit.model.exog[maske]
                anteil.append(100 * p.mean())
                gradient.append(100 * ((p * (1 - p)) @ x) / len(p))
            test = wald(anteil[1] - anteil[0], gradient[1] - gradient[0], cov)
            zeilen.append(
                dict(
                    merkmal=merkmal,
                    valide=v,
                    traditionell=anteil[0],
                    generalisiert=anteil[1],
                    **test,
                )
            )
    # Für invalide Aufgaben ist Korrektheit identisch mit NVC.
    speichern("Tabelle_11", zeilen, ["p"])
    nvc = d[d.valide == 0].groupby(["person", "generalisiert"]).nvc.mean().unstack()
    test = stats.ttest_rel(nvc[1], nvc[0])
    speichern("NVC_invalide_gepaart", [dict(t=test.statistic, df=test.df, p=test.pvalue)])


if __name__ == "__main__":
    anteile(brand())
