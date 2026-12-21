"""5.1.2. H1 mit festen Personeneffekten und gekreuzten Zufallseffekten (Tabellen 12 und 13)."""

from funktionen.daten import brand, matrix
from funktionen.energie import MODELLE, bereichsmittel, energie
from funktionen.kontraste import beide_kontraste, wald
from funktionen.statistik import speichern
import numpy as np
import statsmodels.formula.api as smf


def mixed(d):
    # Eine gemeinsame Gruppe mit zwei gekreuzten zufälligen Interzepten.
    modell = smf.mixedlm(
        "energie ~ generalisiert * valide",
        d,
        groups=np.ones(len(d)),
        re_formula="0",
        vc_formula={"person": "0+C(person)", "aufgabe": "0+C(aufgabe)"},
        use_sparse=True,
    )
    fit = modell.fit(reml=True, method="lbfgs")
    b = fit.fe_params
    c = np.array([0, 1, 0, 0.5])
    test = wald(c @ b, c, fit.cov_params().loc[b.index, b.index].to_numpy())
    return dict(
        invalide=b["generalisiert"], valide=b["generalisiert"] + b["generalisiert:valide"], **test
    )


def h1(d):
    y = matrix(d)
    tab12, tab13 = [], []
    for m in MODELLE:
        e = energie(y, m)
        trad, gen = bereichsmittel(e)
        daten = d.assign(energie=e.ravel())
        tab12.append(
            dict(
                modell=m,
                traditionell=trad.mean(),
                generalisiert=gen.mean(),
                **beide_kontraste(daten),
            )
        )
        tab13.append(dict(modell=m, **mixed(daten)))
    speichern("Tabelle_12", tab12, ["p_gewichtet"])
    speichern("Tabelle_13", tab13, ["p"])


if __name__ == "__main__":
    h1(brand())
