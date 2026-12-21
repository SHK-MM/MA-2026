"""5.4.2. H3b mit festen Aufgabeneffekten, Korrektheit und NVC (Tabelle 22)."""

from funktionen.feedback import feedbackdaten, fit, kontrast
from funktionen.statistik import speichern


def regressionen(d):
    # H3b. Feste Aufgabeneffekte in allen vier Modellen.
    tab22 = []
    for name, zusatz in {
        "F1": "",
        "F2": " + korrekt",
        "F3": " + nvc",
        "F4": " + korrekt + nvc",
    }.items():
        tab22.append(dict(modell=name, **kontrast(fit(d, zusatz), "feedback")))
    speichern("Tabelle_22", tab22)


if __name__ == "__main__":
    regressionen(feedbackdaten())
