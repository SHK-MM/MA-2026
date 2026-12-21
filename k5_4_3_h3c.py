"""5.4.3. H3c zur Interaktion von Feedback und Validität (Abbildung 11)."""

from funktionen.feedback import feedbackdaten, fit, kontrast
from funktionen.grafik import BLAU, ausgeben, komma, plt
from funktionen.statistik import speichern


def interaktion(d):
    # H3c. Der Haupteffekt der Validität steckt in den Aufgabeneffekten.
    modell = fit(d, " + feedback:valide")
    terme = {
        "invalide": "feedback",
        "valide": "feedback + feedback:valide",
        "Interaktion": "feedback:valide",
    }
    return speichern("H3c", [dict(effekt=k, **kontrast(modell, v)) for k, v in terme.items()])


def validitaet(t):
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    d = t.iloc[:2]
    ax.axhline(0, color="0.4", lw=1)
    ax.errorbar([0, 1], d.b, yerr=[d.b - d.unten, d.oben - d.b], fmt="o", color=BLAU, capsize=6)
    ax.set_xticks([0, 1], ["Invalide Aufgaben", "Valide Aufgaben"])
    ax.set(xlim=(-0.5, 1.5), ylim=(-0.31, 0.025), ylabel="Energiedifferenz\n(mit − ohne Feedback)")
    ax.yaxis.set_major_formatter(komma(2))
    ausgeben(fig, 11)


if __name__ == "__main__":
    werte = interaktion(feedbackdaten())
    validitaet(werte)
