"""4.2 und 4.3. Normative Lösungen und Rechenbeispiel zu M0."""

from itertools import product

from funktionen.daten import ANTWORTEN, AUFGABEN, FIGUREN, LOESUNGEN, TRADITIONELL
from funktionen.energie import antwortdistanzen, energie, hamming
import numpy as np
from scipy.optimize import linprog


def pruefe_logik():
    """Eine Konklusion folgt genau dann, wenn es kein Gegenbeispiel gibt."""
    # Unbekannte sind die Häufigkeiten der sieben nichtleeren Venn-Regionen.
    mengen = dict(zip("ABC", np.array(list(product([0, 1], repeat=3))[1:]).T))
    existenz = [(-m, -1) for m in mengen.values()]

    def bedingung(q, richtung):
        # Jede Zeile hat die Form Koeffizienten @ Häufigkeiten <= Grenze.
        x, y = [mengen[b] for b in richtung.upper()]
        ja, nein = x * y, x * (1 - y)
        return {
            "A": (nein, 0),
            "E": (ja, 0),
            "I": (-ja, -1),
            "O": (-nein, -1),
            "T": (nein - ja, -1),
            "D": (ja - nein, -1),
        }[q]

    for a, b, f in AUFGABEN:
        links, rechts = FIGUREN[f]
        regeln = existenz + [bedingung(a, links), bedingung(b, rechts)]
        gueltig = set()
        for antwort in ANTWORTEN[:-1]:
            k, grenze = bedingung(antwort[0], antwort[1:])
            # Negierte Konklusion. Strikte Unterschiede entsprechen mindestens
            # einer Einheit, da sich rationale Lösungen ganzzahlig skalieren lassen.
            A, B = zip(*(regeln + [(-k, -grenze - 1)]))
            test = linprog(np.zeros(7), A_ub=A, b_ub=B, bounds=(0, None))
            if test.status == 2:
                gueltig.add(antwort)
            elif not test.success:
                raise RuntimeError(test.message)
        if (gueltig or {"NVC"}) != LOESUNGEN[a + b + f]:
            raise ValueError(f"Abweichende Lösungen für {a + b + f}")


def pruefe_m0():
    """Tabelle 5 und Beispiel aus Abschnitt 2.2.3."""
    bits = ["1110", "1101", "1010", "1001", "0110", "0101", "0010", "0001", "0000"]
    np.testing.assert_equal(antwortdistanzen("M0"), [[hamming(a, b) for b in bits] for a in bits])
    beispiel = {
        "AI1": "Iac",
        "II1": "Iac",
        "EI1": "Oac",
        "AA1": "Aac",
        "AO1": "Oac",
        "AI3": "NVC",
        "AI2": "Ica",
    }
    y = np.full((1, len(TRADITIONELL)), -1)
    for a, r in beispiel.items():
        y[0, TRADITIONELL.index(a)] = ANTWORTEN.index(r)
    np.testing.assert_allclose(energie(y, "M0")[0, TRADITIONELL.index("AI1")], np.sqrt(11 / 6))


if __name__ == "__main__":
    pruefe_logik()
    pruefe_m0()
    print("Normative Lösungen, Antwortdistanzen und Rechenbeispiel zu M0 geprüft.")
