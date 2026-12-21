"""Kapitel 3 und Abschnitt 4.3. Distanzen, Nachbarschaften und lokale 2-Energie."""

from functools import lru_cache

import networkx as nx
import numpy as np

from .daten import ANTWORTEN, AUFGABEN, G, TRADITIONELL

MODELLE = ["M1", "M2", "M3", "M4"]
FIGURBITS = {"1": "11", "2": "10", "3": "01", "4": "00"}


def hamming(x, y):
    return sum(a != b for a, b in zip(x, y))


def quantoren(modell, alpha=0.5):
    if modell in ("M0", "M1", "M2"):
        bits = {"A": "110", "E": "100", "I": "010", "O": "000"}
        if modell == "M1":
            bits.update(T="011", D="001")
        if modell == "M2":
            bits.update(T="111", D="101")
        return {a: {b: hamming(bits[a], bits[b]) for b in bits} for a in bits}

    graph = nx.Graph()
    for a, b in ["AE", "AI", "EO", "IO", "TD", "AT", "ED", "IT", "OD"]:
        laenge = 1
        if modell == "M4":
            if a + b in ("AT", "ED"):
                laenge = 1 - alpha
            if a + b in ("IT", "OD"):
                laenge = alpha
        graph.add_edge(a, b, weight=laenge)
    return dict(nx.all_pairs_dijkstra_path_length(graph))


def aufgabendistanzen(modell):
    q = quantoren(modell)
    aufgaben = TRADITIONELL if modell == "M0" else AUFGABEN

    def distanz(a, b):
        return q[a[0]][b[0]] + q[a[1]][b[1]] + hamming(FIGURBITS[a[2]], FIGURBITS[b[2]])

    return np.array([[distanz(a, b) for b in aufgaben] for a in aufgaben])


@lru_cache
def antwortdistanzen(modell, alpha=0.5):
    q = quantoren(modell, alpha)

    def distanz(a, b):
        if a == b:
            return 0
        if a == "NVC":
            return 1 + q["O"][b[0]]
        if b == "NVC":
            return 1 + q["O"][a[0]]
        return q[a[0]][b[0]] + 2 * (a[1:] != b[1:])

    # In M0 werden nur die neun traditionellen Optionen indiziert.
    optionen = [a for a in ANTWORTEN if a == "NVC" or a[0] in q]
    return np.array([[distanz(a, b) for b in optionen] for a in optionen], float)


# M4 behält bei allen Werten von Alpha die direkten Kanten von M3.
DISTANZEN = {m: aufgabendistanzen(m) for m in ["M0"] + MODELLE}
KANTEN = {m: dist == 1 for m, dist in DISTANZEN.items()}
KANTEN["M4"] = KANTEN["M3"]


def energie(y, modell, kanten=None, alpha=0.5, quartil=None):
    """y enthält Antwortcodes je Person und Aufgabe. -1 bedeutet fehlend."""
    if kanten is None:
        kanten = KANTEN[modell]
    d2 = antwortdistanzen(modell, alpha) ** 2
    if modell == "M0":
        y = np.where(y == ANTWORTEN.index("NVC"), len(d2) - 1, y)

    # Pro Kante die quadrierte Antwortdistanz berechnen. Die Kanten
    # stehen nach Ausgangsaufgabe sortiert, daher gruppiert reduceat je Aufgabe.
    i, j = np.where(kanten)
    start = np.flatnonzero(np.r_[True, i[1:] != i[:-1]])
    abstand = d2[y[:, i], y[:, j]]
    if quartil is None and (y >= 0).all():
        return np.sqrt(np.add.reduceat(abstand, start, axis=1) / kanten.sum(axis=1))

    nutzbar = (y[:, i] >= 0) & (y[:, j] >= 0)
    if quartil is not None:
        nutzbar &= quartil[:, i] == quartil[:, j]
    anzahl = np.add.reduceat(nutzbar, start, axis=1, dtype=int)
    summe = np.add.reduceat(abstand * nutzbar, start, axis=1)
    return np.sqrt(summe / np.where(anzahl > 0, anzahl, np.nan))


def alle_energien(y):
    """Energie je Person und Aufgabe für die vier Erweiterungen."""
    return {m: energie(y, m) for m in MODELLE}


def bereichsmittel(e):
    return e[:, ~G].mean(axis=1), e[:, G].mean(axis=1)
