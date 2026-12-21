"""Abschnitte 4.1 und 4.2. Einlesen und Codierung der Originaldaten."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

BASIS = Path(__file__).resolve().parents[1]
DATEN = BASIS / "daten"
QUANTOREN = "AEIOTD"
FIGUREN = {"1": ("AB", "BC"), "2": ("BA", "CB"), "3": ("AB", "CB"), "4": ("BA", "BC")}
AUFGABEN = [a + b + f for a, b, f in product(QUANTOREN, QUANTOREN, FIGUREN)]
TRADITIONELL = [a for a in AUFGABEN if not set(a) & set("TD")]
ANTWORTEN = [q + r for q in QUANTOREN for r in ("ac", "ca")] + ["NVC"]
CODE = {"All": "A", "No": "E", "Some": "I", "Some not": "O"}

# Brand et al. (2022, Tabelle 1) und Khemlani & Johnson-Laird (2012).
tabelle = pd.read_csv(BASIS / "loesungen.csv", index_col="aufgabe")
LOESUNGEN = {a: set(s.split("|")) for a, s in tabelle.antworten.items()}
G = np.array([a not in TRADITIONELL for a in AUFGABEN])
V = np.array(["NVC" not in LOESUNGEN[a] for a in AUFGABEN])


def codieren(d, aufgaben):
    optionen = ANTWORTEN if aufgaben == AUFGABEN else [r for r in ANTWORTEN if r[0] not in "TD"]
    if not d.aufgabe.isin(aufgaben).all() or not d.antwort.isin(optionen).all():
        raise ValueError("Unbekannte Aufgabe oder Antwort")
    if d.duplicated(["person", "aufgabe"]).any():
        raise ValueError("Mehrere Antworten pro Person und Aufgabe")
    d["generalisiert"] = (~d.aufgabe.isin(TRADITIONELL)).astype(int)
    d["valide"] = [int("NVC" not in LOESUNGEN[a]) for a in d.aufgabe]
    d["korrekt"] = [int(r in LOESUNGEN[a]) for a, r in zip(d.aufgabe, d.antwort)]
    d["nvc"] = (d.antwort == "NVC").astype(int)
    d["mehrheit"] = d.antwort.str.startswith(("T", "D")).astype(int)
    d["code"] = d.antwort.map(ANTWORTEN.index)
    return d


def original(dateiname, **optionen):
    pfad = DATEN / dateiname
    if not pfad.is_file():
        raise FileNotFoundError(f"Bitte die Originaldatei unter {pfad} ablegen.")
    return pd.read_csv(pfad, **optionen)


def brand():
    d = original("Ragni2021.csv", usecols=["id", "sequence", "enc_task", "enc_response"])
    d = d.rename(columns={"id": "person", "enc_task": "aufgabe", "enc_response": "antwort"})
    # AE4 ist bei participant_30 zweimal mit derselben Antwort eingetragen.
    d = d.sort_values(["person", "sequence", "aufgabe"]).drop_duplicates(
        ["person", "aufgabe", "antwort"]
    )
    d = codieren(d, AUFGABEN)
    if not d.groupby("person").size().eq(len(AUFGABEN)).all():
        raise ValueError("Unvollständige Aufgabenfolge im Datensatz von Brand et al.")
    d["quartil"] = 1 + d.groupby("person").cumcount() // 36
    # Dieselbe Reihenfolge wie in matrix(), damit die Energien zeilenweise passen.
    d["nummer"] = d.aufgabe.map(AUFGABEN.index)
    return d.sort_values(["person", "nummer"]).reset_index(drop=True)


def aufgabencode(text):
    (q, x, y), (r, u, v) = [teil.split(";") for teil in text.split("/")]
    figur = next(f for f, paar in FIGUREN.items() if paar == (x + y, u + v))
    return CODE[q] + CODE[r] + figur


def antwortcode(text):
    if text == "NVC":
        return text
    q, x, y = text.split(";")
    return CODE[q] + (x + y).lower()


def dames():
    kontrollgruppe = original("data_control.csv").assign(feedback=0)
    feedbackgruppe = original("data_1s.csv").assign(feedback=1)
    d = pd.concat([kontrollgruppe, feedbackgruppe], ignore_index=True).dropna(subset=["response"])
    d["person"] = d.id
    d["aufgabe"] = d.task.map(aufgabencode)
    d["antwort"] = d.response.map(antwortcode)
    return codieren(d[["person", "aufgabe", "antwort", "feedback"]].copy(), TRADITIONELL)


def matrix(d, variable="code", aufgaben=AUFGABEN):
    """Zeilen sind Personen, Spalten sind Aufgaben in fester Reihenfolge."""
    m = d.pivot(index="person", columns="aufgabe", values=variable)
    return m.reindex(columns=aufgaben).fillna(-1).to_numpy(int)
