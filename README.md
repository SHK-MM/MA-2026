# Antwortvariabilität beim syllogistischen Schlussfolgern

## Einrichtung

Die Pakete einmalig im Projektordner mit Python 3.13.5 installieren.

```bash
python -m pip install -r requirements.txt
```

Die benötigten Originaldateien liegen in `daten/`

## Ausführung

Die verwendeten Skripte sind nach Kapiteln der Arbeit geordnet und eigenständig ausführbar. Tabellen und Abbildungen werden in `ergebnisse/` gespeichert.

Beispiel für die α-Sensitivität von M4

```bash
python k5_3_2_alpha.py
```

| Abschnitt | Skript | Ausgabe |
| --- | --- | --- |
| 4.2–4.3 | [k4_pruefungen.py](k4_pruefungen.py) | Logik und M0 prüfen (optional) |
| 5.1.1 | [k5_1_1_antwortanteile.py](k5_1_1_antwortanteile.py) | Tab. 11, NVC-Vergleich |
| 5.1.2 | [k5_1_2_h1.py](k5_1_2_h1.py) | Tab. 12–13 |
| 5.1.3 | [k5_1_3_nachbarschaft.py](k5_1_3_nachbarschaft.py) | Tab. 14 |
| 5.2 | [k5_2_h2.py](k5_2_h2.py) | Tab. 15, Abb. 8 |
| 5.3.1 | [k5_3_1_permutation.py](k5_3_1_permutation.py) | Tab. 16–17 |
| 5.3.2 | [k5_3_2_alpha.py](k5_3_2_alpha.py) | Tab. 18, Abb. 9 |
| 5.3.3 | [k5_3_3a_rsa.py](k5_3_3a_rsa.py) | Tab. 19, Robustheitsprüfungen |
| 5.3.3 | [k5_3_3b_modellvergleiche.py](k5_3_3b_modellvergleiche.py) | Tab. 20 |
| 5.3.3 | [k5_3_3c_quantorwechsel.py](k5_3_3c_quantorwechsel.py) | Kontextgleiche Quantorvergleiche |
| 5.3.4 | [k5_3_4_zeitverlauf.py](k5_3_4_zeitverlauf.py) | Quartilsvergleich, Abb. 10 |
| 5.4.1 | [k5_4_1_h3a.py](k5_4_1_h3a.py) | Tab. 21, Gruppenvergleich |
| 5.4.2 | [k5_4_2_h3b.py](k5_4_2_h3b.py) | Tab. 22 |
| 5.4.3 | [k5_4_3_h3c.py](k5_4_3_h3c.py) | Feedbackkontraste, Interaktion, Abb. 11 |
