"""Gemeinsame Funktionen der Kapitelskripte."""

import os

# Viele kleine Matrixprodukte in den Zufallstests.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
