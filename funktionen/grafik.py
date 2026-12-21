"""Abbildungen 8 bis 11 mit deutschen Achsenbeschriftungen."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

from .statistik import AUSGABE

BLAU = "#276fa3"
ORANGE = "#d57930"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11})


def komma(stellen):
    return FuncFormatter(lambda x, _: f"{x:.{stellen}f}".replace(".", ",").replace("-", "−"))


def ausgeben(fig, nummer):
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.25)
    AUSGABE.mkdir(exist_ok=True)
    pfad = AUSGABE / f"Abbildung_{nummer}.png"
    fig.savefig(pfad, dpi=300, bbox_inches="tight")
    print(f"Gespeichert unter {pfad}")
    plt.close(fig)
