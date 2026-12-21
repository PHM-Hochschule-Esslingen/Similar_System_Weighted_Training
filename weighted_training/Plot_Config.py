"""
Autor: Marcel Braig
Version: 1.0
Datum: 14.12.2026
Zentrale Konfigurationsdatei für Matplotlib-Grafiken.
Definiert einheitliche Schriftgrößen, Schriftarten und Figurenbreiten,
um eine konsistente Darstellung in LaTeX-Dokumenten zu gewährleisten.
Unterstützt einspaltige und zweispaltige Layouts.
"""


import matplotlib as mpl
import matplotlib.pyplot as plt

# Abbildungsgrößen aus dem LaTeX-Dokument (\the\columnwidth, \the\textwidth in pt)

# Umrechnen: Zoll = pts / 72.27
COLUMN_WIDTH_IN = 252/72.27  # einspaltig (~252 pt)
TEXT_WIDTH_IN   = 516/72.27  # volle Textbreite (~516 pt)

FIGURE_WIDTHS = {
    "column": COLUMN_WIDTH_IN,
    "page":   TEXT_WIDTH_IN,
}

# rcParams
FONT_SIZE       = 8  # Basisschriftgröße wie im LaTeX-Dokument
AXES_TITLE_SIZE = 9    # Schriftgröße des Achsentitels (z.B. "Ergebnisse")
AXES_LABEL_SIZE = 8    # Schriftgröße der Achsenbeschriftungen (z.B. "Zeit [s]")
TICK_SIZE       = 7    # Schriftgröße der Achsenwerte (z.B. "0, 1, 2, ...")
LEGEND_SIZE     = 7    # Schriftgröße der Legende

RC_PARAMS = {
    # Schrift
    "text.usetex": True,  # Text mit LaTeX rendern
    "font.family": "serif",
    "font.serif":  ["Times New Roman"],
    "font.size":         FONT_SIZE,       # Basisschriftgröße für alle Texte
    "axes.titlesize":    AXES_TITLE_SIZE, # Schriftgröße des Achsentitels
    "axes.labelsize":    AXES_LABEL_SIZE, # Schriftgröße der Achsenbeschriftungen
    "xtick.labelsize":   TICK_SIZE,       # Schriftgröße der x-Achsenwerte
    "ytick.labelsize":   TICK_SIZE,       # Schriftgröße der y-Achsenwerte
    "legend.fontsize":   LEGEND_SIZE,     # Schriftgröße der Legende
    "figure.titlesize":  AXES_TITLE_SIZE, # Schriftgröße des Gesamttitels (suptitle)
    # Linien & Layout
    "axes.linewidth":    0.5, # Dicke der Achsenrahmenlinien
    "grid.linewidth":    0.5,  # Dicke der Gitterlinien
    "lines.linewidth":   1.2,  # Dicke der Plotlinien (z.B. bei ax.plot)
    "patch.linewidth":   0.8,  # Umrandung von Flächen
    # Ausgabe
    "figure.dpi":        150,          # Auflösung bei der Darstellung am Bildschirm
    "savefig.dpi":       300,  # Auflösung beim Speichern
    # savefig.bbox bleibt None, damit die Schriftgröße im LaTeX-Dokument stimmt
}

def apply():
    """RC-Parameter global anwenden. Zu Beginn jedes Skripts einmal aufrufen."""
    mpl.rcParams.update(RC_PARAMS)

def fig(layout="column", height=None, **kwargs):
    """
    Erstelle eine Abbildung mit standardisierter Größe.

    Parameter
    ----------
    layout : "column“ | "page"
        "column“ -> Breite einer einzelnen Spalte
        "page“   -> volle Textbreite (beide Spalten)
    height : float, optional
        Überschreibt die Standardhöhe (in Zoll).

    Rückgabewerte
    -------
    fig, ax   (oder fig, wenn Sie Subplots-kwargs übergeben)
    """
    w = FIGURE_WIDTHS[layout]
    h = height if height is not None else mpl.rcParams["figure.figsize"][1]
    return plt.subplots(figsize=(w, h), **kwargs)