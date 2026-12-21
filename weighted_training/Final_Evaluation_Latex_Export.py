"""
Autor: Marcel Braig
Version: 5.0
Datum: 14.12.2026
Funktionen zur automatisierten Erzeugung von LaTeX-Tabellen und Balkendiagrammen
aus den finalen Auswertungsergebnissen. Unterstützt Klassifikation und Regression
sowie die Darstellung über alle Domänen und separat pro Domäne.
"""

# LaTeX-Tabellenerzeugung

import numpy as np
import os
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory
import Plot_Config as pc
pc.apply()


def _config_to_approach(config):
    """
    Ordnet einen Konfigurationsnamen (z. B. 'MLP_DANN_...' oder 'CNN_onlyInitTrain_trainOnT_...') einem Approach-
    Schlüssel zu: "DANN", "TransST", "T", "S", "ST" oder None (unbekannt).

    Parameter:
    - config (str): Konfigurationsbezeichner aus den Ergebnisordnern.

    Rückgabe:
    - (str | None): Approach-Schlüssel oder None bei unbekannter Konfiguration.
    """

    if "DANN" in config:
        return "DANN"
    if "RetrainAndFinetune" in config or "Retrain" in config or "Finetune" in config:
        return "TransST"
    if "onlyInitTrain_trainOnT" in config:
        return "T"
    if "onlyInitTrain_trainOnS" in config:
        return "S"
    if "onlyInitTrain_trainOnA" in config:
        return "ST"

    return None  # unbekannt


def _config_to_net_type(config):
    """
    Extrahiert den Netztyp aus einem Konfigurationsstring (erstes Token vor "_").

    Parameter:
    - config (str): Konfigurationsbezeichner.

    Rückgabe:
    - (str): Netztyp, z. B. "MLP", "CNN", "TCN", "LSTM" oder "GRU".
    """

    return config.split("_")[0]  # MLP, CNN, TCN, LSTM, …


def _fmt(val, decimals=2):
    """
    Formatiert einen Gleitkommazahlenwert auf eine feste Anzahl Dezimalstellen.

    Parameter:
    - val (float): Zu formatierender Wert.
    - decimals (int): Anzahl der Dezimalstellen.

    Rückgabe:
    - (str): Formatierter String.
    """

    return f"{val:.{decimals}f}"


def _approach_display(config, return_lines=False, simMeasDisplay=None):
    """
    Generiert den Anzeigenamen einer Konfiguration im Format "{TTrP} {NetType}~${Approach}$", ggf. mit LaTeX-
    Formatierung für Gewichtungs-Ansätze (wTrain).

    Parameter:
    - config (str): Konfigurationsbezeichner.
    - return_lines (bool): True -> Liste mit ein oder zwei Strings; False -> einzelner String.

    Rückgabe:
    - (str | list[str]): Anzeigename.
    """

    netType = _config_to_net_type(config)
    approachKey = _config_to_approach(config)
    ttrp = config.split("_TTrP")[-1] if "_TTrP" in config else ""

    # w-Logik und Zusatz-Term extrahieren
    if "wTrain" in config:
        # Extrahiert Text zwischen 'wTrain' und '_TTrP'
        extra = config.split("wTrain")[1].split("_TTrP")[0].strip()
        if simMeasDisplay:
            extra = " ".join(simMeasDisplay.get(w, w) for w in extra.split())
        display_approach = f"w{approachKey} {extra}"
        is_long = True
    else:
        display_approach = approachKey
        is_long = False

    # Sichtbare Leerzeichen im Math-Mode (\ )
    if is_long:
        for kw in ("elastic", "lock", "nonsequential", "pattern"):
            display_approach = display_approach.replace(f" {kw} ", rf"\ {kw}\ ")

    if return_lines:
        if is_long:
            # Trennt Basisname und den Rest auf zwei Strings auf
            return [f"{ttrp} {netType}", f"\\small ${display_approach}$"]
        else:
            # Bei kurzen Ansätzen bleibt es auf einer Zeile
            return [f"{ttrp} {netType}~${display_approach}$"]
    else:
        return f"{ttrp} {netType}~${display_approach}$"


def _approach_sort_key(config):
    """
    Erzeugt einen Sortierschlüssel für Konfigurationsnamen, der LaTeX-Escape-Sequenzen ("\\ ") (siehe
    _approach_display) in normale Leerzeichen übersetzt, damit die alphabetische Sortierung korrekt funktioniert.

    Parameter:
    - config (str): Konfigurationsbezeichner.

    Rückgabe:
    - (str): Normalisierter Anzeigename für die Sortierung.
    """

    return _approach_display(config, return_lines=False).replace(r"\ ", " ")


def _is_best(config, metric, netType, bestNet):
    """
    Prüft, ob eine Konfiguration zu den besten Netzen für die gegebene Metrik und den gegebenen Netztyp gehört
    (über alle TTrP-Stufen hinweg).

    Parameter:
    - config (str): Konfigurationsbezeichner.
    - metric (str): Metrikname.
    - netType (str): Netztyp.
    - bestNet (dict): Ausgabe von wilcoxon_test_helper (bestNet).

    Rückgabe:
    - (bool): True, wenn die Konfiguration zu den besten Netzen gehört.
    """

    if metric not in bestNet:
        return False
    if netType not in bestNet[metric]:
        return False
    for ttrp in bestNet[metric][netType]:
        if config in bestNet[metric][netType][ttrp]:
            return True
    return False


def _is_not_sig_worse(config, metric, netType, notSigWorse):
    """
    Prüft, ob eine Konfiguration NICHT signifikant schlechter als das beste Netz ist (gemäß Wilcoxon Signed-Rank
    Test).

    Parameter:
    - config (str): Konfigurationsbezeichner.
    - metric (str): Metrikname.
    - netType (str): Netztyp.
    - notSigWorse (dict): Ausgabe von wilcoxon_test_helper (notSigWorse).

    Rückgabe:
    - (bool): True, wenn die Konfiguration nicht signifikant schlechter ist.
    """

    if metric not in notSigWorse:
        return False
    if netType not in notSigWorse[metric]:
        return False
    for ttrp in notSigWorse[metric][netType]:
        if config in notSigWorse[metric][netType][ttrp]:
            return True
    return False


def _wrap_val(valStr, isBold, isUnderline):
    """
    Umschließt einen formatierten Wert-String mit LaTeX-Formatierung textbf oder underline je nach übergebenem
    Flag.

    Parameter:
    - valStr (str): Bereits formatierter Zahlenwert-String.
    - isBold (bool): Wert fett darstellen (bestes Netz).
    - isUnderline (bool): Wert unterstreichen (nicht signifikant schlechter, aber nicht bestes).

    Rückgabe:
    - (str): Formatierter LaTeX-String.
    """

    s = valStr
    if isBold:
        s = r"\textbf{" + s + "}"
    elif isUnderline:
        s = r"\underline{" + s + "}"
    return s


def _get_latex_header():
    """
    Gibt den LaTeX-Dokumenten-Header als Liste von Strings zurück.

    Parameter:
    - (keine).

    Rückgabe:
    - list[str]: LaTeX-Präambel-Zeilen bis \begin{document}.
    """

    return [
        r"\documentclass{article}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[T1]{fontenc}",
        r"\usepackage{booktabs}",
        r"\usepackage{xltabular}    % Kombiniert tabularx mit longtable für Seitenumbrüche",
        r"\usepackage[table]{xcolor}",
        r"\usepackage{amsmath}",
        r"\usepackage{array}",
        r"\usepackage{arydshln}",
        r"\usepackage{multirow}",
        r"\usepackage[a4paper, margin=2cm]{geometry} % Bessere Seitenausnutzung",
        r"",
        r"\setlength{\LTcapwidth}{\textwidth} % Caption über die volle Tabellenbreite",
        r"",
        r"\newcolumntype{R}{>{\raggedleft\arraybackslash}X}",
        r"\newcolumntype{L}{>{\raggedright\arraybackslash}X}",
        r"\newcolumntype{C}{>{\centering\arraybackslash}X}",  # Zentrierte X-Spalte für Kennzahlen
        r"",
        r"\begin{document}",
        r"\noindent\textbf{\textcolor{red}{ACHTUNG, diese Datei muss 2--3 Mal kompiliert werden, bis die Spaltenbreiten konvergieren!}}\par\vspace{1em}",
        r""
    ]


def _get_latex_footer():
    """
    Gibt den abschließenden LaTeX-Dokumenten-Footer zurück.

    Parameter:
    - (keine).

    Rückgabe:
    - list[str]: LaTeX-Abschlusszeilen (\end{document}).
    """

    return [r"", r"\end{document}"]


def _get_ttrp_val(config):
    """
    Extrahiert den numerischen TTrP-Wert (Target-Trainingsdaten-Anteil) aus dem Konfigurationsnamen.

    Parameter:
    - config (str): Konfigurationsbezeichner.

    Rückgabe:
    - (float): TTrP-Wert oder 0.0, wenn kein TTrP-Wert gefunden wird.
    """

    if "_TTrP" in config:
        try:
            return float(config.split("_TTrP")[-1])
        except ValueError:
            return 0.0
    return 0.0


# Tabelle über alle Domänen (Mittelwert ± Standardabweichung)

def generate_latex_table_allDomains(allnetMeanDict, allnetStdDict, bestNetMean, notSigWorseMean,
                                    caption, label, outputPath, decimals,
                                    configFilter, aggregation,
                                    metricKeys, metricDisplay,
                                    simMeasDisplay=None):
    """
    Erzeugt eine LaTeX-Tabelle (xltabular) der Evaluationsmetriken, gemittelt über alle Target-Domänen.

    Parameter:
    - allnetMeanDict (dict): Mittelwerte aller Netze je Metrik.
    - allnetStdDict (dict): Standardabweichungen aller Netze je Metrik.
    - bestNetMean (dict): Ausgabe von wilcoxon_test_helper (bestNet).
    - notSigWorseMean (dict): Ausgabe von wilcoxon_test_helper (notSigWorse).
    - caption (str): LaTeX-Tabellenunterschrift.
    - label (str): LaTeX-Label für \ref-Verweise.
    - outputPath (str): Vollständiger Pfad zur .tex-Ausgabedatei.
    - decimals (int): Anzahl der Dezimalstellen.
    - configFilter (list[str] | None): Optionaler Filter für Konfigurationsnamen.
    - aggregation (str): "mean" oder "median" (für Tabellenunterschrift).
    - metricKeys (list[str]): Zu exportierende Metriknamen.
    - metricDisplay (list[str]): Anzeigenamen der Metriken.

    Rückgabe:
    - str: LaTeX-Inhalt der Tabelle (wird zusätzlich unter outputPath gespeichert).
    """

    n = len(metricKeys)
    data_cols = n * 2
    total_cols = data_cols + 1

    allConfigs = list(allnetMeanDict[metricKeys[0]].keys())

    filtered = [c for c in allConfigs if configFilter is None or all(f in c for f in configFilter)]
        # Liste der Konfigurationen, die alle Einträge von configFilter enthalten (ohne Filter: alle Konfigurationen).
    filtered.sort(key=lambda c: (_get_ttrp_val(c), _approach_sort_key(c)))  # nach TTrP, dann alphabetisch

    lines = []
    lines.extend(_get_latex_header())

    # Spaltenbreiten in cm (a4paper, margin=2cm -> \textwidth = 17 cm)
    _TW = 17.0
    _app_cm = f"{_TW * (n + 1) / (3 * n + 1):.2f}cm"
    col_spec = (r"|>{\raggedright\arraybackslash}p{" + _app_cm + r"}"
                + (r" | R @{$\,\pm\,$} L" * n) + r"|")
    lines.append(r"\begin{xltabular}{\textwidth}{" + col_spec + "}")
    lines.append(f"\t\\caption{{{caption}}} \\label{{{label}}} \\\\")
    headerCols = " & ".join(
        [f"\\multicolumn{{2}}{{c|}}{{\\textbf{{{md}}}}}" for md in metricDisplay])

    lines.append(r"	\hline\hline")
    lines.append(
        r"	\multirow{2}{" + _app_cm + r"}{\textbf{Approach} (proportion of available target training data, network type, training options)}"
        r" & \multicolumn{" + str(data_cols) + r"}{c|}{\textbf{Evaluation metrics} ("
        + aggregation + r"$\pm$std)} \\ \cline{2-" + str(total_cols) + r"}")
    lines.append(r"	& " + headerCols + r" \\ \hline")
    lines.append(r"	\endfirsthead")

    lines.append(r"	\multicolumn{" + str(total_cols) + r"}{c}{Continuation of Table \ref{" + label + r"}} \\ \hline\hline")
    lines.append(
        r"	\multirow{2}{" + _app_cm + r"}{\textbf{Approach} (proportion of available target training data, network type, training options)}"
        r" & \multicolumn{" + str(data_cols) + r"}{c|}{\textbf{Evaluation metrics} ("
        + aggregation + r"$\pm$std)} \\ \cline{2-" + str(total_cols) + r"}")
    lines.append(r"	& " + headerCols + r" \\ \hline \endhead")
    lines.append(r"	\hline\hline \endlastfoot")

    current_ttrp = None
    current_net_type = None
    for config in filtered: # Für jede Konfiguration
        ttrp_now = _get_ttrp_val(config)
        nt = _config_to_net_type(config)

        if current_ttrp is not None and ttrp_now != current_ttrp:
            lines.append(r"	\hline")
            current_net_type = None
        elif current_net_type is not None and nt != current_net_type:
            lines.append(r"	\hdashline")

        current_ttrp = ttrp_now
        current_net_type = nt

        display = _approach_display(config, return_lines=False, simMeasDisplay=simMeasDisplay)
        cells = []
        for mk in metricKeys: # Für jede Metrik
            meanVal = allnetMeanDict[mk][config]
            stdVal = allnetStdDict[mk][config]
            bold = _is_best(config, mk, nt, bestNetMean)
            underline = (not bold) and _is_not_sig_worse(config, mk, nt, notSigWorseMean)
            cells.append(f"{_wrap_val(_fmt(meanVal, decimals), bold, underline)}&{_fmt(stdVal, decimals)}")

        lines.append(f"\t{display} & " + " & ".join(cells) + r" \\")

    lines.append(r"\end{xltabular}")
    lines.extend(_get_latex_footer())

    with open(outputPath, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return "\n".join(lines)


def _config_to_approach_group(config):
    """
    Ordnet einen Konfigurationsnamen einer Approach-Gruppe zu (für die gruppierte Darstellung in sepDomains-
    Tabellen): "T", "S", "ST", "wST" oder "DANN".

    Parameter:
    - config (str): Konfigurationsbezeichner.

    Rückgabe:
    - (str | None): Approach-Gruppe oder None bei unbekannter Konfiguration.
    """

    base = _config_to_approach(config)
    if base is None:
        return None
    prefix = "w" if "wTrain" in config else ""
    return prefix + base


def generate_latex_table_sepDomains(allnetMeanDictSepDomains, allnetStdDictSepDomains, caption, label, outputPath,
                                    domainDisplayMap, decimals,
                                    configFilter, aggregation,
                                    metricKeys, metricDisplay,
                                    domainLabel, metricDirections,
                                    simMeasDisplay=None):
    """
    Erzeugt eine LaTeX-Tabelle der Evaluationsmetriken, separat für jede Target-Domäne.

    Parameter:
    - allnetMeanDictSepDomains (dict): Mittelwerte je Domäne und Netz.
    - allnetStdDictSepDomains (dict): Standardabweichungen je Domäne und Netz.
    - caption, label, outputPath, decimals, configFilter, aggregation, domainDisplayMap,
      metricKeys, metricDisplay: Wie in `generate_latex_table_allDomains`.
    - domainLabel (str): Spaltenüberschrift für die Domänenspalte (z. B. "Bearing", "Orifice").
    - metricDirections (dict[str, str] | None): Metrik -> "large", "small" oder "nearZero".
      Steuert, ob ein hoher, niedriger oder ein nahe-null-Wert als besser gilt.
      Fehlende Metriken werden als "large" behandelt.

    Rückgabe:
    - dict[str, str]: LaTeX-Inhalt je Approach-Gruppe (wird zusätzlich als .tex gespeichert).
    """

    n = len(metricKeys)
    data_cols = n * 2
    total_cols = 2 + data_cols

    domainKeys = list(allnetMeanDictSepDomains.keys())
    allConfigs = list(allnetMeanDictSepDomains[domainKeys[0]][metricKeys[0]].keys())
    baseFiltered = [c for c in allConfigs if configFilter is None or all(f in c for f in configFilter)]
        # Liste der Konfigurationen, die alle Einträge von configFilter enthalten (ohne Filter: alle Konfigurationen).

    groups = {}
    for c in baseFiltered:
        grp = _config_to_approach_group(c)
        if grp: groups.setdefault(grp, []).append(c)

    results = {}
    basePath, ext = os.path.splitext(outputPath)

    for grp in sorted(groups.keys()):  # eigene Tabelle je Ansatz
        filtered = sorted(groups[grp], key=lambda c: (_get_ttrp_val(c), _approach_sort_key(c)))  # nach TTrP, dann alphabetisch
        grpLabel, grpPath = f"{label}_{grp}", f"{basePath}_{grp}{ext}"
        grpCaption = f"{caption} Approach: {grp}."

        metricHeader = " & ".join(
            f"\\multicolumn{{2}}{{c|}}{{\\textbf{{\\mbox{{{md}}}}}}}"
            for md in metricDisplay)

        # Spaltenbreiten in cm (a4paper, margin=2cm)
        _TW  = 17.0
        _tot = 3 * n + 3
        _app_cm = f"{_TW * (n + 1) / _tot:.2f}cm"
        _dom_cm = f"{_TW * 2       / _tot:.2f}cm"
        col_spec = (r"|>{\raggedright\arraybackslash}p{" + _app_cm + r"}"
                    + r"|>{\raggedright\arraybackslash}p{" + _dom_cm + r"}|"
                    + (r"R @{$\,\pm\,$} L|" * n))
        lines = _get_latex_header()
        lines.append(r"\begin{xltabular}{\textwidth}{" + col_spec + "}")
        lines.append(f"\t\\caption{{{grpCaption}}} \\label{{{grpLabel}}} \\\\")
        lines.append(r"	\hline\hline")
        lines.append(
            r"	\multirow{2}{" + _app_cm + r"}{\textbf{Approach} (proportion of available target training data, network type, training options)}"
            r" & \multirow{2}{" + _dom_cm + r"}{\textbf{" + domainLabel + r"}}"
            r" & \multicolumn{" + str(data_cols) + r"}{c|}{\textbf{Evaluation metrics} ("
            + aggregation + r"$\pm$std)} \\ \cline{3-" + str(total_cols) + r"}")
        lines.append(r"	& & " + metricHeader + r" \\ \hline")
        lines.append(r"	\endfirsthead")
        lines.append(r"	\multicolumn{" + str(total_cols) + r"}{c}{Continuation of Table \ref{" + grpLabel + r"}} \\ \hline\hline")
        lines.append(
            r"	\multirow{2}{" + _app_cm + r"}{\textbf{Approach} (proportion of available target training data, network type, training options)}"
            r" & \multirow{2}{" + _dom_cm + r"}{\textbf{" + domainLabel + r"}}"
            r" & \multicolumn{" + str(data_cols) + r"}{c|}{\textbf{Evaluation metrics} ("
            + aggregation + r"$\pm$std)} \\ \cline{3-" + str(total_cols) + r"}")
        lines.append(r"	& & " + metricHeader + r" \\ \hline \endhead")
        lines.append(r"	\hline\hline \endlastfoot")

        current_ttrp = None
        first_config = True
        for config in filtered:
            ttrp_now = _get_ttrp_val(config)
            if not first_config:
                if ttrp_now != current_ttrp:
                    lines.append(r"	\hline")
                else:
                    lines.append(r"	\hdashline")
            first_config = False
            current_ttrp = ttrp_now

            display_lines = _approach_display(config, return_lines=True, simMeasDisplay=simMeasDisplay)

            bestDomPerMetric  = {}
            worstDomPerMetric = {}
            for mk in metricKeys: # Für jede Metrik
                d = metricDirections[mk]
                vals = {dk: allnetMeanDictSepDomains[dk][mk][config] for dk in domainKeys} # Picke Werte für alle Target Domänen heraus
                if d == "large":
                    bestDomPerMetric[mk]  = max(vals, key=vals.get)
                    worstDomPerMetric[mk] = min(vals, key=vals.get)
                elif d == "small":
                    bestDomPerMetric[mk]  = min(vals, key=vals.get)
                    worstDomPerMetric[mk] = max(vals, key=vals.get)
                else:  # nearZero
                    bestDomPerMetric[mk]  = min(vals, key=lambda dk, v=vals: abs(v[dk]))
                    worstDomPerMetric[mk] = max(vals, key=lambda dk, v=vals: abs(v[dk]))

            for didx, dk in enumerate(domainKeys): # Target Domänen untereinander hängen
                dname = (domainDisplayMap.get(dk, dk) if domainDisplayMap else dk).replace("_", r"\_")  # Anzeigename der Domäne
                cells = []
                for mk in metricKeys: # Für alle Metriken (Spalten)
                    val = allnetMeanDictSepDomains[dk][mk][config]
                    std = allnetStdDictSepDomains[dk][mk][config]
                    vStr = _fmt(val, decimals)
                    sStr = _fmt(std, decimals)
                    if dk == bestDomPerMetric[mk]:
                        vStr = r"\textbf{" + vStr + "}"
                    elif dk == worstDomPerMetric[mk]:
                        vStr = r"\colorbox{gray!20}{" + vStr + "}"
                    cells.append(f"{vStr}&{sStr}")

                prefix = display_lines[didx] if didx < len(display_lines) else ""
                lines.append(f"\t{prefix} & {dname} & " + " & ".join(cells) + r" \\")

        lines.append(r"\end{xltabular}")
        lines.extend(_get_latex_footer())
        content = "\n".join(lines)
        with open(grpPath, "w", encoding="utf-8") as f:
            f.write(content)
        results[grp] = content

    return results


def _resolve_result_keys(selectedData, aggregation):
    """
    Löst die Schlüsselnamen für Ergebnis-Dictionaries auf, abhängig vom Datensatz und der Aggregationsart.

    Parameter:
    - selectedData (str): "Bearing", "Filter" oder "Battery".
    - aggregation (str): "mean" oder "median".

    Rückgabe:
    - dict: Enthält die Schlüssel taskType, valDictKey, stdDictKey, sepDomKey,
      sepDomainStdKey, bestNetKey, notSigWorseKey, aggWord, keyAll, keySep.
    """

    if selectedData == "Bearing":
        taskType = "Classification"
    elif selectedData in ("Filter", "Battery"):
        taskType = "Regression"
    else:
        raise ValueError(f"Unbekannter Datensatz: '{selectedData}'. Erlaubt: 'Bearing', 'Filter', 'Battery'.")

    if aggregation == "mean":
        bestNetKey     = "bestNetMean"
        notSigWorseKey = "notSigWorseMean"
        aggWord        = "mean"
        if taskType == "Regression":
            valDictKey      = "allnetMeanDictMean"
            stdDictKey      = "allnetStdDictMean"
            sepDomKey       = "allnetMeanDictMeanSepDomains"
            sepDomainStdKey = "allnetStdDictMeanSepDomains"
        else:
            valDictKey      = "allnetMeanDict"
            stdDictKey      = "allnetStdDict"
            sepDomKey       = "allnetMeanDictSepDomains"
            sepDomainStdKey = "allnetStdDictSepDomains"
    elif aggregation == "median":
        bestNetKey     = "bestNetMedian"
        notSigWorseKey = "notSigWorseMedian"
        aggWord        = "median"
        if taskType == "Regression":
            valDictKey      = "allnetMedianDictMedian"
            stdDictKey      = "allnetStdDictMedian"
            sepDomKey       = "allnetMedianDictMedianSepDomains"
            sepDomainStdKey = "allnetStdDictMedianSepDomains"
        else:
            valDictKey      = "allnetMedianDict"
            stdDictKey      = "allnetStdDict"
            sepDomKey       = "allnetMedianDictSepDomains"
            sepDomainStdKey = "allnetStdDictSepDomains"
    else:
        raise ValueError(f"Unbekannte Aggregation: '{aggregation}'. Erlaubt: 'mean', 'median'.")

    return {
        "taskType":        taskType,
        "valDictKey":      valDictKey,
        "stdDictKey":      stdDictKey,
        "sepDomKey":       sepDomKey,
        "sepDomainStdKey": sepDomainStdKey,
        "bestNetKey":      bestNetKey,
        "notSigWorseKey":  notSigWorseKey,
        "aggWord":         aggWord,
        "keyAll":          f"allDomains_{selectedData}_Test_T",
        "keySep":          f"sepDomains_{selectedData}_Test_T",
    }


def generate_latex_tables(finalResults, finalResultsPerDomain, selectedData, resultsFolderName, domainDisplayMap,
                          configFilter, aggregation, metricKeys, metricDisplay, decimals, metricDirections,
                          simMeasDisplay=None):
    """
    Erzeugt alle anwendbaren LaTeX-Tabellen aus den geladenen Ergebnissen.

    Parameter:
    - finalResults (dict): Ausgabe von load_all_results (allDomains).
    - finalResultsPerDomain (dict): Ausgabe von load_all_results (sepDomains).
    - selectedData (str): "Bearing", "Filter" oder "Battery".
    - resultsFolderName (str): Basisordner zum Speichern der .tex-Dateien.
    - domainDisplayMap (dict | None): Optionale Zuordnung von Domänennamen zu Anzeigenamen.
    - configFilter (list[str] | None): Optionaler Filter für Konfigurationsnamen.
    - aggregation (str): "mean" oder "median".
    - metricKeys (list[str] | None): Zu exportierende Metriknamen.
    - metricDisplay (list[str] | None): Anzeigenamen der Metriken.
    - decimals (int): Anzahl der Dezimalstellen.

    Rückgabe:
    - None: Alle Tabellen werden als .tex-Dateien im resultsFolderName gespeichert.
    """

    keys           = _resolve_result_keys(selectedData, aggregation)
    valDictKey     = keys["valDictKey"]
    stdDictKey     = keys["stdDictKey"]
    sepDomKey      = keys["sepDomKey"]
    sepDomainStdKey= keys["sepDomainStdKey"]
    bestNetKey     = keys["bestNetKey"]
    notSigWorseKey = keys["notSigWorseKey"]
    aggWord        = keys["aggWord"]
    keyAll         = keys["keyAll"]
    keySep         = keys["keySep"]

    # Datensatz-spezifische Strings (Captions, Labels, Dateinamen, Domänenbeschriftung)
    _ds = {
        "Bearing": {
            "data_word":    "rolling bearing",
            "table_label":  "tab:bearingResultsML",
            "table_file":   "table_resBearing.tex",
            "sep_label":    "tab:bearingResultsML_Domains",
            "sep_file":     "table_resBearingDomains.tex",
            "domain_label": "Bearing",
            "domain_word":  "bearing type",
        },
        "Filter": {
            "data_word":    "filter",
            "table_label":  "tab:filterResultsML",
            "table_file":   "table_resFilter.tex",
            "sep_label":    "tab:filterResultsML_Domains",
            "sep_file":     "table_resFilterDomains.tex",
            "domain_label": "Orifice",
            "domain_word":  "orifice",
        },
        "Battery": {
            "data_word":    "battery",
            "table_label":  "tab:batteryResultsML",
            "table_file":   "table_resBattery.tex",
            "sep_label":    "tab:batteryResultsML_Domains",
            "sep_file":     "table_resBatteryDomains.tex",
            "domain_label": "Battery",
            "domain_word":  "battery type",
        },
    }
    if selectedData not in _ds:
        raise ValueError(f"Unbekannter Datensatz für Tabellenerzeugung: '{selectedData}'.")
    ds = _ds[selectedData]

    # Tabelle über alle Domänen

    if keyAll in finalResults:
        res = finalResults[keyAll]

        generate_latex_table_allDomains(
                allnetMeanDict=res[valDictKey],
                allnetStdDict=res[stdDictKey],
                bestNetMean=res[bestNetKey],
                notSigWorseMean=res[notSigWorseKey],
                caption=(
                    f"{aggWord.replace('m', 'M')} and standard deviation of "
                    f"the evaluation metrics for the {ds['data_word']} data "
                    f"when evaluating on the target test data. The best results per "
                    f"network type are printed in bold. The {aggWord} values that are, "
                    f"according to the Wilcoxon signed-rank test, not significantly "
                    f"worse than the best {aggWord} value are underlined. Training "
                    f"options: train on source (S), target (T), or both (ST); weighted "
                    f"training (w) using the respective similarity measure."
                ),
                label=ds["table_label"],
                outputPath=os.path.join(resultsFolderName, ds["table_file"]),
                configFilter=configFilter,
                aggregation=aggregation,
                metricKeys=metricKeys,
                metricDisplay=metricDisplay,
                decimals=decimals,
                simMeasDisplay=simMeasDisplay,
            )
    else:
        print(f"Warnung: Kein Ergebnis für Key '{keyAll}' in finalResults gefunden.")
        print(f"  Vorhandene Keys: {list(finalResults.keys())}")

    # Tabelle pro Domäne
    if keySep in finalResultsPerDomain:
        resDom = finalResultsPerDomain[keySep]

        generate_latex_table_sepDomains(
                allnetMeanDictSepDomains=resDom[sepDomKey],
                allnetStdDictSepDomains=resDom[sepDomainStdKey],
                caption=(
                    f"{aggWord.replace('m', 'M')} and standard deviation of "
                    f"the evaluation metrics for the examined transfer "
                    f"learning approaches, separated by the corresponding target "
                    f"{ds['domain_word']} and evaluated on the target test data. For each "
                    f"approach, the target {ds['domain_word']} for which the transfer results "
                    f"in the best performance is highlighted in bold, and the target "
                    f"{ds['domain_word']} for which the transfer results in the worst "
                    f"performance is shaded in gray. Training "
                    f"options: train on source (S), target (T), or both (ST); weighted "
                    f"training (w) using the respective similarity measure."
                ),
                label=ds["sep_label"],
                outputPath=os.path.join(resultsFolderName, ds["sep_file"]),
                domainDisplayMap=domainDisplayMap,
                configFilter=configFilter,
                aggregation=aggregation,
                metricKeys=metricKeys,
                metricDisplay=metricDisplay,
                decimals=decimals,
                domainLabel=ds["domain_label"],
                metricDirections=metricDirections,
                simMeasDisplay=simMeasDisplay,
            )
    else:
        print(f"Warnung: Kein Ergebnis für Key '{keySep}' in finalResultsPerDomain gefunden.")
        print(f"  Vorhandene Keys: {list(finalResultsPerDomain.keys())}")


# Balkendiagramme über alle Domänen


def _find_best_w_config(configs, net, baseApproach, valDict_metric, direction,
                        configFilter=None):
    """
    Gibt den besten gewichteten Konfigurationsnamen (wTrain) zurück.

    Parameter:
    - configs (list[str]): Kandidaten-Konfigurationsbezeichner.
    - net (str): Netztyp oder "all".
    - baseApproach (str): Basis-Approach-Schlüssel (z. B. "S" für "best-wS").
    - valDict_metric (dict): {config: Wert} für die betrachtete Metrik.
    - direction (str): "large", "small" oder "nearZero".
    - configFilter (list[str] | None): Optionaler Teilstring-Filter.

    Rückgabe:
    - str | None: Name der besten Konfiguration oder None bei keinem Treffer.
    """

    matches = [
        c for c in configs
        if (net == "all" or _config_to_net_type(c) == net)
        and _config_to_approach(c) == baseApproach
        and "wTrain" in c
        and (configFilter is None or all(f in c for f in configFilter))
        and valDict_metric.get(c) is not None
    ]
    if not matches:
        return None
    if direction == "small":
        return min(matches, key=lambda c: valDict_metric[c])
    if direction == "nearZero":
        return min(matches, key=lambda c: abs(valDict_metric[c]))
    return max(matches, key=lambda c: valDict_metric[c])


def _select_bar_value(approach, netType, metric, configs, valDict, stdDict, direction):
    """
    Sucht für einen gegebenen Approach, Netztyp und eine Metrik den zugehörigen Wert und die Standardabweichung aus
    dem valDict und gibt sie zurück.

    Parameter:
    - approach (str): Approach-Schlüssel (z. B. "T", "S", "DANN").
    - netType (str): Netztyp (z. B. "MLP", "CNN").
    - metric (str): Metrikname.
    - configs (list[str]): Alle Konfigurationsbezeichner.
    - valDict (dict): Mittelwerte je Metrik und Konfiguration.
    - stdDict (dict): Standardabweichungen je Metrik und Konfiguration.
    - direction (str): "large", "small" oder "nearZero".

    Rückgabe:
    - tuple[float | None, float | None, str | None]: (Wert, Standardabweichung, Konfig-Name).
    """

    if approach in ("S", "T", "ST"):
        matches = [c for c in configs
                   if _config_to_net_type(c) == netType
                   and _config_to_approach(c) == approach
                   and "wTrain" not in c]
        if not matches:
            return None, None, None
        if len(matches) > 1:
            raise ValueError(f"Mehrere Konfigurationen für Approach '{approach}', Netztyp '{netType}' gefunden: {matches}")
        return valDict[metric][matches[0]], stdDict[metric][matches[0]], matches[0]

    if approach.startswith("best-w"):
        baseApproach = approach[len("best-w"):]
        best = _find_best_w_config(configs, netType, baseApproach,
                                   valDict[metric], direction)
        if best is None:
            return None, None, None
        return valDict[metric].get(best), stdDict[metric].get(best), best

    return None, None, None


# Stufen der gewichteten Ansätze über alle Ähnlichkeitsmaße hinweg
def _metric_runs(comDom, metric):
    """Werte einer Metrik je Iteration (Listenindex = Iteration) aus dem Ergebnis-Dictionary einer Target-Domäne.
    Klassifikationsmetriken der Form "f1-score_weighted avg" liegen verschachtelt vor."""
    if metric in comDom:
        return np.asarray(comDom[metric], dtype=float)
    m, avg = metric.split("_", 1)
    return np.asarray(comDom[avg][m], dtype=float)


def _meas_name(config):
    """Kurzname des Ähnlichkeitsmaßes aus einem Konfigurationsnamen (z. B. "spade")."""
    return config.split("wTrain")[1].split("_TTrP")[0].strip().split()[-1]


def _load_w_runs(resultsFolderName, selectedData, metricKeys):
    """
    Lädt die Einzelläufe aller gewichteten Konfigurationen (ohne die Läufe der Baseline densityRatio), gruppiert
    nach (Netztyp, Approach-Schlüssel "S"|"ST", TTrP).

    Rückgabe:
    - dict: (Netztyp, Approach, TTrP) -> {"order": [Domänen], "nIt": int,
      "runs": {Ordner: {Metrik: np.ndarray (Domänen nacheinander, je nIt Iterationen)}},
      "valChoice": [Ordner je Lauf] oder None}.
    """
    import glob
    import pickle

    groups = {}
    for p in glob.glob(os.path.join(resultsFolderName, selectedData + "_*")):
        folder = os.path.basename(p)
        cfg = folder[len(selectedData) + 1:]
        if not os.path.isdir(p) or "wTrain" not in cfg or "densityRatio" in cfg:
            continue
        groups.setdefault((_config_to_net_type(cfg), _config_to_approach(cfg), _get_ttrp_val(cfg)), []).append(folder)

    out = {}
    for (net, appr, ttrp), folders in groups.items():
        runs, order = {}, None
        for folder in sorted(folders):
            with open(os.path.join(resultsFolderName, folder, "FINAL_metric_sepTDomains_allIt-Test_T.pkl"), "rb") as fh:
                com = pickle.load(fh)[0]
            doms = sorted(com.keys())
            if order is None:
                order = doms
            if doms != order:
                raise ValueError(f"Unterschiedliche Target-Domänen in {folder}")
            runs[folder] = {mk: np.concatenate([_metric_runs(com[d], mk) for d in doms]) for mk in metricKeys}
        nIt = len(next(iter(runs.values()))[metricKeys[0]]) // len(order)

        valChoice = None
        if appr == "ST":  # val-w nur für wST
            try:
                names = sorted(runs)
                lossMat = np.vstack([[float(pickle.load(open(os.path.join(resultsFolderName, f, d, f"EPOCH_plotLoss_it{it}_Data.pkl"), "rb"))[4])
                                      for d in order for it in range(nIt)] for f in names])
                valChoice = [names[i] for i in np.argmin(lossMat, axis=0)]
            except FileNotFoundError as e:
                print(f"Hinweis: kein val-w für {selectedData} {net} TTrP {ttrp} (Datei fehlt: {e.filename})")
        out[(net, appr, ttrp)] = {"order": order, "nIt": nIt, "runs": runs, "valChoice": valChoice}
    return out


def _rank_configs(score, direction):
    """Sortiert Schlüssel nach ihrem Wert (bester zuerst) gemäß direction."""
    if direction == "small":
        return sorted(score, key=lambda f: score[f])
    if direction == "nearZero":
        return sorted(score, key=lambda f: abs(score[f]))
    return sorted(score, key=lambda f: -score[f])


def _stage_entry(runsByMeas, valRuns, direction):
    """Stufen aus Läufen je Maß ({Maß: np.ndarray}, gleiche Läufe) und ggf. val-w-Läufen (np.ndarray)."""
    score = {m: float(np.mean(r)) for m, r in runsByMeas.items()}
    ranked = _rank_configs(score, direction)
    meanRuns = np.mean(list(runsByMeas.values()), axis=0)
    entry = {"oracle": (score[ranked[0]], ranked[0]), "worst": (score[ranked[-1]], ranked[-1]),
             "mean": (float(np.mean(meanRuns)), float(np.std(meanRuns)))}
    if valRuns is not None:
        entry["val"] = (float(np.mean(valRuns)), float(np.std(valRuns)))
    return entry


def compute_w_stages(resultsFolderName, selectedData, metricKeys, metricDirections):
    """
    Stufen der gewichteten Ansätze (oracle-w, worst-w, mean-w, val-w) je Netztyp, TTrP und Metrik über alle Domänen.

    Rückgabe:
    - dict: (Netztyp, Approach-Schlüssel "S"|"ST", TTrP, Metrik) -> {"oracle": (Wert, Name), "worst": (Wert, Name),
      "mean": (Wert, Std), ggf. "val": (Wert, Std)}.
    """
    stages = {}
    for (net, appr, ttrp), g in _load_w_runs(resultsFolderName, selectedData, metricKeys).items():
        for mk in metricKeys:
            byMeas = {_meas_name(f): r[mk] for f, r in g["runs"].items()}
            valRuns = None
            if g["valChoice"] is not None:
                valRuns = np.array([g["runs"][g["valChoice"][k]][mk][k] for k in range(len(g["valChoice"]))])
            stages[(net, appr, ttrp, mk)] = _stage_entry(byMeas, valRuns, metricDirections.get(mk, "large"))
    return stages


def compute_w_stages_domains(resultsFolderName, selectedData, metricKeys, metricDirections, net="all"):
    """
    Wie compute_w_stages, aber je Target-Domäne (oracle-w und worst-w: je TTrP und Metrik ein Maß für alle Domänen).

    Rückgabe:
    - dict: (Approach-Schlüssel "S"|"ST", TTrP, Domäne, Metrik) -> Stufen wie bei compute_w_stages.
    """
    groups = _load_w_runs(resultsFolderName, selectedData, metricKeys)
    pooled = {}  # (appr, ttrp) -> Gruppen der gewählten Netztypen
    for (nt, appr, ttrp), g in groups.items():
        if net == "all" or nt == net:
            pooled.setdefault((appr, ttrp), []).append(g)
    stages = {}
    for (appr, ttrp), gs in pooled.items():
        order = gs[0]["order"]
        nIt = gs[0]["nIt"]
        for g in gs:
            if g["order"] != order or g["nIt"] != nIt:
                raise ValueError("Unterschiedliche Domänen oder Iterationszahlen zwischen den Netztypen")
        for mk in metricKeys:
            perDom = {}
            for di, dom in enumerate(order):
                sl = slice(di * nIt, (di + 1) * nIt)
                byMeas, valParts = {}, []
                for g in gs:
                    for f, r in g["runs"].items():
                        byMeas.setdefault(_meas_name(f), []).append(r[mk][sl])
                    if g["valChoice"] is not None:
                        valParts.append(np.array([g["runs"][g["valChoice"][k]][mk][k] for k in range(sl.start, sl.stop)]))
                if len({len(v) for v in byMeas.values()}) != 1:
                    raise ValueError("Nicht für alle Maße gleich viele Netztypen vorhanden")
                byMeas = {m: np.concatenate(v) for m, v in byMeas.items()}
                valRuns = np.concatenate(valParts) if valParts and len(valParts) == len(gs) else None
                perDom[dom] = (byMeas, valRuns)
            # oracle-w/worst-w: je TTrP und Metrik ein Maß für alle Domänen
            direction = metricDirections.get(mk, "large")
            allScore = {m: float(np.mean(np.concatenate([perDom[d][0][m] for d in order]))) for m in perDom[order[0]][0]}
            ranked = _rank_configs(allScore, direction)
            for dom in order:
                byMeas, valRuns = perDom[dom]
                entry = _stage_entry(byMeas, valRuns, direction)
                entry["oracle"] = (float(np.mean(byMeas[ranked[0]])), ranked[0])
                entry["worst"] = (float(np.mean(byMeas[ranked[-1]])), ranked[-1])
                stages[(appr, ttrp, dom, mk)] = entry
    return stages


# worst-w und oracle-w als dünne Pfeile von außen (Ebenen: Balken 2, val-w 4, Std 5, Pfeile 6)
RANGE_COLOR = "#7CDB3A"
VAL_COLOR = "#000000"  # val-w-Raute schwarz
ARROW_LEN_PT = 9      # Länge der Pfeile in pt
ARROW_LW = 0.6        # Linienstärke der Pfeile
ARROW_TO_CAP = 0.6  # Breite der Pfeilspitze relativ zur Kappe
ARROW_MS_MAX = 5.2  # Obergrenze der Spitzengröße


def _range_arrows(ax, xc, values, capsize, color):
    """Zeichnet worst-w und oracle-w als dünne Pfeile, deren Spitze genau auf dem Wert liegt."""
    ms = min(ARROW_TO_CAP * 2 * capsize / 0.4, ARROW_MS_MAX)
    for yy, sign in ((np.nanmax(values), 1), (np.nanmin(values), -1)):
        ax.annotate("", xy=(xc, yy), xytext=(0, sign * ARROW_LEN_PT), textcoords="offset points", zorder=6,
                    arrowprops=dict(arrowstyle="-|>", lw=ARROW_LW, color=color, shrinkA=0, shrinkB=0,
                                    mutation_scale=ms))


def _draw_legend_bar(fig, aggregation, colors=None, approaches=None,
                     fontSize=pc.AXES_LABEL_SIZE, y=1.04, n_rows=1, extras=None):
    """
    Zeichnet eine handgesetzte Legende auf der Figur, bestehend aus der Aggregationsbezeichnung (Mean/Median),
    farbigen Patch-Symbolen für die einzelnen Approaches und einem Linien-Symbol für die Standardabweichung.

    Parameter:
    - fig (matplotlib.figure.Figure): Figur, auf die die Legende gezeichnet wird.
    - aggregation (str): "mean" oder "median" (bestimmt die Beschriftung).
    - colors (dict | None): Approach -> Farbe.
    - approaches (list[str] | None): Reihenfolge der Approaches in der Legende.
    - fontSize (int): Schriftgröße.
    - y (float): Vertikale Mittelposition der Legende in Figur-Koordinaten.
    - n_rows (int): 1 -> einzeilig; 3 -> Einträge auf zwei Zeilen, Std und Zusatzsymbole in
      einer dritten Zeile; 2 -> zweizeilig (Einträge werden auf zwei Zeilen
      aufgeteilt, zentriert um y; Std-Symbol am Ende der zweiten Zeile).
    - extras (list[tuple] | None): zusätzliche Symbole nach der Standardabweichung, je
      (Art, Beschriftung, Farbe) mit Art "range" (Spanne worst-w … oracle-w) oder "marker" (Raute, val-w).
    Approach-Bezeichnungen "best-w…" werden als "oracle-w…" angezeigt (retrospektive Auswahl).

    Rückgabe:
    - None.
    """

    if colors is None:
        colors = {"S": "#0072BD", "T": "#AAAAAA", "ST": "#4DBEEE",
                  "best-wS": "#D95319", "best-wST": "#707070"}
    if approaches is None:
        approaches = ["S", "T", "ST", "best-wS", "best-wST"]

    aggLabel = aggregation.capitalize() + ":"

    fs_label = fontSize
    fs_text  = fontSize
    fig_w_in = fig.get_size_inches()[0]

    def char_w(fontsize):
        return (fontsize * 0.50 / 72) / fig_w_in

    def text_w(text, fontsize):
        return len(text) * char_w(fontsize)

    patch_w = 0.025
    patch_h = 0.045
    label_gap = 0.006
    item_gap = 0.018
    mean_to_patches = 0.025
    section_gap = 0.060
    line_w = 0.030
    line_to_std = 0.008
    cap_h = 0.018

    def _disp(a):
        return a.replace("best-w", "oracle-w")

    extras = extras or []
    sym_w = 0.014
    extras_w = sum(item_gap + sym_w + label_gap + text_w(lbl, fs_text) for _, lbl, _ in extras)

    approach_widths = [patch_w + label_gap + text_w(_disp(a), fs_label) for a in approaches]
    mean_w = text_w(aggLabel, fs_text)
    std_w  = text_w("Standard deviation", fs_text) + extras_w

    def _draw_items(subset, widths, start_x, row_y):
        """Zeichnet Patches + Labels einer Zeile; gibt x nach dem letzten Eintrag zurück."""
        cur = start_x
        for i, approach in enumerate(subset):
            fig.add_artist(Rectangle(
                (cur, row_y - patch_h / 2), patch_w, patch_h,
                transform=fig.transFigure, facecolor=colors[approach], edgecolor="none",
            ))
            fig.text(cur + patch_w + label_gap, row_y, _disp(approach),
                     ha="left", va="center", fontsize=fs_label,
                     transform=fig.transFigure)
            cur += widths[i]
            if i < len(subset) - 1:
                cur += item_gap
        return cur

    def _draw_std(start_x, row_y):
        """Zeichnet das Errorbar-Symbol + 'Standard deviation'."""
        # senkrecht wie in der Abbildung
        xm = start_x + line_w / 2
        fig.add_artist(Line2D([xm, xm], [row_y - patch_h / 2, row_y + patch_h / 2],
                              transform=fig.transFigure, color="black",
                              linewidth=pc.RC_PARAMS["lines.linewidth"]))
        for yy in (row_y - patch_h / 2, row_y + patch_h / 2):
            fig.add_artist(Line2D([xm - line_w / 3, xm + line_w / 3], [yy, yy],
                                  transform=fig.transFigure, color="black",
                                  linewidth=pc.RC_PARAMS["lines.linewidth"]))
        fig.text(start_x + line_w + line_to_std, row_y, "Standard deviation",
                 ha="left", va="center", fontsize=fs_text,
                 transform=fig.transFigure)
        # zusätzliche Symbole (Spanne worst-w … oracle-w, Raute für val-w)
        cur = start_x + line_w + line_to_std + text_w("Standard deviation", fs_text)
        for kind, lbl, col in extras:
            cur += item_gap
            xm = cur + sym_w / 2
            if kind == "range":  # zwei Pfeile von außen (worst-w und oracle-w)
                for y0, y1 in ((row_y + patch_h / 2, row_y + patch_h * 0.06),
                               (row_y - patch_h / 2, row_y - patch_h * 0.06)):
                    fig.add_artist(FancyArrowPatch((xm, y0), (xm, y1), transform=fig.transFigure,
                                                   arrowstyle="-|>", mutation_scale=5, lw=ARROW_LW, color=col,
                                                   shrinkA=0, shrinkB=0))
            else:
                fig.add_artist(Line2D([xm], [row_y], transform=fig.transFigure, linestyle="none", marker="D",
                                      markersize=fontSize * 0.5, markerfacecolor=col, markeredgecolor="black",
                                      markeredgewidth=0.5))
            fig.text(cur + sym_w + label_gap, row_y, lbl, ha="left", va="center", fontsize=fs_text,
                     transform=fig.transFigure)
            cur += sym_w + label_gap + text_w(lbl, fs_text)

    if n_rows == 1:
        total_w = (mean_w + mean_to_patches
                   + sum(approach_widths)
                   + (len(approaches) - 1) * item_gap
                   + section_gap + line_w + line_to_std + std_w)
        cur_x = 0.5 - total_w / 2
        fig.text(cur_x, y, aggLabel,
                 ha="left", va="center", fontsize=fs_text,
                 transform=fig.transFigure)
        cur_x += mean_w + mean_to_patches
        cur_x = _draw_items(approaches, approach_widths, cur_x, y)
        _draw_std(cur_x + section_gap, y)

    elif n_rows == 3:  # Einträge auf zwei Zeilen, Std und Zusatzsymbole in einer dritten Zeile
        n1 = (len(approaches) + 1) // 2
        row_spacing = patch_h * 1.3
        y_rows = [y + row_spacing, y, y - row_spacing]
        widths1, widths2 = approach_widths[:n1], approach_widths[n1:]
        row1_w = sum(widths1) + max(n1 - 1, 0) * item_gap
        row2_w = sum(widths2) + max(len(widths2) - 1, 0) * item_gap
        row3_w = line_w + line_to_std + std_w
        items_block_w = max(row1_w, row2_w, row3_w)
        total_w = mean_w + mean_to_patches + items_block_w
        left = 0.5 - total_w / 2
        items_x = left + mean_w + mean_to_patches
        fig.text(left, (y_rows[0] + y_rows[1]) / 2, aggLabel, ha="left", va="center", fontsize=fs_text,
                 transform=fig.transFigure)
        _draw_items(approaches[:n1], widths1, items_x, y_rows[0])
        _draw_items(approaches[n1:], widths2, items_x, y_rows[1])
        _draw_std(items_x, y_rows[2])

    else:  # n_rows == 2: Einträge auf zwei Zeilen aufteilen
        n1 = (len(approaches) + 1) // 2     # Einträge Zeile 1 (obere Zeile)
        n2 = len(approaches) - n1            # Einträge Zeile 2 (untere Zeile)
        row_spacing = patch_h * 1.3          # vertikaler Abstand der Zeilenmittelpunkte
        y_top = y + row_spacing / 2
        y_bot = y - row_spacing / 2

        widths1 = approach_widths[:n1]
        widths2 = approach_widths[n1:]
        row1_w = sum(widths1) + max(n1 - 1, 0) * item_gap
        row2_w = sum(widths2) + max(n2 - 1, 0) * item_gap

        items_block_w = max(row1_w, row2_w + section_gap + line_w + line_to_std + std_w)
        total_w = mean_w + mean_to_patches + items_block_w
        left    = 0.5 - total_w / 2
        items_x = left + mean_w + mean_to_patches

        # "Mean:"-Label vertikal zentriert zwischen den beiden Zeilen
        fig.text(left, y, aggLabel,
                 ha="left", va="center", fontsize=fs_text,
                 transform=fig.transFigure)
        _draw_items(approaches[:n1], widths1, items_x, y_top)
        cur_x = _draw_items(approaches[n1:], widths2, items_x, y_bot)
        _draw_std(cur_x + section_gap, y_bot)


def generate_bar_plots(finalResults, selectedData, resultsFolderName,
                       configFilter, aggregation,
                       metricKeys, metricDisplay,
                       metricDirections, colors,
                       approaches, netTypeOrder, fontSize,
                       showSimName=False,
                       simMeasDisplay=None,
                       maxMetrics=None,
                       figHeight=3.0,
                       wStages=None,
                       rangeColor=RANGE_COLOR,
                       valColor=VAL_COLOR):
    """
    Erzeugt Balkendiagramme der allDomains-Ergebnisse.

    Parameter:
    - finalResults (dict): Ausgabe von load_all_results (allDomains).
    - selectedData (str): "Bearing", "Filter" oder "Battery".
    - resultsFolderName (str): Basisordner zum Speichern der PDF-Dateien.
    - configFilter (list[str] | None): Optionaler Filter für Konfigurationsnamen.
    - aggregation (str): "mean" oder "median".
    - metricKeys (list[str] | None): Zu plottende Metriknamen.
    - metricDisplay (list[str] | None): Anzeigenamen der Metriken (Achsenbeschriftungen).
    - metricDirections (dict[str, str] | None): Metrik -> Vergleichsrichtung ("large", "small",
      "nearZero"). Nicht enthaltene Metriken gelten als "large". None -> {"MAE": "small", "RMSE": "small"}.
    - colors (dict | None): Approach -> Farbe (Hex-String). None verwendet _BAR_COLORS.
    - approaches (list[str] | None): Reihenfolge der Approach-Balken pro Netztyp-Gruppe.
      None verwendet _BAR_APPROACHES.
    - netTypeOrder (list[str] | None): Bevorzugte Reihenfolge der Netztypen auf der X-Achse.
      None verwendet _NET_TYPE_ORDER.
    - fontSize (int): Einheitliche Schriftgröße im Plot.
    - showSimName (bool): True -> zeigt den Namen des besten Ähnlichkeitsmaßes in den Balken
      der w-Ansätze (best-wS, best-wST). False -> keine Beschriftung.
    - maxMetrics (int | None): Maximale Anzahl Metriken über alle Datensätze. Wenn angegeben,
      wird ein GridSpec mit maxMetrics Spalten angelegt; Datensätze mit weniger Metriken
      erhalten symmetrischen Leerraum. So haben alle Figuren dieselbe Subplot-Breite.
      None -> richtet sich nach der tatsächlichen Anzahl der Metriken (nMetrics).
    - figHeight (float): Höhe der Figur in Zoll. Standard: 4.0.
    - wStages (dict | None): Ausgabe von compute_w_stages. Nötig für die Approaches "mean-wS" und
      "mean-wST": Balken = Mittel über alle Maße je Lauf (Fehlerbalken = Std über die Läufe), zusätzlich eine
      Spanne vom schlechtesten (worst-w) zum besten Maß (oracle-w) und bei wST eine Raute für val-w.
    - rangeColor, valColor (str): Farben der Spanne und der val-w-Raute.

    Rückgabe:
    - None: Figuren werden als PDF im resultsFolderName gespeichert.
    """

    if any(a.startswith("mean-w") for a in approaches) and (wStages is None or aggregation != "mean"):
        raise ValueError("mean-w-Balken benötigen wStages (compute_w_stages) und aggregation = 'mean'.")

    keys       = _resolve_result_keys(selectedData, aggregation)
    valDictKey = keys["valDictKey"]
    stdDictKey = keys["stdDictKey"]
    keyAll     = keys["keyAll"]

    if keyAll not in finalResults:
        print(f"Warnung: Kein Ergebnis für Key '{keyAll}' in finalResults gefunden – Balkenplot übersprungen.")
        print(f"  Vorhandene Keys: {list(finalResults.keys())}")
        return

    res = finalResults[keyAll]
    valDict = res[valDictKey]
    stdDict = res[stdDictKey]

    allConfigs = list(valDict[metricKeys[0]].keys())
    if configFilter is not None:
        allConfigs = [c for c in allConfigs if all(f in c for f in configFilter)]

    if not allConfigs:
        print("Warnung: Nach configFilter sind keine Konfigurationen mehr übrig – Balkenplot übersprungen.")
        return

    ttrpValues = sorted({_get_ttrp_val(c) for c in allConfigs}) # Alle existierenden TTrP Werte bestimmen
    presentNetTypes = {_config_to_net_type(c) for c in allConfigs} # Alle existierenden Netztypen bestimmen
    netTypes = [nt for nt in netTypeOrder if nt in presentNetTypes] # Vorkommende Netztypen sortieren
    netTypes += sorted(presentNetTypes - set(netTypes))

    for ttrp in ttrpValues: # Für jeden TTrP Wert eigene Grafik
        ttrpConfigs = [c for c in allConfigs if _get_ttrp_val(c) == ttrp]

        nMetrics   = len(metricKeys)
        _n_cols    = maxMetrics if maxMetrics is not None else nMetrics
        fig, _axes = plt.subplots(1, nMetrics, figsize=(pc.TEXT_WIDTH_IN, figHeight), squeeze=False)
        axes = _axes[0]

        x = np.arange(len(netTypes))
        nBars = len(approaches)
        width = 0.8 / nBars
        # Kappenbreite
        _capsize = width * pc.TEXT_WIDTH_IN * 72 / (_n_cols * len(netTypes)) * 0.25

        # Topper-Position (axes-Koordinaten), damit alle Subplots gleiche Höhe haben
        topperBottomAxes = 0.93
        topperTopAxes = 0.985
        topperHeightAxes = topperTopAxes - topperBottomAxes
        # Headroom oberhalb der Balken so wählen, dass die Balken die Topper nicht berühren
        topPadFraction = 0.20  # ~20 % Span Headroom oben
        bottomPadFraction = 0.08

        # Schriftgröße der Maßnamen in den Balken: aus der Balkenbreite abgeschätzt, höchstens fontSize
        _subplot_w_pts = pc.TEXT_WIDTH_IN / _n_cols * 0.75 * 72
        _bar_w_pts     = width / len(netTypes) * _subplot_w_pts
        simFontSize    = max(1, min(fontSize, int(_bar_w_pts * 0.85)))

        for ax, mk, md in zip(axes, metricKeys, metricDisplay): # Für jede Metrik eigenen Subplot
            direction = metricDirections[mk]

            # Werte und Std als 2D-Matrix (Ansatz x Netztyp) sammeln
            valsMatrix = np.full((nBars, len(netTypes)), np.nan)
            errsMatrix = np.full((nBars, len(netTypes)), np.nan)
            simNamesMatrix = [[None] * len(netTypes) for _ in range(nBars)]
            rangeMatrix = np.full((nBars, len(netTypes), 2), np.nan)  # worst-w, oracle-w
            valwMatrix = np.full((nBars, len(netTypes)), np.nan)      # val-w
            for bi, approach in enumerate(approaches): # Für jeden Ansatz (S, T, wST, ...)
                for ni, nt in enumerate(netTypes): # Für jeden Netztyp
                    if approach.startswith("mean-w"): # Stufen über alle Maße
                        entry = wStages.get((nt, approach[len("mean-w"):], ttrp, mk))
                        if entry is None:
                            continue
                        valsMatrix[bi, ni], errsMatrix[bi, ni] = entry["mean"]
                        rangeMatrix[bi, ni] = (entry["worst"][0], entry["oracle"][0])
                        if "val" in entry:
                            valwMatrix[bi, ni] = entry["val"][0]
                        continue
                    val, std, cfg = _select_bar_value(
                        approach, nt, mk, ttrpConfigs, valDict, stdDict, direction)
                    if val is not None:
                        if std is None:
                            raise KeyError(f"Mean found but std missing for config '{cfg}', metric '{mk}', net '{nt}'")
                        valsMatrix[bi, ni] = val
                        errsMatrix[bi, ni] = std
                        if showSimName and cfg is not None and "wTrain" in cfg:
                            rawName = cfg.split("wTrain")[1].split("_TTrP")[0].strip().split()[-1]
                            simNamesMatrix[bi][ni] = simMeasDisplay.get(rawName, rawName) if simMeasDisplay else rawName

                offset = (bi - (nBars - 1) / 2) * width
                ax.bar(x + offset, valsMatrix[bi], width=width,
                       label=approach, color=colors[approach])

            # y-Achse: Balken ± Standardabweichung abdecken
            mask = ~np.isnan(valsMatrix)
            if mask.any():
                lows = (valsMatrix - errsMatrix)[mask]
                highs = (valsMatrix + errsMatrix)[mask]
                yMin, yMax = float(np.min(lows)), float(np.max(highs))
                extra = np.concatenate([rangeMatrix.ravel(), valwMatrix.ravel()])
                extra = extra[~np.isnan(extra)]
                if extra.size:
                    yMin, yMax = min(yMin, float(extra.min())), max(yMax, float(extra.max()))
                span = yMax - yMin if yMax > yMin else max(abs(yMax), 1.0)
                ax.set_ylim(yMin - bottomPadFraction * span,
                            yMax + topPadFraction * span)

            # Bei gewichteten Ansätzen den Namen des gewählten Maßes knapp über der Balkenbasis ergänzen
            if showSimName:
                yLo, yHi = ax.get_ylim()
                y_zero_axes = (0.0 - yLo) / (yHi - yLo)  # Achsenanteil von y=0
                y_text = max(y_zero_axes + 0.01, 0.02)    # 1 % über Balkenbasis, min. 2 %
                trans = blended_transform_factory(ax.transData, ax.transAxes)
                for bi in range(nBars):
                    offset = (bi - (nBars - 1) / 2) * width
                    for ni in range(len(netTypes)):
                        simName = simNamesMatrix[bi][ni]
                        if simName is not None and not np.isnan(valsMatrix[bi, ni]):
                            ax.text(x[ni] + offset, y_text, simName,
                                    ha="center", va="bottom", rotation=90,
                                    fontsize=simFontSize, color="white", clip_on=True,
                                    transform=trans)

            # Fehlerbalken zuletzt zeichnen
            for bi, approach in enumerate(approaches):
                offset = (bi - (nBars - 1) / 2) * width
                valid = ~np.isnan(valsMatrix[bi])
                if not valid.any():
                    continue
                ax.errorbar(x[valid] + offset, valsMatrix[bi][valid],
                                 yerr=errsMatrix[bi][valid],
                                 fmt="none", capsize=_capsize, capthick=pc.RC_PARAMS["axes.linewidth"],
                                 elinewidth=pc.RC_PARAMS["axes.linewidth"], color="black", zorder=5)
                # worst-w und oracle-w als Pfeile von außen, val-w als Raute
                for ni in np.where(~np.isnan(rangeMatrix[bi, :, 0]))[0]:
                    xc = x[ni] + offset
                    _range_arrows(ax, xc, rangeMatrix[bi, ni], _capsize, rangeColor)
                    if not np.isnan(valwMatrix[bi, ni]):
                        ax.plot(x[ni] + offset, valwMatrix[bi, ni], linestyle="none", marker="D",
                                markersize=fontSize * 0.45, markerfacecolor=valColor, markeredgecolor="black",
                                markeredgewidth=0.5, zorder=4)

            # Topper: Farbstreifen des besten Ansatzes je Netztyp
            trans = blended_transform_factory(ax.transData, ax.transAxes) # Erstellen eines hybriden Koordinatensystems
            groupHalfWidth = (nBars * width) / 2
            for ni in range(len(netTypes)):
                col = valsMatrix[:, ni]
                if np.all(np.isnan(col)):
                    continue
                if direction == "small":
                    bestIdx = int(np.nanargmin(col))
                elif direction == "nearZero":
                    bestIdx = int(np.nanargmin(np.abs(col)))
                else:
                    bestIdx = int(np.nanargmax(col))
                bestApproach = approaches[bestIdx]
                ax.add_patch(Rectangle(
                    (ni - groupHalfWidth, topperBottomAxes),
                    2 * groupHalfWidth, topperHeightAxes,
                    transform=trans,
                    facecolor=colors[bestApproach],
                    edgecolor="none", linewidth=0,
                    zorder=3,
                ))

            ax.set_xticks(x)
            ax.set_xticklabels(netTypes, rotation=0, fontsize=fontSize)
            ax.tick_params(axis="y", labelsize=fontSize)
            ax.set_ylabel(md, fontsize=fontSize)
            ax.set_title(md, fontsize=fontSize)
            ax.grid(axis="y", linestyle=":", alpha=0.5)

        # Layout: Subplots einheitlich breit und zentriert, Titel und Legende darüber
        _fraction = nMetrics / _n_cols
        _margin   = (1.0 - _fraction) / 2.0
        _rect_top = 0.87
        fig.tight_layout(rect=[_margin, 0, 1.0 - _margin, _rect_top])

        _line_h   = fontSize / 72 / fig.get_size_inches()[1]
        _title_y  = min(1.0 - 0.3 * _line_h, 0.99)
        _legend_y = (_rect_top + _title_y - 1.25 * _line_h) / 2

        _extras = None
        if any(a.startswith("mean-w") for a in approaches):
            _extras = [("range", "worst-w and oracle-w", rangeColor)]
            if any("val" in e for e in wStages.values()):
                _extras.append(("marker", "val-wST", valColor))
        _draw_legend_bar(fig, aggregation, colors=colors, approaches=approaches,
                         fontSize=fontSize, y=_legend_y, extras=_extras)
        fig.suptitle(f"{selectedData} – TTrP {ttrp}", y=_title_y, va="top",
                     fontsize=fontSize)

        outPath = os.path.join(resultsFolderName, f"barplot_{selectedData}_TTrP{ttrp}.pdf")
        fig.savefig(outPath)
        plt.close(fig)
        print(f"Balkenplot gespeichert: {outPath}")

def _filter_approaches_domains(approach_names, net, proportion, configFilter=None):
    """
    Gibt alle Approach-Namen zurück, die zum Netztyp, Trainingsanteil und optionalen Teilstring-Filter passen.

    Parameter:
    - approach_names (list[str]): Alle verfügbaren Konfigurationsbezeichner.
    - net (str): Netztyp oder "all".
    - proportion (float): Gewünschter Trainingsanteil (z. B. 0.2, 0.5, 1.0).
    - configFilter (list[str] | None): Optionale Teilstrings; nur Configs, deren Name
      ALLE Teilstrings enthält, werden berücksichtigt.

    Rückgabe:
    - list[str]: Gefilterte Konfigurationsbezeichner.
    """

    result = []
    for name in approach_names:
        if _get_ttrp_val(name) != proportion:
            continue
        if net != "all" and _config_to_net_type(name) != net:
            continue
        if configFilter is not None and not all(f in name for f in configFilter):
            continue
        result.append(name)
    return result


def generate_bar_plots_domains(finalResultsPerDomain, selectedData, resultsFolderName,
                                domainOrder, domainLabels, domainColors,
                                proportions, proportionLabels,
                                configFilter, aggregation,
                                metricKeys, metricDisplay,
                                net, approach,
                                metricDirections,
                                yLim, fontSize,
                                showSimName=False,
                                simMeasDisplay=None,
                                figsize=None,
                                maxProportions=None,
                                wStagesDomains=None,
                                rangeColor=RANGE_COLOR,
                                valColor=VAL_COLOR):
    """
    Erzeugt Säulendiagramme der mittleren Metrik nach Trainingsanteil, aufgegliedert nach Domäne (Lagertyp für
    Bearing, Blendengröße für Filter).

    Parameter:
    - finalResultsPerDomain (dict): Ausgabe von load_all_results (sepDomains).
    - selectedData (str): "Bearing", "Filter" oder "Battery".
    - resultsFolderName (str): Basisordner zum Speichern der PDF-Dateien.
    - domainOrder (list[str]): Gewünschte Reihenfolge der Domänen-Schlüssel (muss mit den
      tatsächlichen Ordnernamen / Domain-Keys in den Ergebnisdaten übereinstimmen).
    - domainLabels (dict): Zuordnung Domänen-Schlüssel -> Anzeigetext in der Legende.
    - domainColors (list[str]): Farben pro Domäne (Länge >= len(domainOrder)).
    - proportions (list[float] | None): Trainingsanteile auf der X-Achse
      (Standard: [0.2, 0.5, 1.0]).
    - proportionLabels (list[str] | None): Anzeigenamen der Trainingsanteile
      (Standard: ["20 %", "50 %", "100 %"]).
    - configFilter (list[str] | None): Optionaler Filter für Konfigurationsnamen.
    - aggregation (str): "mean" oder "median".
    - metricKeys (list[str] | None): Zu plottende Metriknamen.
    - metricDisplay (list[str] | None): Anzeigenamen der Metriken (Achsenbeschriftungen).
    - net (str): Netztyp ("CNN", "LSTM", "MLP") oder "all" für alle Netztypen.
    - approach (str): Approach-Filter: "all", "S", "T", "ST", "best-wS" oder "best-wST".
      Bei "best-wS"/"best-wST" wird je Trainingsanteil die gewichtete Konfiguration mit dem
      besten Wert ausgewählt (Richtung gemäß metricDirections).
    - metricDirections (dict[str, str] | None): Metrik -> Vergleichsrichtung ("large", "small",
      "nearZero"). Nicht enthaltene Metriken gelten als "large". None -> {"MAE": "small", "RMSE": "small"}.
    - yLim (tuple[float, float] | None): Feste Y-Achsen-Grenzen als (ymin, ymax).
      None -> automatische Skalierung.
    - fontSize (int): Einheitliche Schriftgröße im Plot.
    - showSimName (bool): True -> zeigt den Namen des besten Ähnlichkeitsmaßes in den Balken
      der w-Ansätze (best-wS, best-wST). False -> keine Beschriftung.
    - figsize (tuple[float, float] | None): Figurgröße (Breite, Höhe) in Zoll.
      None -> Standardwert (10, 5.5). Für eine einspaltige LaTeX-Spalte z. B. (3.35, 3.0).
      Strichbreiten der Fehlerbalken und Gitterlinien skalieren automatisch mit der Breite.
    - maxProportions (int | None): Maximale Anzahl Trainingsanteile (TTrP-Gruppen) über alle
      Datensätze. Wenn angegeben, wird die X-Achse fest auf diesen Bereich gesetzt; Datensätze
      mit weniger Gruppen erhalten rechts Leerraum. So sind Balkenbreiten und X-Skalierung für
      alle Datensätze identisch. None -> X-Achse richtet sich nach den tatsächlichen Daten.
    - wStagesDomains (dict | None): Ausgabe von compute_w_stages_domains (mit demselben net).
      Nötig für approach = "mean-wS"/"mean-wST": Balken = Mittel über alle Maße je Lauf (Fehlerbalken = Std über die
      Läufe), Spanne worst-w … oracle-w je Domäne und bei wST val-w als Raute.
    - rangeColor, valColor (str): Farben der Spanne und der val-w-Raute.

    Rückgabe:
    - None: Figuren werden als PDF im resultsFolderName gespeichert.
    """

    if approach.startswith("mean-w") and (wStagesDomains is None or aggregation != "mean"):
        raise ValueError("mean-w-Balken benötigen wStagesDomains (compute_w_stages_domains) und aggregation = 'mean'.")

    keys      = _resolve_result_keys(selectedData, aggregation)
    valDomKey = keys["sepDomKey"]
    stdDomKey = keys["sepDomainStdKey"]
    keySep    = keys["keySep"]

    if keySep not in finalResultsPerDomain:
        print(f"Warnung: Kein Ergebnis für Key '{keySep}' in finalResultsPerDomain – Domänen-Balkenplot übersprungen.")
        print(f"  Vorhandene Keys: {list(finalResultsPerDomain.keys())}")
        return

    resDom     = finalResultsPerDomain[keySep]
    data_means = resDom[valDomKey]
    data_stds  = resDom[stdDomKey]

    domains = [d for d in domainOrder if d in data_means] # Anordnen der existierenden Domänen
    if not domains:
        print("Warnung: Keine der angegebenen Domänen in den Daten gefunden – Plot übersprungen.")
        print(f"  Vorhandene Domänen: {list(data_means.keys())}")
        return

    # Alle Konfigurationsnamen aus dem ersten Domain-/Metrik-Eintrag (überall gleich)
    all_approach_names = list(data_means[domains[0]][metricKeys[0]].keys())

    n_domains   = len(domains)
    n_props     = len(proportions)
    bar_width   = 0.18
    group_gap   = 0.10
    group_width = n_domains * bar_width + group_gap
    x_centers   = np.arange(n_props) * group_width

    _figsize  = figsize if figsize is not None else (pc.COLUMN_WIDTH_IN, 3.0)
    _fraction = n_props / maxProportions if maxProportions is not None else 1.0
    _margin   = (1.0 - _fraction) / 2.0
    # Kappenbreite
    _x_range = n_props * group_width
    _capsize  = bar_width * _figsize[0] * _fraction * 72 / _x_range * 0.25

    for mk, md in zip(metricKeys, metricDisplay):  # eigener Plot je Metrik
        direction    = metricDirections[mk]
        # Werte und Std als 2D-Matrix (Domänen x TTrP) sammeln
        means_matrix = np.full((n_domains, n_props), np.nan)
        stds_matrix   = np.full((n_domains, n_props), np.nan)
        best_sim_per_prop = {}  # beste SimMeas je TTrP
        range_matrix = np.full((n_domains, n_props, 2), np.nan)  # worst-w, oracle-w
        valw_matrix = np.full((n_domains, n_props), np.nan)      # val-w

        for pi, prop in enumerate(proportions): # Für jedes TTrP eigene Gruppe von Barplots
            # Bestimme die für diese (Metrik, TTrP) relevanten Configs
            if approach.startswith("mean-w"): # Stufen über alle Maße je Domäne
                for di, domain in enumerate(domains):
                    entry = wStagesDomains.get((approach[len("mean-w"):], prop, domain, mk))
                    if entry is None:
                        continue
                    means_matrix[di, pi], stds_matrix[di, pi] = entry["mean"]
                    range_matrix[di, pi] = (entry["worst"][0], entry["oracle"][0])
                    if "val" in entry:
                        valw_matrix[di, pi] = entry["val"][0]
                continue
            if approach.startswith("best-w"): # Bei gew. Training Auswahl der besten SimMeas
                baseApp    = approach[len("best-w"):]
                candidates = _filter_approaches_domains(
                    all_approach_names, net, prop, configFilter)
                candidates = [c for c in candidates
                              if _config_to_approach(c) == baseApp and "wTrain" in c] # Ausgewählter Ansatz (T, S, wST, ...)

                if net == "all":
                    # SimMeas mit dem besten über Netztypen und Domänen gemittelten Wert
                    sim_groups = {}
                    for c in candidates: # Unterteilung der Einträge nach SimMeas
                        sim = c.split("wTrain")[1].split("_TTrP")[0].strip()
                        sim_groups.setdefault(sim, []).append(c)
                    avg_val_sim = {}
                    for sim, group in sim_groups.items(): # Für jede SimMeas
                        vals = [data_means[d][mk].get(c)
                                for c in group for d in domains
                                if data_means[d][mk].get(c) is not None]
                        if vals:
                            avg_val_sim[sim] = float(np.nanmean(vals))
                    if not avg_val_sim:
                        selected = []
                    else:
                        if direction == "small":
                            best_sim = min(avg_val_sim, key=avg_val_sim.__getitem__)
                        elif direction == "nearZero":
                            best_sim = min(avg_val_sim, key=lambda s: abs(avg_val_sim[s]))
                        else:
                            best_sim = max(avg_val_sim, key=avg_val_sim.__getitem__)
                        selected = sim_groups[best_sim]
                        if showSimName:
                            rawName = best_sim.split()[-1]
                            best_sim_per_prop[pi] = simMeasDisplay.get(rawName, rawName) if simMeasDisplay else rawName
                else:
                    # Config des Netztyps mit dem besten domänengemittelten Wert
                    avg_val = {}
                    for c in candidates: # Für jede SimMeas
                        vals = [data_means[d][mk].get(c)
                                for d in domains if data_means[d][mk].get(c) is not None]
                        if vals:
                            avg_val[c] = float(np.nanmean(vals)) # Mittlere Performance über alle Domänen
                    best_c = _find_best_w_config(
                        list(avg_val.keys()), net, baseApp, avg_val, direction)
                    selected = [best_c] if best_c else []
                    if showSimName and best_c is not None and "wTrain" in best_c:
                        rawName = best_c.split("wTrain")[1].split("_TTrP")[0].strip().split()[-1]
                        best_sim_per_prop[pi] = simMeasDisplay.get(rawName, rawName) if simMeasDisplay else rawName

            elif approach == "all":
                selected = _filter_approaches_domains(
                    all_approach_names, net, prop, configFilter)

            else:  # "S", "T", "ST"
                selected = [c for c in _filter_approaches_domains(
                                all_approach_names, net, prop, configFilter)
                            if _config_to_approach(c) == approach and "wTrain" not in c]

            # Berechne Mittelwert und Std je Domäne aus den gewählten Configs mit bester SimMeas
            for di, domain in enumerate(domains): # Für alle Domänen
                if not selected:
                    continue
                m_vals = [data_means[domain][mk].get(c)
                          for c in selected if data_means[domain][mk].get(c) is not None]
                s_vals = [data_stds[domain][mk].get(c)
                          for c in selected if data_stds[domain][mk].get(c) is not None]
                if m_vals:
                    means_matrix[di, pi] = float(np.nanmean(m_vals))
                if s_vals:
                    stds_matrix[di, pi]  = float(np.nanmean(s_vals))

        fig, ax = plt.subplots(figsize=_figsize)

        # Zeichne Bar-Plots und Standardabweichung
        for di, (domain, color) in enumerate(zip(domains, domainColors)): # Für jede Domäne
            offsets = x_centers + (di - (n_domains - 1) / 2) * bar_width
            ax.bar(
                offsets,
                means_matrix[di, :],
                width=bar_width,
                color=color,
                label=domainLabels.get(domain, domain),
                zorder=3,
                edgecolor="white",
                linewidth=pc.RC_PARAMS["patch.linewidth"],
            )
            ax.errorbar(
                offsets,
                means_matrix[di, :],
                yerr=stds_matrix[di, :],
                fmt="none",
                ecolor="black",
                elinewidth=pc.RC_PARAMS["axes.linewidth"],
                capsize=_capsize,
                capthick=pc.RC_PARAMS["axes.linewidth"],
                zorder=5,
            )
            # worst-w und oracle-w als Pfeile von außen, val-w als Raute
            for pi in np.where(~np.isnan(range_matrix[di, :, 0]))[0]:
                _range_arrows(ax, offsets[pi], range_matrix[di, pi], _capsize, rangeColor)
                if not np.isnan(valw_matrix[di, pi]):
                    ax.plot(offsets[pi], valw_matrix[di, pi], linestyle="none", marker="D",
                            markersize=fontSize * 0.45, markerfacecolor=valColor, markeredgecolor="black",
                            markeredgewidth=0.5, zorder=4)

        ax.set_xticks(x_centers)
        ax.set_xticklabels(proportionLabels, fontsize=fontSize)
        ax.set_ylabel(md, fontsize=fontSize)
        ax.set_xlabel("Target training proportion (TTrP)", fontsize=fontSize)  # wie im Paper
        if yLim is not None:
            ax.set_ylim(yLim)
        else:
            # y-Achse an Balken ± Std, Spanne und Raute anpassen
            vals = np.concatenate([(means_matrix - stds_matrix).ravel(), (means_matrix + stds_matrix).ravel(),
                                   range_matrix.ravel(), valw_matrix.ravel()])
            vals = vals[~np.isnan(vals)]
            if vals.size:
                yMin, yMax = float(vals.min()), float(vals.max())
                span = yMax - yMin if yMax > yMin else 1.0
                ax.set_ylim(yMin - 0.08 * span, yMax + 0.08 * span)

        # Ergänze beste SimMeas
        if showSimName and best_sim_per_prop:
            yLo, yHi = ax.get_ylim()
            yLabel = yLo + 0.02 * (yHi - yLo)
            for pi, sim_name in best_sim_per_prop.items():
                ax.text(x_centers[pi], yLabel, sim_name,
                        ha="center", va="bottom", rotation=0,
                        fontsize=fontSize, color="white",
                        clip_on=True, zorder=5)
        ax.tick_params(axis="both", labelsize=fontSize)
        ax.grid(axis="y", linestyle=":", alpha=0.5)

        # Für die zweizeilige Legende mehr Platz am oberen Rand reservieren.
        _nLegRows = 3 if approach.startswith("mean-w") else 2  # dritte Zeile für Zusatzsymbole
        fig.tight_layout(rect=[_margin, 0, 1.0 - _margin, 0.75 if _nLegRows == 2 else 0.66])

        domain_colors_dict = {domainLabels.get(d, d): domainColors[i]
                              for i, d in enumerate(domains)}
        domain_labels_list = [domainLabels.get(d, d) for d in domains]

        # Legende automatisch zwischen Achsenoberseite und (zweizeiligem) Titel platzieren.
        _axes_top = max(ax.get_position().y1 for ax in fig.get_axes())
        _line_h   = fontSize / 72 / fig.get_size_inches()[1]
        _title_y  = min(1.0 - 0.3 * _line_h, 0.99)
        _legend_y = (_axes_top + _title_y - 2.5 * _line_h) / 2  # 2 Zeilen × 1.25 Zeilenabstand (Titel)

        _extras = None
        if approach.startswith("mean-w"):
            _extras = [("range", "worst-w and oracle-w", rangeColor)]
            if not np.all(np.isnan(valw_matrix)):
                _extras.append(("marker", "val-wST", valColor))
        _draw_legend_bar(fig, aggregation, colors=domain_colors_dict,
                         approaches=domain_labels_list, fontSize=fontSize, y=_legend_y,
                         n_rows=_nLegRows, extras=_extras)

        net_str = "all network types" if net == "all" else net
        app_str = "all approaches" if approach == "all" else approach
        # Titel wie in der Paperfassung; Netz und Ansatz stehen in der Bildunterschrift
        fig.suptitle(
            f"{selectedData} – {md}\nby target domain and TTrP",
            y=_title_y, va="top", fontsize=fontSize,
        )

        safe_mk  = mk.replace(" ", "_").replace("/", "_")
        net_suf  = "" if net == "all" else f"_{net}"
        app_suf  = "" if approach == "all" else f"_{approach.replace('-', '_')}"
        outPath  = os.path.join(
            resultsFolderName,
            f"barplot_domains_{selectedData}_{safe_mk}{net_suf}{app_suf}.pdf",
        )
        fig.savefig(outPath, format="pdf", dpi=300)
        print(f"Domänen-Balkenplot gespeichert: {outPath}")
        plt.close(fig)
