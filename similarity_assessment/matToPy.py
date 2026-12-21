# -*- coding: utf-8 -*-
"""
Created on Thu Oct 10 15:43:00 2024
@author: Marcel Braig

Wandelt die von mymain_TimeSeriesSimilarityFunctions_v40.m gespeicherten Ähnlichkeitsdistanzmatrizen
(<dataSource>_simMatrixForPyTransfer_Domain-<Target>_SimMeas-<Kategorie> <Maß>.mat) in Pickle-Dateien
simMatrixPy_Domain-<Target>_SimMeas-<Kategorie> <Maß>.pkl um, die das Python-Training liest
(Ordner weighted_training/Data/<Filter|Bearing>/simMats<Filter|Bearing>_<Ergebnisordner>/).
Inhalt je Datei: [target, simMeas, namesDomains, simMat].

Aufruf:
    python matToPy.py <Ordner mit den .mat-Dateien> [<Ausgabeordner>]
Ohne Ausgabeordner werden die .pkl-Dateien in den Eingabeordner geschrieben.
"""

import os
import pickle  # File speichern
import sys

import numpy as np
import scipy.io as spio  # Matlab Datei lesen


def convert(directory, outDir=None):
    """Wandelt alle *_simMatrixForPyTransfer_*.mat in directory um und gibt die Liste der erzeugten Dateien zurück."""
    outDir = outDir or directory
    os.makedirs(outDir, exist_ok=True)
    files = sorted(f for f in os.listdir(directory) if "_simMatrixForPyTransfer_" in f and f.endswith(".mat"))
    if not files:
        raise FileNotFoundError(f"Keine *_simMatrixForPyTransfer_*.mat-Dateien in {directory}")
    written = []
    for file in files:
        filePath = os.path.join(directory, file)
        print(f"Processing: {file}")
        try:  # MAT bis v7.2
            mat = spio.loadmat(filePath, squeeze_me=True)
            mat73Format = False
        except NotImplementedError:  # MAT v7.3 (HDF5)
            import mat73  # nur für v7.3-Dateien nötig
            mat = mat73.loadmat(filePath)
            mat73Format = True

        target = mat["target"]
        namesDomains = mat["namesDomains"]
        if mat73Format:
            namesDomains = np.array(namesDomains, dtype=object)
        simMat = mat["simMat"]
        simMeas = mat["simMeas"]

        saveName = "simMatrixPy" + file[file.index("_Domain-"):].removesuffix(".mat") + ".pkl"
        outPath = os.path.join(outDir, saveName)
        with open(outPath, "wb") as f:
            pickle.dump([target, simMeas, namesDomains, simMat], f)
        written.append(outPath)
    return written


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("Aufruf: python matToPy.py <Ordner mit den .mat-Dateien> [<Ausgabeordner>]")
    out = convert(sys.argv[1], sys.argv[2] if len(sys.argv) == 3 else None)
    print(f"{len(out)} Dateien geschrieben.")
