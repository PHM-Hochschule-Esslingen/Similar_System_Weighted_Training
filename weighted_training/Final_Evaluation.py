"""
Autor: Marcel Braig
Version: 5.0
Datum: 14.12.2026
Finale Auswertung der gespeicherten Ergebnisdateien: Zusammenführung der Metriken über
alle Netztypen und Domänen, Wilcoxon-Signifikanztest, Laden der kombinierten Ergebnisse
sowie Überprüfung der Konsistenz von Datenaufteilungen.
"""

# Bibliotheken einladen

# Standard Bibliotheken
import os
import glob
import pickle
import re
import argparse
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

# Eigene Bibliotheken
from Helper_Functions import split_by_i_char, generate_dictionary_with_auto_keys, domain_sort_key
from Final_Evaluation_Latex_Export import generate_latex_tables, generate_bar_plots, generate_bar_plots_domains, compute_w_stages, compute_w_stages_domains
import Plot_Config as pc

# Ordner mit den Ergebnisordnern der Einzelkonfigurationen
# ACHTUNG: Bei ONLY_PLOT = False werden hier alle Dateien mit dem Datensatznamen gelöscht und neu erzeugt
resultsFolderName = "Results"


def Final_Evaluation_Combination(selectedData):
    """
    Liest für jeden ausgewerteten Netztyp die gespeicherten Metrik-Dateien ein (gemittelt über alle Target-Domänen
    sowie separat für jede Target-Domäne) und kombiniert sie zu jeweils einer einzigen Datei pro Evaluationsart
    (Test_S / Test_T).

    Parameter:
    - selectedData (str): Name des Datensatzes ("Filter" oder "Bearing").

    Rückgabe:
    - None: Ergebnisse werden als .pkl-Dateien im resultsFolderName gespeichert.
    """

    # Metrikmittelwerte und -standardabweichungen aller Netztypen in eine Datei schreiben

    global resultsFolderName

    # Lösche alte Dateien
    existingFiles = glob.glob("./" + resultsFolderName + "/FINAL_metric_allNets_allDomains_" + selectedData + "*") # Speicherdateien
    for i in existingFiles: os.remove(i)

    existingFiles = glob.glob("./" + resultsFolderName + "/FINAL_metric_allNets_sepDomains_" + selectedData + "*") # Speicherdateien
    for i in existingFiles: os.remove(i)

    existingFiles = glob.glob("./" + resultsFolderName + "/FINAL_metricWithWilcoxon_allNets_allDomains_" + selectedData + "*") # Speicherdateien
    for i in existingFiles: os.remove(i)

    existingFiles = glob.glob("./" + resultsFolderName + "/FINAL_metricWithWilcoxon_allNets_sepDomains_" + selectedData + "*") # Speicherdateien
    for i in existingFiles: os.remove(i)

    existingFiles = glob.glob("./" + resultsFolderName + "/FINAL_finalEpochs_allNets_" + selectedData + "*") # Speicherdateien
    for i in existingFiles: os.remove(i)

    # Bestimme existierende Netztypen die ausgewertet wurden
    existingFolders = next(os.walk(resultsFolderName))[1]
    existingFolders = sorted([s for s in existingFolders if selectedData in s and "densityRatio" not in s]) # nur Ordner des Datensatzes, ohne densityRatio

    # Prüfen, ob die Train/Val/Test-Aufteilung je Iteration in allen Konfigurationsordnern identisch ist
    verifyDataSplits(existingFolders=existingFolders, basePath=resultsFolderName)

    if selectedData == "Bearing":
        taskType = "Classification"
    elif selectedData == "Filter":
        taskType = "Regression"
    else:
        raise Exception("Unbekannter Datensatz")

    for subsIdx in range(0,2):  # je Evaluationsart (Test auf S oder T)

        if taskType == "Classification":
            allnetComDict = {}
            allnetMeanDict = {}
            allnetMedianDict = {}
            allnetStdDict = {}

            allnetComDictSepDomains = {}
            allnetMeanDictSepDomains = {}
            allnetMedianDictSepDomains = {}
            allnetStdDictSepDomains = {}

        elif taskType == "Regression":
            allnetComDictMean = {}
            allnetMeanDictMean = {}
            allnetStdDictMean = {}
            allnetComDictMedian = {}
            allnetMedianDictMedian = {}
            allnetStdDictMedian = {}

            allnetComDictMeanSepDomains = {}
            allnetMeanDictMeanSepDomains = {}
            allnetStdDictMeanSepDomains = {}
            allnetComDictMedianSepDomains = {}
            allnetMedianDictMedianSepDomains = {}
            allnetStdDictMedianSepDomains = {}

        firstIdx = 0
        firstIdxSepDomains = 0

        subs = ""

        for folder in existingFolders:  # je Netztyp

            # Evaluationsarten
            differentEvaluations = ["Test_S", "Test_T"]

            subs = differentEvaluations[subsIdx]


            # 1. Mittelung über alle Durchläufe und Target-Domänen
            fileName = resultsFolderName + "/" + folder + "/FINAL_metric_allTDomains_allIt-" + subs + ".pkl"  # Speicherdatei

            if not os.path.isfile(fileName):
                print("Datei existiert nicht: " + fileName)
            else:
                file = open(fileName,'rb') # Lade Speicherdatei
                if taskType == "Classification":
                    comDict, meanDict, medianDict, stdDict = pickle.load(file)
                elif taskType == "Regression":
                    comDictMean, meanDictMean, stdDictMean, comDictMedian, medianDictMedian, stdDictMedian = pickle.load(file)
                file.close()

                netNames = folder.split("_", 1)[1] # Netztyp

                if taskType == "Classification":
                    allnetMeanDict, allnetStdDict, allnetComDict, allnetMedianDict \
                        = combine_files_helper_fct(taskType=taskType, firstIdx=firstIdx, folderCut=netNames,
                                                   mean=allnetMeanDict, std=allnetStdDict, com=allnetComDict,
                                                   meanDict=meanDict, stdDict=stdDict, comDict=comDict,
                                                   classificMedian=allnetMedianDict , classificMedianDict=medianDict)

                elif taskType == "Regression":

                    allnetMeanDictMean, allnetStdDictMean, allnetComDictMean \
                        = combine_files_helper_fct(taskType=taskType, firstIdx=firstIdx, folderCut=netNames,
                                                   mean=allnetMeanDictMean, std=allnetStdDictMean, com=allnetComDictMean,
                                                   meanDict=meanDictMean, stdDict=stdDictMean, comDict=comDictMean)

                    allnetMedianDictMedian, allnetStdDictMedian, allnetComDictMedian \
                        = combine_files_helper_fct(taskType=taskType, firstIdx=firstIdx, folderCut=netNames,
                                                   mean=allnetMedianDictMedian, std=allnetStdDictMedian, com=allnetComDictMedian,
                                                   meanDict=medianDictMedian, stdDict=stdDictMedian, comDict=comDictMedian)

                firstIdx = firstIdx + 1


            # 2. Mittelung je Target-Domäne
            fileName = resultsFolderName + "/" + folder + "/FINAL_metric_sepTDomains_allIt-" + subs + ".pkl"

            if not os.path.isfile(fileName):
                print("Datei existiert nicht: " + fileName)
            else:
                file = open(fileName,'rb') # Lade Speicherdatei
                if taskType == "Classification":
                    comDict, meanDict, medianDict, stdDict = pickle.load(file)
                    targetNames = list(comDict.keys())
                elif taskType == "Regression":
                    comDictMean, meanDictMean, stdDictMean, comDictMedian, medianDictMedian, stdDictMedian = pickle.load(file)
                    targetNames = list(comDictMean.keys())
                else:
                    raise Exception("taskType muss Classification oder Regression sein.")
                file.close()

                # Sortieren der Target Namen
                targetNames = sorted(targetNames, key=domain_sort_key)

                netNames = folder.split("_", 1)[1] # Netztyp


                for curTarget in targetNames: # Für alle Target Domänen

                    if taskType == "Classification":
                        if curTarget not in allnetMeanDictSepDomains: allnetMeanDictSepDomains[curTarget] = {}
                        if curTarget not in allnetStdDictSepDomains: allnetStdDictSepDomains[curTarget] = {}
                        if curTarget not in allnetComDictSepDomains: allnetComDictSepDomains[curTarget] = {}
                        if curTarget not in allnetMedianDictSepDomains: allnetMedianDictSepDomains[curTarget] = {}

                        [allnetMeanDictSepDomains[curTarget],
                         allnetStdDictSepDomains[curTarget],
                         allnetComDictSepDomains[curTarget],
                         allnetMedianDictSepDomains[curTarget]] \
                            = combine_files_helper_fct(taskType=taskType, firstIdx=firstIdxSepDomains,
                                                       folderCut=netNames,
                                                       mean=allnetMeanDictSepDomains[curTarget], std=allnetStdDictSepDomains[curTarget],
                                                       com=allnetComDictSepDomains[curTarget],
                                                       meanDict=meanDict[curTarget], stdDict=stdDict[curTarget],
                                                       comDict=comDict[curTarget],
                                                       classificMedian=allnetMedianDictSepDomains[curTarget],
                                                       classificMedianDict=medianDict[curTarget])

                    elif taskType == "Regression":
                        if curTarget not in allnetMeanDictMeanSepDomains: allnetMeanDictMeanSepDomains[curTarget] = {}
                        if curTarget not in allnetStdDictMeanSepDomains: allnetStdDictMeanSepDomains[curTarget] = {}
                        if curTarget not in allnetComDictMeanSepDomains: allnetComDictMeanSepDomains[curTarget] = {}
                        if curTarget not in allnetMedianDictMedianSepDomains: allnetMedianDictMedianSepDomains [curTarget] = {}
                        if curTarget not in allnetStdDictMedianSepDomains: allnetStdDictMedianSepDomains[curTarget] = {}
                        if curTarget not in allnetComDictMedianSepDomains: allnetComDictMedianSepDomains[curTarget] = {}

                        [allnetMeanDictMeanSepDomains[curTarget],
                         allnetStdDictMeanSepDomains[curTarget],
                         allnetComDictMeanSepDomains[curTarget]] \
                            = combine_files_helper_fct(taskType=taskType, firstIdx=firstIdxSepDomains,
                                                       folderCut=netNames,
                                                       mean=allnetMeanDictMeanSepDomains[curTarget], std=allnetStdDictMeanSepDomains[curTarget],
                                                       com=allnetComDictMeanSepDomains[curTarget],
                                                       meanDict=meanDictMean[curTarget], stdDict=stdDictMean[curTarget],
                                                       comDict=comDictMean[curTarget])

                        [allnetMedianDictMedianSepDomains[curTarget],
                         allnetStdDictMedianSepDomains[curTarget],
                         allnetComDictMedianSepDomains[curTarget]] \
                            = combine_files_helper_fct(taskType=taskType, firstIdx=firstIdxSepDomains,
                                                       folderCut=netNames,
                                                       mean=allnetMedianDictMedianSepDomains[curTarget], std=allnetStdDictMedianSepDomains[curTarget],
                                                       com=allnetComDictMedianSepDomains[curTarget],
                                                       meanDict=medianDictMedian[curTarget], stdDict=stdDictMedian[curTarget],
                                                       comDict=comDictMedian[curTarget])

                firstIdxSepDomains = firstIdxSepDomains + 1


        # Speichern der kombinierten Datei
        file = open(resultsFolderName + "/FINAL_metric_allNets_allDomains_" + selectedData + "_" + subs.split("-")[-1] + ".pkl", "xb")
        if taskType == "Classification":
            pickle.dump([allnetComDict, allnetMeanDict, allnetMedianDict, allnetStdDict], file)
        elif taskType == "Regression":
            pickle.dump([allnetComDictMean, allnetMeanDictMean, allnetStdDictMean, allnetComDictMedian, allnetMedianDictMedian, allnetStdDictMedian], file)
        file.close()

        file = open(resultsFolderName + "/FINAL_metric_allNets_sepDomains_" + selectedData + "_" + subs.split("-")[-1] + ".pkl", "xb")
        if taskType == "Classification":
            pickle.dump([allnetComDictSepDomains, allnetMeanDictSepDomains, allnetMedianDictSepDomains, allnetStdDictSepDomains], file)
        elif taskType == "Regression":
            pickle.dump([allnetComDictMeanSepDomains, allnetMeanDictMeanSepDomains, allnetStdDictMeanSepDomains,
                         allnetComDictMedianSepDomains, allnetMedianDictMedianSepDomains, allnetStdDictMedianSepDomains], file)
        file.close()


    # Trainingsepochen und Iterationszahlen der Hyperparameteroptimierung zusammentragen
    allTotalEpochs = dict()
    allTotalEpochsRetrain = dict()
    allTotalEpochsFinetuning = dict()
    allHypOptIterationsCounts = dict()

    missingPerFile = {
        "FINAL_finalEpochs.pkl": [],
        "FINAL_finalEpochsRetrain.pkl": [],
        "FINAL_finalEpochsFinetuning.pkl": [],
        "FINAL_hypOptIterationsCounts.pkl": []
    }

    # Für jedes Netz einzeln
    for folder in existingFolders:  # je Netztyp
        for fileName, targetDict in [
            ("FINAL_finalEpochs.pkl", allTotalEpochs),
            ("FINAL_finalEpochsRetrain.pkl", allTotalEpochsRetrain),
            ("FINAL_finalEpochsFinetuning.pkl", allTotalEpochsFinetuning),
            ("FINAL_hypOptIterationsCounts.pkl", allHypOptIterationsCounts)
        ]:
            folderPath = os.path.join(resultsFolderName, folder, fileName)
            if os.path.exists(folderPath):
                with open(folderPath, "rb") as f:
                    targetDict[folder] = pickle.load(f)
            else:
                missingPerFile[fileName].append(folder)

    # Warnungen ausgeben
    optionalFiles = ("FINAL_finalEpochsRetrain.pkl", "FINAL_finalEpochsFinetuning.pkl")
    for fileName, missingFolders in missingPerFile.items():
        if not missingFolders:
            continue
        if fileName in optionalFiles and len(existingFolders) - len(missingFolders) == 0:
            continue
        for folder in missingFolders:
            print(f"Warning: {fileName} not found for '{folder}'. Skipping...")

    # Alle Netze zusammenführen und sortieren
    for targetDict, outputName in [
        (allTotalEpochs, "FINAL_finalEpochs_allNets.pkl"),
        (allTotalEpochsRetrain, "FINAL_finalEpochsRetrain_allNets.pkl"),
        (allTotalEpochsFinetuning, "FINAL_finalEpochsFinetuning_allNets.pkl"),
        (allHypOptIterationsCounts, "FINAL_hypOptIterationsCounts_allNets.pkl")
    ]:
        if not targetDict:  # keine Daten geladen
            continue

        allNetsCombinedList = []
        for configName, domains in targetDict.items(): # Alle Netze
            for domainKey, epochList in domains.items(): # Alle Target-Domänen
                if isinstance(epochList, list):
                    allNetsCombinedList.extend(epochList)
        if allNetsCombinedList and isinstance(allNetsCombinedList[0], dict):
            targetDict['allNetsCombined'] = {
                'performed_wrongPairing': np.array(sorted([e['performed'] for e in allNetsCombinedList], reverse=True)),
                'bestIteration_wrongPairing': np.array(sorted([e['bestIteration'] for e in allNetsCombinedList], reverse=True)),
            }
        else:
            targetDict['allNetsCombined'] = np.array(sorted(allNetsCombinedList, reverse=True))  # Speichere die endgültige sortierte Liste

        # Speichere die finale Auswertungsdatei
        outputPath = os.path.join(resultsFolderName, outputName)
        with open(outputPath, "wb") as f:
            pickle.dump(targetDict, f)

        print(f"Done! Combined {len(targetDict)} configurations into {outputPath}")

    # enforcementPowerLaw_a aus den bestHyperparameters-Dateien zusammentragen
    allEnforcementPowerLawA = dict()
    for folder in existingFolders:
        domainSubfolders = sorted(next(os.walk(os.path.join(resultsFolderName, folder)))[1], key=domain_sort_key)
        folderData = {}
        for domain in domainSubfolders:
            hypFiles = glob.glob(os.path.join(resultsFolderName, folder, domain, "bestHyperparameters_it*.pkl"))
            hypFiles = [f for f in hypFiles if "_iterationsCount" not in f]
            hypFiles = sorted(hypFiles, key=lambda f: int(re.search(r'_it(\d+)\.pkl', f).group(1)))
            aValues = []
            for curIter in hypFiles:
                with open(curIter, "rb") as f:
                    hyperparams = pickle.load(f)
                if "enforcementPowerLaw_a" in hyperparams:
                    aValues.append(hyperparams["enforcementPowerLaw_a"])
            if aValues:
                folderData[domain] = aValues
        if folderData:
            allEnforcementPowerLawA[folder] = folderData

    if allEnforcementPowerLawA:
        allEnforcementPowerLawA['allNetsCombined'] = np.array(
            sorted([a for domainDict in allEnforcementPowerLawA.values()
                    for aList in domainDict.values() for a in aList], reverse=False))
        outputPath = os.path.join(resultsFolderName, "FINAL_enforcementPowerLaw_a_allNets.pkl")
        with open(outputPath, "wb") as f:
            pickle.dump(allEnforcementPowerLawA, f)
        print(f"Done! Combined enforcementPowerLaw_a from {len(allEnforcementPowerLawA) - 1} configurations into {outputPath}")


def combine_files_helper_fct(taskType, firstIdx, folderCut, mean, std, com, meanDict, stdDict, comDict, classificMedian=None, classificMedianDict=None):
    """
    Hilfsfunktion, die die Metriken eines einzelnen Netztyps in die gemeinsamen Ergebnis-Dictionaries einfügt.

    Parameter:
    - taskType (str): "Classification" oder "Regression".
    - firstIdx (int): Gibt an, ob es sich um den ersten Netztyp handelt (dann werden die
      Sub-Dictionaries erzeugt).
    - folderCut (str): Bezeichner des aktuellen Netztyps (Schlüssel in den Ziel-Dictionaries).
    - mean, std, com (dict): Ziel-Dictionaries für Mittelwert, Standardabweichung und
      kombinierte Werte.
    - meanDict, stdDict, comDict (dict): Quell-Dictionaries des aktuellen Netztyps.
    - classificMedian (dict | None): Ziel-Dictionary für den Median (nur Klassifikation).
    - classificMedianDict (dict | None): Quell-Dictionary des Medians (nur Klassifikation).

    Rückgabe:
    - tuple: (mean, std, com) bei Regression; (mean, std, com, classificMedian) bei
      Klassifikation.
    """

    # Bestimme Metriken
    if taskType == "Classification":
        allMetrics = list(meanDict["weighted avg"].keys()) # Bestimme Metriken
        allMetrics.remove("support")  # Support ist keine Gütemetrik
        allMetrics = [s + "_weighted avg" for s in allMetrics] # Anhängen von _weighted avg
        allMetrics.append("accuracy") # Accuracy hinzufügen

    elif taskType == "Regression":
        allMetrics  = list(meanDict.keys()) # Bestimme Metriken

    else:
        raise Exception("taskType muss Classification oder Regression sein.")

    # Erstelle Dict mit Metriken als Key und als Einträge ein weiteres Dict mit Netztypen als Keys
    for metrics in allMetrics:
        if firstIdx == 0: # Erstellen der Sub-Dicts
            mean[metrics] = {}
            std[metrics] = {}
            com[metrics] = {}
            if taskType == "Classification":
                classificMedian[metrics] = {}


        if taskType == "Classification":
            if metrics == "accuracy":
                com[metrics][folderCut] = comDict[metrics]
                mean[metrics][folderCut] = meanDict[metrics]
                std[metrics][folderCut] = stdDict[metrics]
                classificMedian[metrics][folderCut] = classificMedianDict[metrics]
            else:
                com[metrics][folderCut] = comDict["weighted avg"][metrics.split("_")[0]]
                mean[metrics][folderCut] = meanDict["weighted avg"][metrics.split("_")[0]]
                std[metrics][folderCut] = stdDict["weighted avg"][metrics.split("_")[0]]
                classificMedian[metrics][folderCut] = classificMedianDict["weighted avg"][metrics.split("_")[0]]

        elif taskType == "Regression":
            com[metrics][folderCut] = comDict[metrics]
            mean[metrics][folderCut] = meanDict[metrics]
            std[metrics][folderCut] = stdDict[metrics]

    if taskType == "Classification": # Bei Klassifikation
        return mean, std, com, classificMedian

    return mean, std, com # Bei Regression


def wilcoxon_test(selectedData, confidenceLevel, largeBest, smallBest, nearZeroBest):
    """
    Liest die kombinierten Metrik-Dateien und führt für jede Metrik, jeden Netztyp und jede Target-
    Trainingsdatenmenge einen Wilcoxon Signed-Rank Test durch, um statistisch signifikante Unterschiede zwischen
    dem besten Netz und allen anderen Netzen zu bestimmen.

    Parameter:
    - selectedData (str): Name des Datensatzes ("Filter" oder "Bearing").
    - confidenceLevel (float): Signifikanzniveau (z. B. 0.05).
    - largeBest (list[str] | None): Metriken, bei denen ein größerer Wert besser ist.
    - smallBest (list[str] | None): Metriken, bei denen ein kleinerer Wert besser ist.
    - nearZeroBest (list[str] | None): Metriken, bei denen Nähe zu 0 am besten ist.

    Rückgabe:
    - None: Ergebnisse werden als .pkl-Dateien im resultsFolderName gespeichert.
    """

    global resultsFolderName

    if selectedData == "Bearing":
        taskType = "Classification"
    elif selectedData == "Filter":
        taskType = "Regression"
    else:
        raise Exception("Unbekannter Datensatz")

    # Ergebnisse des Wilcoxon-Tests ergänzen (bestNet, wilcoxonScore, notSigWorse)

    # Signifikanzanalyse je Netztyp und Target-Trainingsdatenmenge
    netTypes = ["MLP", "CNN", "TCN", "LSTM", "GRU"]
    # Welche Target-Trainingsdatenmengen sollen betrachtet werden
    targetTrainingSize = ["TTrP1", "TTrP0.9", "TTrP0.8", "TTrP0.7", "TTrP0.6", "TTrP0.5", "TTrP0.4", "TTrP0.3", "TTrP0.2", "TTrP0.1"]

    differentEvaluations = ["Test_S", "Test_T"]

    for curEval in differentEvaluations:  # je Evaluationsart (Test auf S oder T)

        # Über alle Domänen
        fileName = r"./" + resultsFolderName + "/FINAL_metric_allNets_allDomains_" + selectedData + "_" + curEval + ".pkl"
        file = open(fileName,'rb') # Lade Speicherdatei
        if taskType == "Classification":
            allnetComDict, allnetMeanDict, allnetMedianDict, allnetStdDict = pickle.load(file)
        elif taskType == "Regression":
            allnetComDictMean, allnetMeanDictMean, allnetStdDictMean, allnetComDictMedian, allnetMedianDictMedian, allnetStdDictMedian = pickle.load(file)
        file.close()

        if taskType == "Classification":
            bestNetMean, wilcoxonScoreMean, notSigWorseMean = \
                wilcoxon_test_helper(confidenceLevel=confidenceLevel, netTypes=netTypes, targetTrainingSize=targetTrainingSize,
                                     largeBest=largeBest, smallBest=smallBest, nearZeroBest=nearZeroBest, allnetCom=allnetComDict,
                                     allnetMeanDict=allnetMeanDict)

            bestNetMedian, wilcoxonScoreMedian, notSigWorseMedian = \
                wilcoxon_test_helper(confidenceLevel=confidenceLevel, netTypes=netTypes, targetTrainingSize=targetTrainingSize,
                                     largeBest=largeBest, smallBest=smallBest, nearZeroBest=nearZeroBest, allnetCom=allnetComDict,
                                     allnetMeanDict=allnetMedianDict)

        elif taskType == "Regression":
            bestNetMean, wilcoxonScoreMean, notSigWorseMean = \
                wilcoxon_test_helper(confidenceLevel=confidenceLevel, netTypes=netTypes, targetTrainingSize=targetTrainingSize,
                                     largeBest=largeBest, smallBest=smallBest, nearZeroBest=nearZeroBest, allnetCom=allnetComDictMean,
                                     allnetMeanDict=allnetMeanDictMean)

            bestNetMedian, wilcoxonScoreMedian, notSigWorseMedian = \
                wilcoxon_test_helper(confidenceLevel=confidenceLevel, netTypes=netTypes, targetTrainingSize=targetTrainingSize,
                                     largeBest=largeBest, smallBest=smallBest, nearZeroBest=nearZeroBest, allnetCom=allnetComDictMedian,
                                     allnetMeanDict=allnetMedianDictMedian)

        # Ergänzte Datei speichern
        fileName = r"./" + resultsFolderName + "/FINAL_metricWithWilcoxon_allNets_allDomains_" + selectedData + "_" + curEval + ".pkl"
        file = open(fileName, 'wb')
        if taskType == "Classification":
            pickle.dump([allnetComDict, allnetMeanDict, allnetMedianDict, allnetStdDict,
                         bestNetMean, wilcoxonScoreMean, notSigWorseMean,
                         bestNetMedian, wilcoxonScoreMedian, notSigWorseMedian], file)
        elif taskType == "Regression":
            pickle.dump([allnetComDictMean, allnetMeanDictMean, allnetStdDictMean,
                         allnetComDictMedian, allnetMedianDictMedian, allnetStdDictMedian,
                         bestNetMean, wilcoxonScoreMean, notSigWorseMean,
                         bestNetMedian, wilcoxonScoreMedian, notSigWorseMedian], file)
        file.close()

        # Jede Domäne separat
        fileName = r"./" + resultsFolderName + "/FINAL_metric_allNets_sepDomains_" + selectedData + "_" + curEval + ".pkl"
        file = open(fileName,'rb') # Lade Speicherdatei
        if taskType == "Classification":
            allnetComDictSepDomains, allnetMeanDictSepDomains, allnetMedianDictSepDomains, allnetStdDictSepDomains = pickle.load(file)
            keys = list(allnetComDictSepDomains.keys())
        elif taskType == "Regression":
            allnetComDictMeanSepDomains, allnetMeanDictMeanSepDomains, allnetStdDictMeanSepDomains, \
            allnetComDictMedianSepDomains, allnetMedianDictMedianSepDomains, allnetStdDictMedianSepDomains = pickle.load(file)
            keys = list(allnetComDictMeanSepDomains.keys())
        file.close()

        bestNetMeanSepDomains = {k: None for k in keys}
        wilcoxonScoreMeanSepDomains = {k: None for k in keys}
        notSigWorseMeanSepDomains = {k: None for k in keys}
        bestNetMedianSepDomains = {k: None for k in keys}
        wilcoxonScoreMedianSepDomains = {k: None for k in keys}
        notSigWorseMedianSepDomains = {k: None for k in keys}

        for curDom in keys:

            if taskType == "Classification":
                bestNetMeanSepDomains[curDom], wilcoxonScoreMeanSepDomains[curDom], notSigWorseMeanSepDomains[curDom] = \
                    wilcoxon_test_helper(confidenceLevel=confidenceLevel, netTypes=netTypes, targetTrainingSize=targetTrainingSize,
                                         largeBest=largeBest, smallBest=smallBest, nearZeroBest=nearZeroBest,
                                         allnetCom=allnetComDictSepDomains[curDom], allnetMeanDict=allnetMeanDictSepDomains[curDom])

                bestNetMedianSepDomains[curDom], wilcoxonScoreMedianSepDomains[curDom], notSigWorseMedianSepDomains[curDom] = \
                    wilcoxon_test_helper(confidenceLevel=confidenceLevel, netTypes=netTypes, targetTrainingSize=targetTrainingSize,
                                         largeBest=largeBest, smallBest=smallBest, nearZeroBest=nearZeroBest,
                                         allnetCom=allnetComDictSepDomains[curDom], allnetMeanDict=allnetMedianDictSepDomains[curDom])

            elif taskType == "Regression":
                bestNetMeanSepDomains[curDom], wilcoxonScoreMeanSepDomains[curDom], notSigWorseMeanSepDomains[curDom] = \
                    wilcoxon_test_helper(confidenceLevel=confidenceLevel, netTypes=netTypes, targetTrainingSize=targetTrainingSize,
                                     largeBest=largeBest, smallBest=smallBest, nearZeroBest=nearZeroBest,
                                     allnetCom=allnetComDictMeanSepDomains[curDom], allnetMeanDict=allnetMeanDictMeanSepDomains[curDom])

                bestNetMedianSepDomains[curDom], wilcoxonScoreMedianSepDomains[curDom], notSigWorseMedianSepDomains[curDom] = \
                    wilcoxon_test_helper(confidenceLevel=confidenceLevel, netTypes=netTypes, targetTrainingSize=targetTrainingSize,
                                     largeBest=largeBest, smallBest=smallBest, nearZeroBest=nearZeroBest,
                                     allnetCom=allnetComDictMedianSepDomains[curDom], allnetMeanDict=allnetMedianDictMedianSepDomains[curDom])

        # Ergänzte Datei speichern
        fileName = r"./" + resultsFolderName + "/FINAL_metricWithWilcoxon_allNets_sepDomains_" + selectedData + "_" + curEval + ".pkl"
        file = open(fileName, 'wb')
        if taskType == "Classification":
            pickle.dump([allnetComDictSepDomains, allnetMeanDictSepDomains, allnetMedianDictSepDomains, allnetStdDictSepDomains,
                        bestNetMeanSepDomains, wilcoxonScoreMeanSepDomains, notSigWorseMeanSepDomains,
                        bestNetMedianSepDomains, wilcoxonScoreMedianSepDomains, notSigWorseMedianSepDomains], file)
        elif taskType == "Regression":
            pickle.dump([allnetComDictMeanSepDomains, allnetMeanDictMeanSepDomains, allnetStdDictMeanSepDomains,
                        allnetComDictMedianSepDomains, allnetMedianDictMedianSepDomains, allnetStdDictMedianSepDomains,
                        bestNetMeanSepDomains, wilcoxonScoreMeanSepDomains, notSigWorseMeanSepDomains,
                        bestNetMedianSepDomains, wilcoxonScoreMedianSepDomains, notSigWorseMedianSepDomains], file)
        file.close()


def wilcoxon_test_helper(confidenceLevel, netTypes, targetTrainingSize, largeBest, smallBest,
                        nearZeroBest, allnetCom, allnetMeanDict):
    """
    Führt den Wilcoxon Signed-Rank Test für alle Metriken, Netztypen und Target-Trainingsdatenmengen durch.

    Parameter:
    - confidenceLevel (float): Signifikanzniveau des Wilcoxon-Tests.
    - netTypes (list[str]): Zu betrachtende Netztypen (z. B. ["MLP", "CNN", ...]).
    - targetTrainingSize (list[str]): Zu betrachtende Target-Trainingsdatenmengen
      (z. B. ["TTrP1", "TTrP0.5", ...]).
    - largeBest (list[str]): Metriken, bei denen ein größerer Wert besser ist.
    - smallBest (list[str]): Metriken, bei denen ein kleinerer Wert besser ist.
    - nearZeroBest (list[str]): Metriken, bei denen Nähe zu 0 am besten ist.
    - allnetCom (dict): Kombinierte Einzelwerte aller Netze je Metrik (für den Test).
    - allnetMeanDict (dict): Mittlere/mediane Werte aller Netze je Metrik (zur Bestimmung
      des besten Netzes).

    Rückgabe:
    - tuple[dict, dict, dict]: (bestNet, wilcoxonScore, notSigWorse) – bestes Netz,
      p-Werte des Tests, Namen der nicht signifikant schlechteren Netze.
    """

    bestNet = {}  # bestes Netz je Metrik
    wilcoxonScore = {}  # 1 = nicht signifikant schlechter als das beste Netz
    notSigWorse = {}  # Netze, die nicht signifikant schlechter sind

    # Existierende Netztypen
    existingConfig = list(allnetCom[list(allnetCom)[0]].keys())
    matchingNetTypes = [sel for sel in netTypes if any(sel in exis for exis in existingConfig)]

    # Bestimme existierende Target-Trainingsdatenmengen
    matchingTargetTrainingSize = [sel for sel in targetTrainingSize if any(sel in exis for exis in existingConfig)]

    allKeys = list(allnetCom.keys())
    for curMetric in allKeys: # Für jede Metrik

        notSigWorse[curMetric] = {}
        wilcoxonScore[curMetric] = {}
        bestNet[curMetric] = {}

        # Für jeden existierenden Netztyp
        for curNet in matchingNetTypes:

            wilcoxonScore[curMetric][curNet] = {}
            bestNet[curMetric][curNet] = {}
            notSigWorse[curMetric][curNet] = {}

            # Für jede existierende Target-Trainingsdatenmenge
            for curTargetTrainingSize in matchingTargetTrainingSize:

                wilcoxonScore[curMetric][curNet][curTargetTrainingSize] = {}
                bestNet[curMetric][curNet][curTargetTrainingSize] = {}
                notSigWorse[curMetric][curNet][curTargetTrainingSize]= []

                # Bestimme zutreffende Netze und TargetTrainingSize in existingConfig
                selNetTypes = [string for string in existingConfig if (curNet in string and curTargetTrainingSize in string)]
                # Herauspicken der Ergebnisse
                filtered_dict = {key: allnetMeanDict[curMetric][key] for key in selNetTypes if key in allnetMeanDict[curMetric]}


                # Bestes Netz anhand des Mittelwerts (bei Gleichstand mehrere)
                if any(curMetric == x for x in largeBest):
                    max_val = max(filtered_dict.values())
                    bestKeys = [k for k, v in filtered_dict.items() if v == max_val] # Key mit maximalem Element
                elif any(curMetric == x for x in smallBest):
                    min_val = min(filtered_dict.values())
                    bestKeys = [k for k, v in filtered_dict.items() if v == min_val] # Key mit minimalem Element
                elif any(curMetric == x for x in nearZeroBest):
                    min_abs = min(abs(v) for v in filtered_dict.values())
                    bestKeys = [k for k, v in filtered_dict.items() if abs(v) == min_abs] # Key mit minimalem absoluten Element
                else:
                    raise Exception("Unbekannte Metrik.")

                bestNet[curMetric][curNet][curTargetTrainingSize] = bestKeys

                # Werte vorher in einen einheitlichen Fehler umrechnen (kleiner = besser)
                for curN in selNetTypes: # Für jedes der herausgepickten Netze

                    if curN in bestKeys:

                        wilcoxonScore[curMetric][curNet][curTargetTrainingSize][curN] = float("NaN")
                        notSigWorse[curMetric][curNet][curTargetTrainingSize].append(curN)

                    else:

                        # H0: Vergleichsnetz nicht schlechter, H1: Median(error_comp - error_best) > 0


                        # Bei mehreren besten Netzen: signifikant schlechter nur gegenüber allen

                        is_significantly_worse_against_all = True
                        pvalues_against_best = []  # p-Werte speichern

                        # Fehlertransformation für die Netze
                        for b in bestKeys:
                            if curMetric in largeBest:
                                # größer ist besser -> Fehler = -Wert
                                error_best = [-x for x in allnetCom[curMetric][b]]
                                error_comp = [-x for x in allnetCom[curMetric][curN]]

                            elif curMetric in smallBest:
                                # kleiner ist besser -> Fehler = Wert
                                error_best = allnetCom[curMetric][b]
                                error_comp = allnetCom[curMetric][curN]

                            elif curMetric in nearZeroBest:
                                # Nähe zu 0 ist besser -> Fehler = |Wert|
                                error_best = [abs(x) for x in allnetCom[curMetric][b]]
                                error_comp = [abs(x) for x in allnetCom[curMetric][curN]]

                            else:
                                raise Exception("Unbekannte Metrik.")


                            # Wilcoxon-Test gegen dieses beste Netz
                            result = wilcoxon(error_comp, error_best, alternative="greater") # testet comp > best
                            pvalues_against_best.append(result.pvalue)

                            # Wenn EIN Test nicht signifikant ist -> curN ist NICHT schlechter
                            if result.pvalue > confidenceLevel:
                                is_significantly_worse_against_all = False

                        # Ergebnis speichern
                        wilcoxonScore[curMetric][curNet][curTargetTrainingSize][curN] = pvalues_against_best
                        if not is_significantly_worse_against_all:
                            notSigWorse[curMetric][curNet][curTargetTrainingSize].append(curN)


    return bestNet, wilcoxonScore, notSigWorse


def load_all_results(selectedData):
    """
    Lädt alle finalen Ergebnisdateien (mit Wilcoxon-Test-Ergebnissen, gemittelt über alle Domänen sowie separat pro
    Domäne) sowie die Epochenzahlen, Hyperparameter-Iterationszahlen und den enforcementPowerLaw_a-Parameter aus
    dem resultsFolderName.

    Parameter:
    - selectedData (str): Name des Datensatzes ("Filter" oder "Bearing").

    Rückgabe:
    - tuple: (finalResults, finalResultsPerDomain, finalEpochsAllNets,
      finalEpochsRetrainAllNets, finalEpochsFinetuningAllNets, hypOptCountsAllNets,
      enforcementPowerLawAAllNets) – Dictionaries mit allen geladenen Ergebnissen; nicht
      vorhandene Dateien werden als None zurückgegeben.
    """

    global resultsFolderName

    if selectedData == "Bearing":
        taskType = "Classification"
    elif selectedData == "Filter":
        taskType = "Regression"
    else:
        raise Exception("Unbekannter Datensatz")

    # Hauptevaluation gemittelt über alle Domänen: Alle existierenden Daten bestimmen
    finalResults = {}
    existingFiles = glob.glob("./" + resultsFolderName + "/FINAL_metricWithWilcoxon_allNets_allDomains_"+ selectedData + "*") # Speicherdateien
    for i in existingFiles:
        file = open(i,'rb') # Lade Speicherdatei
        if taskType == "Classification":
            allnetComDict, allnetMeanDict, allnetMedianDict, allnetStdDict, \
            bestNetMean, wilcoxonScoreMean, notSigWorseMean, \
            bestNetMedian, wilcoxonScoreMedian, notSigWorseMedian = pickle.load(file)
        elif taskType == "Regression":
            allnetComDictMean, allnetMeanDictMean, allnetStdDictMean, \
            allnetComDictMedian, allnetMedianDictMedian, allnetStdDictMedian, \
            bestNetMean, wilcoxonScoreMean, notSigWorseMean, \
            bestNetMedian, wilcoxonScoreMedian, notSigWorseMedian = pickle.load(file)
        file.close()

        _, second = split_by_i_char(cutString=os.path.basename(i), cutI=3, cutChar='_')  # Schlüssel aus dem Dateinamen
        first, _ = split_by_i_char(cutString=second, cutI=1, cutChar='.')
        varName = first

        if taskType == "Classification":
            finalResults[varName] = generate_dictionary_with_auto_keys(allnetComDict=allnetComDict, allnetMeanDict=allnetMeanDict,
                                        allnetMedianDict=allnetMedianDict, allnetStdDict=allnetStdDict,
                                        bestNetMean=bestNetMean, wilcoxonScoreMean=wilcoxonScoreMean, notSigWorseMean=notSigWorseMean,
                                        bestNetMedian=bestNetMedian, wilcoxonScoreMedian=wilcoxonScoreMedian, notSigWorseMedian=notSigWorseMedian)
        elif taskType == "Regression":
            finalResults[varName] = generate_dictionary_with_auto_keys(allnetComDictMean=allnetComDictMean,
                                        allnetMeanDictMean=allnetMeanDictMean, allnetStdDictMean=allnetStdDictMean,
                                        allnetComDictMedian=allnetComDictMedian, allnetMedianDictMedian=allnetMedianDictMedian,
                                        allnetStdDictMedian=allnetStdDictMedian,
                                        bestNetMean=bestNetMean, wilcoxonScoreMean=wilcoxonScoreMean, notSigWorseMean=notSigWorseMean,
                                        bestNetMedian=bestNetMedian, wilcoxonScoreMedian=wilcoxonScoreMedian, notSigWorseMedian=notSigWorseMedian)

    # Nebenevaluation separat für alle Domänen: Alle existierenden Daten bestimmen
    finalResultsPerDomain = {}
    existingFiles = glob.glob("./" + resultsFolderName + "/FINAL_metricWithWilcoxon_allNets_sepDomains_" + selectedData + "*")  # Speicherdateien
    for i in existingFiles:
        file = open(i, 'rb')  # Lade Speicherdatei
        if taskType == "Classification":
            allnetComDictSepDomains, allnetMeanDictSepDomains, allnetMedianDictSepDomains, allnetStdDictSepDomains, \
            bestNetMeanSepDomains, wilcoxonScoreMeanSepDomains, notSigWorseMeanSepDomains, \
            bestNetMedianSepDomains, wilcoxonScoreMedianSepDomains, notSigWorseMedianSepDomains = pickle.load(file)
        elif taskType == "Regression":
            allnetComDictMeanSepDomains, allnetMeanDictMeanSepDomains, allnetStdDictMeanSepDomains, \
            allnetComDictMedianSepDomains, allnetMedianDictMedianSepDomains, allnetStdDictMedianSepDomains, \
            bestNetMeanSepDomains, wilcoxonScoreMeanSepDomains, notSigWorseMeanSepDomains, \
            bestNetMedianSepDomains, wilcoxonScoreMedianSepDomains, notSigWorseMedianSepDomains = pickle.load(file)
        file.close()

        _, second = split_by_i_char(cutString=os.path.basename(i), cutI=3, cutChar='_')  # Schlüssel aus dem Dateinamen
        first, _ = split_by_i_char(cutString=second, cutI=1, cutChar='.')
        varName = first

        if taskType == "Classification":
            finalResultsPerDomain[varName] = generate_dictionary_with_auto_keys(allnetComDictSepDomains=allnetComDictSepDomains,
                                        allnetMeanDictSepDomains=allnetMeanDictSepDomains, allnetMedianDictSepDomains=allnetMedianDictSepDomains,
                                        allnetStdDictSepDomains=allnetStdDictSepDomains,
                                        bestNetMeanSepDomains=bestNetMeanSepDomains, wilcoxonScoreMeanSepDomains=wilcoxonScoreMeanSepDomains,
                                        notSigWorseMeanSepDomains=notSigWorseMeanSepDomains, bestNetMedianSepDomains=bestNetMedianSepDomains,
                                        wilcoxonScoreMedianSepDomains=wilcoxonScoreMedianSepDomains, notSigWorseMedianSepDomains=notSigWorseMedianSepDomains)
        elif taskType == "Regression":
            finalResultsPerDomain[varName] = generate_dictionary_with_auto_keys(allnetComDictMeanSepDomains=allnetComDictMeanSepDomains,
                                            allnetMeanDictMeanSepDomains=allnetMeanDictMeanSepDomains, allnetStdDictMeanSepDomains=allnetStdDictMeanSepDomains,
                                            allnetComDictMedianSepDomains=allnetComDictMedianSepDomains, allnetMedianDictMedianSepDomains=allnetMedianDictMedianSepDomains,
                                            allnetStdDictMedianSepDomains=allnetStdDictMedianSepDomains,
                                            bestNetMeanSepDomains=bestNetMeanSepDomains, wilcoxonScoreMeanSepDomains=wilcoxonScoreMeanSepDomains,
                                            notSigWorseMeanSepDomains=notSigWorseMeanSepDomains, bestNetMedianSepDomains=bestNetMedianSepDomains,
                                            wilcoxonScoreMedianSepDomains=wilcoxonScoreMedianSepDomains, notSigWorseMedianSepDomains=notSigWorseMedianSepDomains)

    # Epochenzahlen, HypOpt-Iterationszahlen und enforcementPowerLaw_a (über alle Netze)
    finalEpochsAllNets = None
    finalEpochsPath = os.path.join(resultsFolderName, "FINAL_finalEpochs_allNets.pkl")
    if os.path.exists(finalEpochsPath):
        with open(finalEpochsPath, "rb") as f:
            finalEpochsAllNets = pickle.load(f)

    finalEpochsRetrainAllNets = None
    finalEpochsRetrainPath = os.path.join(resultsFolderName, "FINAL_finalEpochsRetrain_allNets.pkl")
    if os.path.exists(finalEpochsRetrainPath):
        with open(finalEpochsRetrainPath, "rb") as f:
            finalEpochsRetrainAllNets = pickle.load(f)

    finalEpochsFinetuningAllNets = None
    finalEpochsFinetuningPath = os.path.join(resultsFolderName, "FINAL_finalEpochsFinetuning_allNets.pkl")
    if os.path.exists(finalEpochsFinetuningPath):
        with open(finalEpochsFinetuningPath, "rb") as f:
            finalEpochsFinetuningAllNets = pickle.load(f)

    hypOptCountsAllNets = None
    hypOptCountsPath = os.path.join(resultsFolderName, "FINAL_hypOptIterationsCounts_allNets.pkl")
    if os.path.exists(hypOptCountsPath):
        with open(hypOptCountsPath, "rb") as f:
            hypOptCountsAllNets = pickle.load(f)

    enforcementPowerLawAAllNets = None
    enforcementPowerLawAPath = os.path.join(resultsFolderName, "FINAL_enforcementPowerLaw_a_allNets.pkl")
    if os.path.exists(enforcementPowerLawAPath):
        with open(enforcementPowerLawAPath, "rb") as f:
            enforcementPowerLawAAllNets = pickle.load(f)

    return finalResults, finalResultsPerDomain, finalEpochsAllNets, finalEpochsRetrainAllNets, finalEpochsFinetuningAllNets, hypOptCountsAllNets, enforcementPowerLawAAllNets


def _parseSections(content: str) -> dict[str, set[str]]:
    """
    Parst eine dataSplit-Textdatei in Abschnitte.

    Parameter:
    - content (str): Gesamter Textinhalt einer dataSplit-Datei.

    Rückgabe:
    - sections (dict[str, set[str]]): Dictionary der Abschnittsnamen auf die zugehörigen
      Mengen von Zeileneinträgen.
    """

    sections = {}
    currentSection = None
    for line in content.splitlines():
        line = line.strip()
        if line.endswith(":"):
            currentSection = line[:-1]
            sections[currentSection] = set()
        elif line and currentSection is not None:
            sections[currentSection].add(line)
    return sections


def _extractTTrP(folderName: str) -> float:
    """
    Extrahiert den numerischen TTrP-Wert (Target-Trainingsdaten-Anteil) aus dem Ordnernamen.

    Parameter:
    - folderName (str): Ordnername, der den Teilstring "TTrP<Zahl>" enthält.

    Rückgabe:
    - (float): Extrahierter TTrP-Wert.

    Raises:
    - RuntimeError: Wenn kein TTrP-Wert im Ordnernamen gefunden wird.
    """

    match = re.search(r"TTrP([\d.]+)", folderName)
    if not match:
        raise RuntimeError(f"Kein TTrP-Wert gefunden im Ordnernamen '{folderName}'")
    return float(match.group(1))


def verifyDataSplits(existingFolders: list[str], basePath: str) -> None:
    """
    Prüft, ob die Datenaufteilungen (Train/Val/Test-Zuordnungen der Messreihen) für alle Netztyp-Ordner konsistent
    sind.

    Parameter:
    - existingFolders (list[str]): Liste der zu prüfenden Ordnernamen.
    - basePath (str): Basisverzeichnis, das die Unterordner enthält.

    Rückgabe:
    - None.

    Raises:
    - RuntimeError: Bei inkonsistenten Datenaufteilungen.
    """

    # Key: (subSub, iteration) -> list of (folder, ttrp, sections)
    fileData = defaultdict(list)

    # Für jeden Ordner d. h. Auswertungsordner
    for folder in existingFolders:
        folderPath = os.path.join(basePath, folder)
        if not os.path.isdir(folderPath):
            raise RuntimeError(f"Ordner existiert nicht: {folderPath}")

        ttrp = _extractTTrP(folder)

        # Für jede Target Domäne
        for subSub in os.listdir(folderPath):
            subSubPath = os.path.join(folderPath, subSub)
            if not os.path.isdir(subSubPath):
                continue

            # Für jede Iteration suche Split-Datei heraus
            for filename in os.listdir(subSubPath): # Jede Datei
                if filename.startswith("dataSplit_it") and filename.endswith("_SplitNames.txt"): # Wenn Split-Datei
                    iterStr = filename.replace("dataSplit_it", "").replace("_SplitNames.txt", "")
                    try:
                        iteration = int(iterStr)
                    except ValueError:
                        raise RuntimeError(f"Unzulässige Iterationszahl: {iterStr}")

                    filepath = os.path.join(subSubPath, filename)
                    with open(filepath, "r") as f:
                        content = f.read()

                    sections = _parseSections(content)
                    fileData[(subSub, iteration)].append((folder, ttrp, sections))

    identicalSections = ["SourceTrain", "SourceTest", "SourceVal", "TargetTest"]
    ttrpSections = ["TargetTrain", "TargetVal"]

    # Für jede Target-Domäne und Iterationszahl
    for (subSub, iteration), entries in sorted(fileData.items()):
        if len(entries) < 2:
            print(f"Warnung: Nur ein File für Unter-Unterordner d.h. Target-Domäne '{subSub}', Iteration {iteration} – Vergleich wird übersprungen.")
            continue

        # 1) Abschnitte, die in allen Unterordnern identisch sein müssen
        refFolder, _, refSections = entries[0]
        for folder, _, sections in entries[1:]: # Vergleich erster Eintrag mit allen anderen
            for section in identicalSections:
                if refSections.get(section, set()) != sections.get(section, set()):
                    raise RuntimeError(
                        f"'{section}' stimmt nicht überein für Iteration {iteration}, "
                        f"Unter-Unterordner '{subSub}':\n"
                        f"  '{refFolder}' und '{folder}' sind unterschiedlich."
                    )

        # 2.1) Abschnitte, die nur bei gleichem TTrP identisch sein müssen
        ttrpGroups = defaultdict(list)
        for folder, ttrp, sections in entries:
            ttrpGroups[ttrp].append((folder, sections))

        for ttrp, groupEntries in ttrpGroups.items():
            if len(groupEntries) < 2:
                print(f"Warnung: Nur ein File für TTrP '{ttrp}', Vergleich wird übersprungen.")
                continue
            refFolder, refSections = groupEntries[0]
            for folder, sections in groupEntries[1:]:
                for section in ttrpSections:
                    if refSections.get(section, set()) != sections.get(section, set()):
                        raise RuntimeError(
                            f"'{section}' stimmt nicht überein für TTrP={ttrp}, "
                            f"Iteration {iteration}, Unter-Unterordner '{subSub}':\n"
                            f"  '{refFolder}' und '{folder}' sind unterschiedlich."
                        )


    print("Alle Datenaufteilungen sind in allen Unterordnern einheitlich.")


# Main

selectedData = "Filter"
# Optional per Kommandozeile überschreiben, z. B.
#   python Final_Evaluation.py --data Bearing --results-dir <Ordner> --recompute
_parser = argparse.ArgumentParser(description="Finale Auswertung der Ergebnisordner")
_parser.add_argument("--data", choices=["Filter", "Bearing"], default=None)
_parser.add_argument("--results-dir", dest="resultsDir", default=None, help="Ordner mit den Konfigurationsordnern")
_parser.add_argument("--recompute", action="store_true", help="Kombination und Wilcoxon-Test neu berechnen (ONLY_PLOT = False)")
_cliArgs, _ = _parser.parse_known_args()
if _cliArgs.data is not None:
    selectedData = _cliArgs.data
if _cliArgs.resultsDir is not None:
    resultsFolderName = _cliArgs.resultsDir

# Metrik-Richtungen (eine einzige Definition für alle Funktionen)
# Metriken, bei denen ein größerer Wert besser ist
largeBest    = ["accuracy", "f1-score_weighted avg", "precision_weighted avg", "recall_weighted avg",
                "CRA", "PHrate", "relPH"]
# Metriken, bei denen ein kleinerer Wert besser ist
smallBest    = ["MAARE", "MAE", "relMAE", "wMAE", "MSE", "relMSE", "RMSE", "relRMSE", "wRMSE", "STDer"]
# Metriken, bei denen Nähe zu 0 am besten ist
nearZeroBest = ["ME", "relME"]

# True: nur Ergebnisse laden und Tabellen/Plots erzeugen (ohne Final_Evaluation_Combination und wilcoxon_test)
ONLY_PLOT = True
if _cliArgs.recompute:
    ONLY_PLOT = False

if not ONLY_PLOT:
    # Alte Auswertungsdateien löschen (nur Dateien)
    for _fname in os.listdir(resultsFolderName):
        _fpath = os.path.join(resultsFolderName, _fname)
        if os.path.isfile(_fpath) and selectedData in _fname:
            os.remove(_fpath)
            print(f"Gelöscht: {_fpath}")

    # Resultate zusammenfassen
    Final_Evaluation_Combination(selectedData)

    # Statistischen Test berechnen
    wilcoxon_test(selectedData, confidenceLevel=0.05,
                  largeBest=largeBest, smallBest=smallBest, nearZeroBest=nearZeroBest)

if ONLY_PLOT:
    print("=" * 70)
    print("WARNUNG: ONLY_PLOT ist aktiv – Final_Evaluation_Combination und")
    print("wilcoxon_test wurden NICHT ausgeführt. Es werden möglicherweise")
    print("veraltete Ergebnisdateien geladen!")
    print("=" * 70)

# Alle Ergebnisse laden
(finalResults, finalResultsPerDomain, finalEpochsAllNets, finalEpochsRetrainAllNets,
 finalEpochsFinetuningAllNets, hypOptCountsAllNets, enforcementPowerLawAAllNets) = load_all_results(selectedData)


# Anzeigenamen der Ähnlichkeitsmaße in Tabellen und Plots
simMeasDisplay = {
    "dtw":      "DTW",
    "dft":      "Fourier",
    "nearNeig": "NND",
    "spade":    "SpADe",
    "amss":     "AMSS",
    "mjc":      "MJC",
    "mahalanobis":  "Mahalanobis",
    "hausdorff":    "Hausdorff"
}

# LaTeX-Tabellen erzeugen

# Anzeigenamen der Domänen wie im Paper
bearingDomainDisplay = {
    "NU204_E_plastic_a": "NU (a, pl)",
    "NU204_E_plastic_b": "NU (b, pl)",
    "NU204_E_metal_b":   "NU (b, me)",
    "STO20_b":           "STO (b, me)",
}
filterDomainDisplay = {
    "37.5": "37.5",
    "62.5": "62.5",
    "87.5": "87.5",
    "100": "100",
}
if selectedData == "Bearing":
    dmap = bearingDomainDisplay if bearingDomainDisplay else None
elif selectedData == "Filter":
    dmap = filterDomainDisplay if filterDomainDisplay else None
else:
    dmap = None

# configFilter: nur Configs, deren Name alle Teilstrings enthält (None = alle)
configFilter = None  # z. B. ["amss", "TTrP1"]

aggregation = "mean"

if selectedData == "Bearing":
    metricKeys = ["accuracy", "f1-score_weighted avg", "precision_weighted avg"]
    metricDisplay = ["Accuracy", "F1-score", "Precision"]  # Schreibweise wie im Paper
elif selectedData == "Filter":
    metricKeys = ["MAE", "RMSE", "relPH", "PHrate"]
    metricDisplay = [r"MAE in s", r"RMSE in s", r"relPH", r"PHrate"]
else:
    raise ValueError("Unbekannter Datenname.")

# Vergleichsrichtung je Metrik – abgeleitet aus largeBest / smallBest / nearZeroBest
metricDirections = {m: "large"   for m in largeBest}
metricDirections.update({m: "small"   for m in smallBest})
metricDirections.update({m: "nearZero" for m in nearZeroBest})

generate_latex_tables(finalResults, finalResultsPerDomain, selectedData, resultsFolderName,
                      domainDisplayMap=dmap, configFilter=configFilter, aggregation=aggregation,
                      metricKeys=metricKeys, metricDisplay=metricDisplay, decimals=2,
                      metricDirections=metricDirections, simMeasDisplay=simMeasDisplay)

pc.apply()

# Balkendiagramme der Ansätze je Netztyp und Metrik

# Reihenfolge der Approach-Balken und zugehörige Farben
barApproaches = ["S", "T", "ST", "mean-wS", "mean-wST"]
barPlotColors = {
    "S":        "#0072BD",  # IEEE blue
    "T":        "#AAAAAA",  # light grey
    "ST":       "#4DBEEE",  # IEEE cyan
    "best-wS":  "#D95319",  # IEEE orange-red
    "best-wST": "#707070",  # medium grey
    "mean-wS":  "#D95319",  # gleiche Farbe wie best-wS
    "mean-wST": "#707070",  # gleiche Farbe wie best-wST
}
# Stufen der w-Ansätze über alle Maße (oracle/mean/worst, val-w für wST)
wStages = compute_w_stages(resultsFolderName, selectedData, metricKeys, metricDirections)
# Bevorzugte Reihenfolge der Netztypen auf der X-Achse
barNetTypeOrder = ["MLP", "CNN", "TCN", "LSTM", "GRU"]
# Einheitliche Schriftgröße in allen Plots
barFontSize = pc.AXES_LABEL_SIZE
# Soll der Name des besten Ähnlichkeitsmaßes in den Balken der w-Ansätze angezeigt werden?
showSimName = True

# Einheitliche Figurgrößen für LaTeX (Maximalwerte über alle Datensätze)
maxMetrics_allDatasets     = 4  # Filter: 4 Metriken, Bearing: 3 -> max = 4
maxProportions_allDatasets = 3  # Bearing: 3 TTrP-Stufen, Filter: 2 -> max = 3
colWidthInch     = pc.COLUMN_WIDTH_IN  # aus \the\columnwidth (252 pt -> 3.49 Zoll)
barFigHeightInch = 3.0                 # Höhe der generate_bar_plots-Figuren in Zoll
figHeightInch    = 3.0  # Höhe in Zoll
barFontSizeDomains = pc.AXES_LABEL_SIZE

generate_bar_plots(finalResults, selectedData, resultsFolderName,
                   configFilter=configFilter, aggregation=aggregation,
                   metricKeys=metricKeys, metricDisplay=metricDisplay,
                   colors=barPlotColors, approaches=barApproaches,
                   netTypeOrder=barNetTypeOrder, metricDirections=metricDirections,
                   fontSize=barFontSize, showSimName=showSimName,
                   simMeasDisplay=simMeasDisplay,
                   maxMetrics=maxMetrics_allDatasets,
                   figHeight=barFigHeightInch,
                   wStages=wStages)

# Balkendiagramme je Target-Domäne für einen Ansatz und eine Metrik


if selectedData == "Bearing":
    proportionsPlot = [0.2, 0.5, 1.0]  # TTrP-Werte auf der x-Achse
    proportionLabelsPlot = ["0.2", "0.5", "1.0"]
    domainOrderPlot  = list(bearingDomainDisplay.keys())
    domainLabelsPlot = bearingDomainDisplay
    domainColorsPlot = ["#0072BD", "#AAAAAA", "#4DBEEE", "#D95319"]
    yLimPlot         = None        # automatisch wie bei den Balkenplots

elif selectedData == "Filter":
    proportionsPlot = [0.5, 1.0]  # TTrP-Werte auf der x-Achse
    proportionLabelsPlot = ["0.5", "1.0"]  # TTrP-Werte wie im Paper
    domainOrderPlot  = list(filterDomainDisplay.keys())
    domainLabelsPlot = filterDomainDisplay
    domainColorsPlot = ["#0072BD", "#AAAAAA", "#4DBEEE", "#D95319"]
    yLimPlot         = None        # Regressionsmetriken: automatische Skalierung

else:
    domainOrderPlot  = []
    domainLabelsPlot = {}
    domainColorsPlot = []
    yLimPlot         = None

# Netztyp, der betrachtet werden soll: "all" (Mittelung über alle Netze) | "MLP" | "CNN" | "LSTM"
netPlot = "all"
# Ansatz: "all" | "S" | "T" | "ST" | "best-wS" | "best-wST" | "mean-wST"
approachPlot = "mean-wST"
wStagesDomains = compute_w_stages_domains(resultsFolderName, selectedData, metricKeys, metricDirections, net=netPlot) \
    if approachPlot.startswith("mean-w") else None

generate_bar_plots_domains(finalResultsPerDomain, selectedData, resultsFolderName,
                            domainOrder=domainOrderPlot, domainLabels=domainLabelsPlot,
                            domainColors=domainColorsPlot, proportions=proportionsPlot,
                            proportionLabels=proportionLabelsPlot,
                            configFilter=configFilter, aggregation=aggregation,
                            metricKeys=metricKeys, metricDisplay=metricDisplay,
                            net=netPlot, approach=approachPlot,
                            metricDirections=metricDirections,
                            yLim=yLimPlot, fontSize=barFontSizeDomains,
                            showSimName=showSimName,
                            simMeasDisplay=simMeasDisplay,
                            figsize=(colWidthInch, figHeightInch),
                            maxProportions=maxProportions_allDatasets,
                            wStagesDomains=wStagesDomains)