"""
Autor: Marcel Braig
Version: 5.0
Datum: 14.12.2026
Koordinationsmodul für den Transfer-Learning-Trainings- und Evaluationsprozess.
Steuert Datenvorbereitung, Hyperparameter-Optimierung, Netztraining, Evaluation
und Ergebnisspeicherung für eine einzelne Source-Target-Aufteilung; kann sequenziell
oder parallel (über multiprocessing) aufgerufen werden.
"""

# Bibliotheken einladen

# Standard Bibliotheken
import pickle
import warnings
import numpy as np
from hyperopt import fmin, tpe, Trials
from hyperopt.early_stop import no_progress_loss
import psutil # RAM Auslastung überwachen
import tensorflow as tf
import sys
import copy
import gc # Ungenutzter Speicher manuell freigeben
import multiprocessing
import sys, os
import math
import queue as queue_mod


# Eigene Bibliotheken
from Hyp_Opt import Hyp_Opt_Parameter_Space
from Nets_Collect import Get_Net
from Evaluate_Nets import Evaluate_Nets
from Data_Handling import devide_data_and_substitute_labels, normalize_data, get_weighting, get_density_ratio_weighting, create_sliding_windows_with_padding, add_length_weighting
from Helper_Functions import retry_file_op, pickle_load_with_retry, pickle_dump_with_retry


# Startmethode spawn für die parallele Ausführung
multiprocessing.set_start_method("spawn", force=True)

# Iterationsfunktion (für parallele Ausführung)

def Train_With_One_Source_Target_Split(targetDomain, uniqueDomains, numberIterationsTrainValTestSplit, directory, numRep,
                                       randomSeed, database, parameters, task, netType, selectedData, specialTrainOps, hypOptYesNo,
                                       activateParallel, runInSeparateProcess, logInFile, testData, plotLock=None,
                                       distanceSimMat=None):
    """
    Führt für eine Target-Domäne und eine Iterationsnummer den vollständigen Transfer-Learning-Ablauf durch.

    Parameter:
    - targetDomain (str): Name der aktuellen Target-Domäne.
    - uniqueDomains (numpy.ndarray): Alle Domänen-Namen im Datensatz.
    - numberIterationsTrainValTestSplit (int): Anzahl der Wiederholungen (Iterationen)
      mit unterschiedlichen Datensplits.
    - directory (str): Verzeichnis zum Speichern von Ergebnissen und Logs.
    - numRep (int): Aktueller Iterationsindex.
    - randomSeed (int): Zufallsseed für Reproduzierbarkeit.
    - database (dict): Geladene Datenbankstruktur mit Features, Labels, Domänennamen etc.
    - parameters (dict): Vollständiger Parametersatz (Netz-, Training-, Evaluationsparameter).
    - task (str): "Regression" oder "Classification".
    - netType (str): Netzwerktyp ("MLP", "CNN" oder "LSTM").
    - selectedData (str): Datensatzname ("Filter", "Bearing" oder "Battery").
    - specialTrainOps (str): Kennung der Trainingsvariante im Ordnernamen (z. B. "_onlyInitTrain_trainOnA_wTrain…").
    - hypOptYesNo (bool): Hyperparameter-Optimierung durchführen oder gespeicherte
      Parameter laden.
    - activateParallel (bool): Parallele Ausführung aktiviert.
    - runInSeparateProcess (bool): Jede Training_And_Evaluation-Iteration in separatem
      Prozess starten (RAM-Freigabe nach Abschluss).
    - logInFile (bool): Konsolenausgaben in Logdateien umleiten.
    - testData (bool): Testmodus mit reduziertem Datensatz.
    - plotLock (multiprocessing.Lock | None): Mutex für thread-sicheres Plotten
      (bei paralleler Ausführung).
    - distanceSimMat (dict | None): Distanzmatrix für Ähnlichkeitsgewichtung oder None.

    Rückgabe:
    - None: Alle Ergebnisse werden als .pkl-Dateien im directory gespeichert.
    """


    # Ausgaben in Dateien umleiten (UTF-8)

    if logInFile == True:
        originalStdout = sys.stdout
        originalStderr = sys.stderr
        logPathOut = directory + '/OutLogFile_' + targetDomain + '_it' + str(numRep)
        logPathErr = directory + '/ErrorLogFile_' + targetDomain + '_it' + str(numRep)
        outFile = retry_file_op(open, logPathOut + '.txt', 'w', encoding="utf-8")
        errFile = retry_file_op(open, logPathErr + '.txt', 'w', encoding="utf-8")
        sys.stdout = outFile
        sys.stderr = errFile
    else:
        logPathOut=None
        logPathErr=None
        originalStdout=None
        originalStderr=None


    print(f"Starte Train_With_One_Source_Target_Split {targetDomain}, it={numRep}", flush=True)


    print("\n------- Aktuelle (Target)domäne: " + targetDomain + ", d.h. " + str(uniqueDomains.index(targetDomain)+1) +
          " von " + str(len(uniqueDomains)) + " -------", flush=True)

    print("\n----- Aktuelle Train/Val/Test Aufteilung: " + str(numRep+1) + " von " + str(numberIterationsTrainValTestSplit)
          + " -----", flush=True)

    ramUsage = psutil.virtual_memory().used # Get the current RAM usage
    print(f"Genutzter RAM am Anfang der Iteration: {ramUsage / (1024 ** 3):.2f} GB\n", flush=True)

    # Reproduzierbare Seeds für die Datenaufteilung je Iteration
    # 1. RandomState-Objekt aus dem Haupt-Seed dieser Iteration
    masterRng = np.random.RandomState(randomSeed)
    # 2. Zwei reproduzierbare Seeds im gültigen NumPy-Bereich ziehen
    derivedSeeds = masterRng.randint(0, 2 ** 31, size=2)
    # 3. Zuweisung der abgeleiteten Seeds
    sourceTargetSeeds = {"sourceSeed": int(derivedSeeds[0]), "targetSeed": int(derivedSeeds[1])}

    tf.keras.utils.set_random_seed( int( randomSeed ))


    # Pfade erstellen
    pathWithTarget = directory + "/" + targetDomain
    pathes = {}

    pathes["start"] = {  # Speicher-Pfade
        "dataSplit": pathWithTarget + "/dataSplit" + "_it" + str(numRep) + "_",  # Plot Datenaufteilung
        "bestHyperparameters": pathWithTarget + "/bestHyperparameters" + "_it" + str(numRep) + ".pkl",  # Gefundene beste Hyperparameter
        "finalEpochs": pathWithTarget + "/finalEpochs" + "_it" + str(numRep) + ".pkl", # Finale genutzte Anzahl an Trainingsepochen
        "tempCheckpointModelEarlyStop": pathWithTarget + "/checkpointModel" + "_it" + str(numRep),  # Modellstand für Early Stopping
        "model": pathWithTarget + "/",  # Final trainiertes Modell
        "hyperparaSpace": pathWithTarget + "/hyperparameterSpace" + "_it" + str(numRep) + ".pkl",  # Untersuchter Hyperparameterraum
        "plotNet": pathWithTarget + "/",  # Abbildung genutzte Netzstruktur
        "plotResults": pathWithTarget + "/",  # Plot Evaluationsergebnis
        "plotTraining": pathWithTarget + "/",  # Plot Loss
        "faultMetrics": pathWithTarget + "/",  # Gespeicherte Fehlermetriken
    }

    pathes["end"] = {  # Speicher-Pfade
        "model": "_model" + "_it" + str(numRep) + ".keras", # Finales trainiertes Modell
        "plotNet": "_plotNet" + "_it" + str(numRep) + ".pdf", # Abbildung genutzte Netzstruktur
        "plotResults": "_plotRes" + "_it" + str(numRep), # Plot Evaluationsergebnis
        "plotTraining": "_plotLoss" + "_it" + str(numRep),  # Plot Loss
        "faultMetrics": "_metric" + "_it" + str(numRep), # Gespeicherte Fehlermetriken
    }


    # Aufteilung der Daten in Source- und Target-Daten
    print("Teile database auf in Source und Target (Train, Test, Val)", flush=True)
    # Aufteilung in Source und Target anhand der Domänen
    domains=database["domainPy"]
    nameOfTargetDataset=targetDomain

    # Betriebsbedingungen
    if task == "Classification": # Bei Lager Betriebsbedingungen
        optCond = database["operationSettingsPy"]
    else:  # Filter: keine Betriebsbedingungen
        optCond = None

    # Daten aufteilen
    (sourceTrainFeatures, sourceTestFeatures, sourceValFeatures,
    sourceTrainClasslabels, sourceTestClasslabels, sourceValClasslabels,
    sourceTrainDomainlabels, sourceTestDomainlabels, sourceValDomainlabels,
    targetTrainFeatures, targetTestFeatures, targetValFeatures,
    targetTrainClasslabels, targetTestClasslabels, targetValClasslabels,
    targetTrainDomainlabels, targetTestDomainlabels, targetValDomainlabels,
    sourceTrainIdx, targetTrainIdx, sourceTestIdx, targetTestIdx, sourceValIdx, targetValIdx,
    le) = devide_data_and_substitute_labels(features=database["signalPy"], labels=database["labelPy"], domains=domains, optCond=optCond,
                                             nameOfTargetDataset=nameOfTargetDataset, sourceTestSize=parameters["sourceTestSize"],
                                             targetTestSize=parameters["targetTestSize"], sourceValSize=parameters["sourceValSize"],
                                             targetValSize=parameters["targetValSize"], task=database["dataTask"],
                                             featureType=parameters["featureType"], path=pathes["start"]["dataSplit"],
                                             fairSplitFaults=parameters["fairSplitFaults"],
                                             fairSplitOperationCond=parameters["fairSplitOperationCond"],
                                             howManyExcludedOperCondTargetTrainVal=parameters["howManyExcludedOperCondTargetTrainVal"],
                                             usedTargetTrainingDataPart=parameters["usedTargetTrainingDataPart"],
                                             sourceTargetSeeds=sourceTargetSeeds,
                                             names=database["namePy"]) # Für Doku der Aufteilung

    # Bereite Ähnlichkeitsmatrix auf, sodass sie für Gewichtung genutzt werden kann
    if parameters["weightedTraining"]["activate"] == True:
        print("Lade Gewichte für gewichtetes Training", flush=True)
        if parameters["weightedTraining"]["method"] == "densityRatio": # Baseline Domänenklassifikator
            (sourceTrainWeighting, targetTrainWeighting, sourceTestWeighting,
            targetTestWeighting, sourceValWeighting, targetValWeighting) \
                = get_density_ratio_weighting(features=database["signalPy"], sourceTrainIdx=sourceTrainIdx, targetTrainIdx=targetTrainIdx,
                                              sourceTestIdx=sourceTestIdx, targetTestIdx=targetTestIdx, sourceValIdx=sourceValIdx,
                                              targetValIdx=targetValIdx, randomSeed=int(randomSeed))
        else: # Ähnlichkeitsgewichtung (wie im Paper)
            (sourceTrainWeighting, targetTrainWeighting, sourceTestWeighting,
            targetTestWeighting, sourceValWeighting, targetValWeighting) \
                = get_weighting(distanceSimMat=distanceSimMat, namePyDaten=database["namePy"], sourceTrainIdx=sourceTrainIdx, targetTrainIdx=targetTrainIdx,
                                sourceTestIdx=sourceTestIdx, targetTestIdx=targetTestIdx, sourceValIdx=sourceValIdx, targetValIdx=targetValIdx,
                                parameter=parameters["weightedTraining"], targetDomain=targetDomain, testData=testData)
        # densityRatio: Target-Reihen erhalten das Gewicht 1
        if parameters["weightedTraining"].get("targetWeightsOne", False):
            targetTrainWeighting = np.ones_like(targetTrainWeighting, dtype=float)
            targetValWeighting = np.ones_like(targetValWeighting, dtype=float)


    # Daten sammeln
    databaseDevided = {
        "sourceTrainFeatures": copy.deepcopy(sourceTrainFeatures),
        "sourceTestFeatures": copy.deepcopy(sourceTestFeatures),
        "sourceValFeatures": copy.deepcopy(sourceValFeatures),
        "sourceTrainClasslabels": copy.deepcopy(sourceTrainClasslabels),
        "sourceTestClasslabels": copy.deepcopy(sourceTestClasslabels),
        "sourceValClasslabels": copy.deepcopy(sourceValClasslabels),
        "targetTrainFeatures": copy.deepcopy(targetTrainFeatures),
        "targetTestFeatures": copy.deepcopy(targetTestFeatures),
        "targetValFeatures": copy.deepcopy(targetValFeatures),
        "targetTrainClasslabels": copy.deepcopy(targetTrainClasslabels),
        "targetTestClasslabels": copy.deepcopy(targetTestClasslabels),
        "targetValClasslabels": copy.deepcopy(targetValClasslabels),
        "sourceTrainIdx": copy.deepcopy(sourceTrainIdx), "targetTrainIdx": copy.deepcopy(targetTrainIdx),
        "sourceTestIdx": copy.deepcopy(sourceTestIdx), "targetTestIdx": copy.deepcopy(targetTestIdx),
        "sourceValIdx": copy.deepcopy(sourceValIdx), "targetValIdx": copy.deepcopy(targetValIdx),
        "namePy": copy.deepcopy(database["namePy"]),  # Namen der Messreihen
        "le": le,
        "signalNamesPy": database["signalNamesPy"], # Namen der Features
        "data": database["data"], # Name genutzte Daten (Filter, Bearing, ...)
        "dataTask" : database["dataTask"],  # Classification oder Regression
        "target": targetDomain # Target Domäne
      }

    # Hinzufügen der Gewichte, wenn gewichtetes Training aktiviert ist
    if parameters["weightedTraining"]["activate"] == True:
        databaseDevided["sourceTrainWeighting"] = copy.deepcopy(sourceTrainWeighting)
        databaseDevided["targetTrainWeighting"] = copy.deepcopy(targetTrainWeighting)
        databaseDevided["sourceTestWeighting"] = copy.deepcopy(sourceTestWeighting)
        databaseDevided["targetTestWeighting"] = copy.deepcopy(targetTestWeighting)
        databaseDevided["sourceValWeighting"] = copy.deepcopy(sourceValWeighting)
        databaseDevided["targetValWeighting"] = copy.deepcopy(targetValWeighting)


    # Normalisieren der Daten
    print("Normalisiere Daten", flush=True)

    # 1. Normierungsparameter aus den Trainingsdaten

    # 1.1 Features
    # a) Source und Target Train Features
    if parameters["initialTrainingData"] == "All":  # Source und Target (ST, wST)
        featuresForNorm = np.concatenate((databaseDevided["sourceTrainFeatures"],
                                          databaseDevided["targetTrainFeatures"]), axis=0)  # Zusammenhängen der Datensätze
    # b) Target Train Features
    elif parameters["initialTrainingData"] == "Target":
        featuresForNorm = databaseDevided["targetTrainFeatures"]  # nur Target
    # c) Source Train Features
    elif parameters["initialTrainingData"] == "Source":  # nur Source
        featuresForNorm = databaseDevided["sourceTrainFeatures"]
    else:
        raise Exception("Fall nicht abgedeckt!")

    if parameters["featureType"] == "TimeSeries" or task == "Regression": # Features sind in Zeitreihenformat
        featuresForNorm = np.concatenate(featuresForNorm, axis=0) # Untereinander hängen aller Zeitreihen

    databaseDevided["normFeaturePy"] = normalize_data( featuresForNorm, whatToDo="standPara" )

    # 1.2 Für Regression: Labels (RUL Werte)
    if task == "Regression":
        # a) Source und Target Train Labels
        if parameters["initialTrainingData"] == "All":  # Source und Target
            labelsForNorm = np.concatenate((databaseDevided["sourceTrainClasslabels"],
                                            databaseDevided["targetTrainClasslabels"]), axis=0)  # Zusammenhängen der Datensätze
        # b) Target Train Labels
        elif parameters["initialTrainingData"] == "Target":  # nur Target
            labelsForNorm = databaseDevided["targetTrainClasslabels"]
        # c) Source Train Labels
        elif parameters["initialTrainingData"] == "Source":  # nur Source
            labelsForNorm = databaseDevided["sourceTrainClasslabels"]
        else:
            raise Exception("Fall nicht abgedeckt!")

        labelsForNorm = np.concatenate(labelsForNorm, axis=0) # Untereinander hängen aller Zeitreihen
        databaseDevided["normRulPy"] = normalize_data( labelsForNorm, whatToDo="standPara" )

    # 2. Daten mit den Normierungsparametern normieren

    # 2.1 Features
    allFeatures = [s for s in list(databaseDevided.keys()) if "Features" in s] # Alle Einträge in denen "Features" vorkommt
    for iFeatures in allFeatures:  # alle Feature-Datensätze
        if parameters["featureType"] == "TimeSeries" or task == "Regression": # Features sind in Zeitreihenformat
            for i in range(len(databaseDevided[iFeatures])): # Für jede Zeitreihe
                databaseDevided[iFeatures][i] = normalize_data( databaseDevided[iFeatures][i], whatToDo="stand",
                                                                norm=databaseDevided["normFeaturePy"]  )
        else:
            databaseDevided[iFeatures] = normalize_data( databaseDevided[iFeatures], whatToDo="stand",
                                                         norm=databaseDevided["normFeaturePy"]  )

    # 2.2 Für Regression: Labels (RUL Werte)
    if task == "Regression": # Labels normalisieren
        allLabels = [s for s in list(databaseDevided.keys()) if "Classlabels" in s] # Alle Einträge in denen "Classlabels" vorkommt
        for iLabels in allLabels:  # alle Label-Datensätze
            for i in range(len(databaseDevided[iLabels])): # Für jede Zeitreihe
                databaseDevided[iLabels][i] = normalize_data( databaseDevided[iLabels][i], whatToDo="stand",
                                                              norm=databaseDevided["normRulPy"] )


    # Mittlere Zeitreihenlänge für das Sliding Window (CNN/LSTM, Regression)
    if parameters["activateConvRegrBatchsizeOverOne"] == True:
        if parameters["initialTrainingData"]=="All": # Fall 1: Target und Source Daten
            lengths = [ts.shape[0] for ts in np.concatenate((databaseDevided["sourceTrainFeatures"], databaseDevided["sourceValFeatures"],
                                                             databaseDevided["targetTrainFeatures"], databaseDevided["targetValFeatures"]))]  # Prüfe Länge der Zeitreihen
        elif parameters["initialTrainingData"] == "Source":  # nur Source
            lengths = [ts.shape[0] for ts in np.concatenate((databaseDevided["sourceTrainFeatures"], databaseDevided["sourceValFeatures"]))]
        elif parameters["initialTrainingData"] == "Target":  # nur Target
            lengths = [ts.shape[0] for ts in np.concatenate((databaseDevided["targetTrainFeatures"], databaseDevided["targetValFeatures"]))]
        else:
            raise Exception("Unberücksichtigter Fall! Code prüfen!")
        databaseDevided["convRecBatchsizeOverOneMeanLength"]  = np.mean(lengths)
    else:
        databaseDevided["convRecBatchsizeOverOneMeanLength"] = None


    # Training
    print("Starte Training der Netze", flush=True)

    Coordination_Function(database=databaseDevided, parameters=parameters, pathesParts=pathes, hypOptYesNo=hypOptYesNo,
                          activateParallel=activateParallel, runInSeparateProcess=runInSeparateProcess, logPathOut=logPathOut,
                          logPathErr=logPathErr, plotLock=plotLock, randomSeed=randomSeed)

    # RAM freigeben
    gc.collect()

    print("Ende Training der Netze", flush=True)

    # Get the current RAM usage
    ramUsage = psutil.virtual_memory().used
    print(f"Genutzter RAM am Ende der Iteration: {ramUsage / (1024 ** 3):.2f} GB\n", flush=True)


    # Speichern Iterationsvariablen
    pickle_dump_with_retry([sourceTestIdx, targetTestIdx, sourceValIdx, targetValIdx, targetDomain],
                           pathWithTarget + "/" + "savedVariables" + "_it" + str(numRep) + ".pkl")


    # Ausgaben zurück auf die Konsole
    if logInFile==True:
        sys.stdout.close()
        sys.stderr.close()
        sys.stdout = originalStdout
        sys.stderr = originalStderr
        outFile.close()
        errFile.close()


def Coordination_Function(database, parameters, pathesParts, hypOptYesNo, activateParallel, runInSeparateProcess,
                          logPathOut, logPathErr, plotLock, randomSeed):
    """
    Hauptkoordinationsfunktion, die für eine feste Source-Target-Konfiguration die Daten normalisiert, aufteilt
    (Source/Target/Train/Val/Test), optional Ähnlichkeitsgewichte berechnet und danach die Hyperparameter-
    Optimierung sowie das abschließende Training und die Evaluation über
    `Training_And_Evaluation_Process_Coordination` steuert.

    Parameter:
    - database (dict): Datenbankstruktur mit Features (signalPy), Labels (labelPy),
      Messreihennamen (namePy), Domänenlabels (domainPy), Normierungsparametern u. a.
    - parameters (dict): Trainings-, Netz- und Evaluationsparameter.
    - pathesParts (dict): Teilpfade für Speicherdateien und Plots.
    - hypOptYesNo (bool): Hyperparameter-Optimierung aktivieren.
    - activateParallel (bool): Parallele Ausführung aktiv (beeinflusst Plotverhalten).
    - runInSeparateProcess (bool): Training in separatem Prozess starten.
    - logPathOut, logPathErr (str | None): Pfade für Ausgabe- und Fehler-Logdateien.
    - plotLock (multiprocessing.Lock | None): Mutex für thread-sicheres Plotten.
    - randomSeed (int): Zufallsseed für Reproduzierbarkeit.

    Rückgabe:
    - None: Ergebnisse werden als .pkl-Dateien gespeichert.
    """


    ################################################ Parameterauslesung ################################################

    # Auslesen der benötigten Parameter/Daten (die für alle Netze existieren)
    hypOptSteps = parameters["hypOptSteps"]
    hypOptEarlyStopping=parameters["hypOptEarlyStopping"]
    netType = parameters["netType"]
    featureType = parameters["featureType"]
    activationDense = parameters["ACTIVATION_DENSE"]
    activationConv = parameters["ACTIVATION_CONV"]
    paddingConv = parameters["PADDING_CONV"]
    paddingPool = parameters["PADDING_POOL"]
    activationRecOut=parameters["ACTIVATION_REC_OUT"]
    activationRecInter=parameters["ACTIVATION_REC_INTER"]

    earlyStoppingEpochs = parameters["earlyStoppingEpochs"]
    trainEpochs = parameters["trainEpochs"]

    lossFunction = parameters["lossFunction"]
    metric = parameters["metric"]
    initialTrainingData = parameters["initialTrainingData"]
    weightedTraining = parameters["weightedTraining"]

    signalNamesPy = database["signalNamesPy"]
    normFeaturePy = database["normFeaturePy"]
    dataTask = database["dataTask"]
    data = database["data"]
    target = database["target"]
    sourceTrainFeatures = database["sourceTrainFeatures"]
    sourceTestFeatures = database["sourceTestFeatures"]
    sourceValFeatures = database["sourceValFeatures"]
    sourceTrainClasslabels = database["sourceTrainClasslabels"]
    sourceTestClasslabels = database["sourceTestClasslabels"]
    sourceValClasslabels = database["sourceValClasslabels"]
    targetTrainFeatures = database["targetTrainFeatures"]
    targetTestFeatures = database["targetTestFeatures"]
    targetValFeatures = database["targetValFeatures"]
    targetTrainClasslabels = database["targetTrainClasslabels"]
    targetTestClasslabels = database["targetTestClasslabels"]
    targetValClasslabels = database["targetValClasslabels"]

    # Anzahl der Klassen aus allen Source-Daten
    if dataTask == "Classification":
        numClasses = len(np.unique(np.concatenate((sourceTrainClasslabels, sourceValClasslabels, sourceTestClasslabels))))
    else:
        numClasses = None

    le = database["le"]

    if weightedTraining["activate"] == True:
        sourceTrainWeighting = database["sourceTrainWeighting"]
        targetTrainWeighting = database["targetTrainWeighting"]
        sourceTestWeighting = database["sourceTestWeighting"]
        targetTestWeighting = database["targetTestWeighting"]
        sourceValWeighting = database["sourceValWeighting"]
        targetValWeighting = database["targetValWeighting"]
    else:
        sourceTrainWeighting = None
        targetTrainWeighting = None
        sourceTestWeighting = None
        targetTestWeighting = None
        sourceValWeighting = None
        targetValWeighting = None


    # Daten abhängig von Aufgabe (Regression oder Klassifikation)
    if dataTask == "Regression":
        normRulPy = database["normRulPy"] # Normierungsparameter für Rücknormierung
    elif dataTask == "Classification":
        normRulPy = []

    activateConvRegrBatchsizeOverOne = parameters["activateConvRegrBatchsizeOverOne"]
    convRecBatchsizeOverOneMeanLength = database["convRecBatchsizeOverOneMeanLength"]


    # 1. Hyperparameteroptimierung

    if hypOptYesNo == True:

        print("\n--- Starte Hyperparameteroptimierung ---", flush=True)

        # Füge Pfade zusammen
        pathes = {}
        for keys in pathesParts["start"]:
            if keys in pathesParts["end"]:
                pathes[keys] = pathesParts["start"][keys] + "HYPOPT" + pathesParts["end"][keys]   
            else:
                pathes[keys] = pathesParts["start"][keys]

        # Beste Hyperparameter bestimmen

        # Parameterbereiche abfragen
        hypParSpace = Hyp_Opt_Parameter_Space(netType=netType, data=data,
                                              activateConvRegrBatchsizeOverOne=activateConvRegrBatchsizeOverOne,
                                              enforcementPowerLaw=weightedTraining.get("enforcementPowerLaw")) # Returns None if missing

        trials = Trials()

        # Hyperparameteroptimierung mit TPE

        # Zähler für einen eigenen Seed je Evaluation
        eval_counter = [0]

        def objective(params):
            eval_counter[0] += 1
            current_seed = randomSeed + eval_counter[0] # Liest aus dem äußeren Gültigkeitsbereich
            return Training_And_Evaluation_Process_Coordination(
                    currentParams=params, sourceTrainFeatures=sourceTrainFeatures, sourceTrainClasslabels=sourceTrainClasslabels,
                    sourceTrainWeighting=sourceTrainWeighting,
                    sourceCheckFeatures=sourceValFeatures,
                    sourceCheckClasslabels=sourceValClasslabels, 
                    sourceCheckWeighting=sourceValWeighting, targetTrainFeatures=targetTrainFeatures,
                    targetTrainClasslabels=targetTrainClasslabels, 
                    targetTrainWeighting=targetTrainWeighting, 
                    targetCheckFeatures=targetValFeatures, targetCheckClasslabels=targetValClasslabels,
                    targetCheckWeighting=targetValWeighting,
                    featureType=featureType, dataTask=dataTask, netType=netType, verbose=False, pathes=pathes,
                    activationDense=activationDense, activationConv=activationConv, paddingConv=paddingConv,
                    paddingPool=paddingPool, activationRecOut=activationRecOut, activationRecInter=activationRecInter,
                    lossFunction=lossFunction, metric=metric, 
                    featureNames=signalNamesPy, normRulPy=normRulPy, normFeaturePy=normFeaturePy, le=le,
                    earlyStoppingYesNo=True,
                    earlyStoppingEpochs=earlyStoppingEpochs, trainEpochs=trainEpochs, 
                    activateDocu=False, lossOrModel=True,
                    initialTrainingData=initialTrainingData, weightedTraining=weightedTraining,
                    runInSeparateProcess=runInSeparateProcess, logPathOut=logPathOut, logPathErr=logPathErr,
                    numClasses=numClasses, convRecBatchsizeOverOneMeanLength=convRecBatchsizeOverOneMeanLength,
                    activateConvRegrBatchsizeOverOne=activateConvRegrBatchsizeOverOne, 
                    dataMapping={"sourceTrain": "STrain", "sourceCheck": "SVal", "targetTrain": "TTrain",
                                 "targetCheck": "TVal"},  # für die Doku
                    plotLock=plotLock, randomSeed=current_seed
                )

        try:

            bestHyperparameters = fmin(fn=objective,
                space=hypParSpace,
                algo=tpe.suggest,
                max_evals=hypOptSteps,
                trials=trials,
                early_stop_fn=no_progress_loss(hypOptEarlyStopping),  # Abbruch ohne Verbesserung in n Versuchen
               rstate=np.random.default_rng(randomSeed),  # reproduzierbare Suchsequenz
                verbose=True # Detailliertere Infos loggen
                )
            # Flush the output buffer to ensure all data is written to sys.stdout 
            sys.stdout.flush()
            sys.stderr.flush()
            # Abspeichern der benötigten Hyperparameteroptimierungsiterationen
            hypOptIterationsCount = dict()
            hypOptIterationsCount["performed"] = len(trials.trials) # Durchgeführte Iterationen
            hypOptIterationsCount["bestIteration"] = trials.best_trial['tid'] + 1  # gewählte Iteration (1-basiert)

        except Exception as e:
            print(f"Exception in Coordination_Function: Hyperparameter optimization failed: {e}", flush=True)
            sys.stdout.flush()
            sys.stderr.flush()
            raise


        # Umwandeln von Float-Zahlen ohne Nachkommastelle zu Int-Zahlen
        for fruit in bestHyperparameters.keys():
           if bestHyperparameters[fruit] == int(bestHyperparameters[fruit]): # Umwandeln von float zu int
               bestHyperparameters[fruit] =  int(bestHyperparameters[fruit])

        # Speichere beste Hyperparameter für das Netz
        pickle_dump_with_retry(bestHyperparameters, pathes["bestHyperparameters"])

        # Speichern des untersuchten Hyperparameterraums
        pickle_dump_with_retry(hypParSpace, pathes["hyperparaSpace"])

        # Speichern der durchgeführten und ausgewählten Hyperparameteriterationszahl
        pickle_dump_with_retry(hypOptIterationsCount,
                               pathes["bestHyperparameters"][:-4] + "_iterationsCount" + pathes["bestHyperparameters"][-4:])

    # 2. Finales Training mit den besten Hyperparametern

    print("\n--- Starte Finales Training (Bestimmung Epochenzahl) ---", flush=True)

    # Training mit Train-Daten zur Bestimmung der Epochenzahl (Early Stopping)

    # Füge Pfade zusammen
    pathes = {}
    for keys in pathesParts["start"]:
        if keys in pathesParts["end"]:
            pathes[keys] = pathesParts["start"][keys] + "EPOCH" + pathesParts["end"][keys]
        else:
            pathes[keys] = pathesParts["start"][keys]

    # Lade gespeicherte Hyperparameter für das Netz
    bestHyperparameters = pickle_load_with_retry(pathes["bestHyperparameters"])

    # Netz erzeugen und trainieren - Evaluation auf Val-Daten (bspw. für Early Stopping)
    model, finalEpochs \
        = Training_And_Evaluation_Process_Coordination(currentParams=bestHyperparameters, sourceTrainFeatures=sourceTrainFeatures,
            sourceTrainClasslabels=sourceTrainClasslabels, 
            sourceTrainWeighting=sourceTrainWeighting, 
            sourceCheckFeatures=sourceValFeatures, sourceCheckClasslabels=sourceValClasslabels,
            sourceCheckWeighting=sourceValWeighting,
            targetTrainFeatures=targetTrainFeatures, targetTrainClasslabels=targetTrainClasslabels,
            targetTrainWeighting=targetTrainWeighting,
            targetCheckFeatures=targetValFeatures,
            targetCheckClasslabels=targetValClasslabels, 
            targetCheckWeighting=targetValWeighting, featureType=featureType, dataTask=dataTask, netType=netType,
            verbose=False, pathes=pathes, activationDense=activationDense, activationConv=activationConv,
            paddingConv=paddingConv, paddingPool=paddingPool, activationRecOut=activationRecOut,
            activationRecInter=activationRecInter, lossFunction=lossFunction, metric=metric,
            featureNames=signalNamesPy,
            normRulPy=normRulPy, normFeaturePy=normFeaturePy, le=le, 
            earlyStoppingYesNo=True, earlyStoppingEpochs=earlyStoppingEpochs,
            trainEpochs=trainEpochs, 
            activateDocu=True, lossOrModel=False, initialTrainingData=initialTrainingData,
            weightedTraining=weightedTraining, runInSeparateProcess=runInSeparateProcess, logPathOut=logPathOut,
            logPathErr=logPathErr, numClasses=numClasses, convRecBatchsizeOverOneMeanLength=convRecBatchsizeOverOneMeanLength,
            activateConvRegrBatchsizeOverOne=activateConvRegrBatchsizeOverOne, 
            dataMapping={"sourceTrain": "STrain", "sourceCheck": "SVal", "targetTrain": "TTrain",
                         "targetCheck": "TVal"},  # für die Doku
            plotLock=plotLock, randomSeed=randomSeed
            )

    # Auslesen der sich ergebenden Epochenzahlen
    finalTrainEpochs = finalEpochs["finalTrainEpochs"]

    if finalTrainEpochs == 0:
        warnings.warn(f"WARNUNG: finalTrainEpochs=0 für Zieldomäne '{target}', "
                      f"Pfad: '{pathesParts['start']['finalEpochs']}'. "
                      "Early Stopping hat keine Verbesserung über das untrainierte Modell gefunden. "
                      "Das finale Training wird mit 0 Epochen durchgeführt (untrainiertes Modell)!")

    # Training mit Train- und Val-Daten mit der bestimmten Epochenzahl

    print("\n--- Starte Finales Training (Finales Training mit bestimmter Epochenzahl) ---", flush=True)

    # Füge Pfade zusammen
    pathes = {}
    for keys in pathesParts["start"]:
        if keys in pathesParts["end"]:
            pathes[keys] = pathesParts["start"][keys] + "FINAL" + pathesParts["end"][keys]
        else:
            pathes[keys] = pathesParts["start"][keys]

    sourceTrainValFeatures = np.concatenate((sourceTrainFeatures,sourceValFeatures))
    sourceTrainValClasslabels = np.concatenate([sourceTrainClasslabels, sourceValClasslabels])
    targetTrainValFeatures = np.concatenate((targetTrainFeatures, targetValFeatures))
    targetTrainValClasslabels = np.concatenate((targetTrainClasslabels, targetValClasslabels))

    if weightedTraining["activate"] == True:
        sourceTrainValWeighting = np.concatenate((sourceTrainWeighting, sourceValWeighting))
        targetTrainValWeighting = np.concatenate((targetTrainWeighting, targetValWeighting))
    else:
        sourceTrainValWeighting = None
        targetTrainValWeighting = None


    if activateParallel == True:
        verboseFinal= False
    else:
        verboseFinal=True

    # Unter Linux kein separater Prozess
    import platform
    system = platform.system()
    if system == "Linux":
        runInSeparateProcess = False

    # Netz erzeugen und trainieren, Evaluation auf den Testdaten (nicht für Early Stopping)
    model, _ = Training_And_Evaluation_Process_Coordination(currentParams=bestHyperparameters,
                    sourceTrainFeatures=sourceTrainValFeatures, sourceTrainClasslabels=sourceTrainValClasslabels,
                    sourceTrainWeighting=sourceTrainValWeighting,
                    sourceCheckFeatures=sourceTestFeatures,
                    sourceCheckClasslabels=sourceTestClasslabels, 
                    sourceCheckWeighting=sourceTestWeighting, targetTrainFeatures=targetTrainValFeatures,
                    targetTrainClasslabels=targetTrainValClasslabels, 
                    targetTrainWeighting=targetTrainValWeighting, 
                    targetCheckFeatures=targetTestFeatures, targetCheckClasslabels=targetTestClasslabels,
                    targetCheckWeighting=targetTestWeighting,
                    featureType=featureType, dataTask=dataTask, netType=netType, verbose=verboseFinal, pathes=pathes,
                    activationDense=activationDense, activationConv=activationConv, paddingConv=paddingConv,
                    paddingPool=paddingPool, activationRecOut=activationRecOut, activationRecInter=activationRecInter,
                    lossFunction=lossFunction, metric=metric, 
                    featureNames=signalNamesPy, normRulPy=normRulPy, normFeaturePy=normFeaturePy, le=le,
                    earlyStoppingYesNo=False,
                    earlyStoppingEpochs=[], trainEpochs=finalTrainEpochs, 
                    activateDocu=True, lossOrModel=False,
                    initialTrainingData=initialTrainingData, weightedTraining=weightedTraining,
                    runInSeparateProcess=runInSeparateProcess, logPathOut=logPathOut, logPathErr=logPathErr,
                    numClasses=numClasses, convRecBatchsizeOverOneMeanLength=convRecBatchsizeOverOneMeanLength,
                    activateConvRegrBatchsizeOverOne=activateConvRegrBatchsizeOverOne, 
                    dataMapping = {"sourceTrain": "STrainVal", "sourceCheck": "STest", "targetTrain": "TTrainVal",
                   "targetCheck": "TTest"},  # für die Doku
                    plotLock=plotLock, randomSeed=randomSeed
                    )


    # Modell und Epochenzahl speichern
    pickle_dump_with_retry(finalEpochs, pathes["finalEpochs"], mode='wb')
    retry_file_op(model.save, pathes["model"])


def Training_And_Evaluation_Process_Coordination(currentParams, sourceTrainFeatures, sourceTrainClasslabels,
            sourceTrainWeighting, sourceCheckFeatures, sourceCheckClasslabels,
            sourceCheckWeighting, targetTrainFeatures, targetTrainClasslabels, 
            targetTrainWeighting, targetCheckFeatures, targetCheckClasslabels, 
            targetCheckWeighting, featureType, dataTask, netType, verbose, pathes, activationDense, activationConv,
            paddingConv, paddingPool, activationRecOut, activationRecInter, lossFunction, metric, 
            featureNames, normRulPy, normFeaturePy, le,  
            earlyStoppingYesNo, earlyStoppingEpochs, trainEpochs, 
            activateDocu, lossOrModel, initialTrainingData, weightedTraining, runInSeparateProcess, logPathOut,
            logPathErr, numClasses, convRecBatchsizeOverOneMeanLength, activateConvRegrBatchsizeOverOne, 
            dataMapping, plotLock, randomSeed):
    """
    Schnittstelle zwischen Hyperparameter-Optimierung und dem eigentlichen Trainings- und Evaluationsaufruf.

    Parameter:
    - currentParams (dict): Aktueller Hyperparametersatz der Optimierung.
    - sourceTrainFeatures, ..., targetCheckWeighting: Source-/Target-Trainings- und
      Validierungsdaten (Features, Klassenlabels, Domänenlabels, Gewichte,
      Betriebsbedingungen).
    - featureType, dataTask, netType (str): Daten-/Aufgaben-/Netz-Charakteristik.
    - verbose, activateDocu (bool): Steuerung der Konsolenausgaben und Plots.
    - pathes (dict): Speicherpfade.
    - activationDense, activationConv, paddingConv, paddingPool, activationRecOut,
      activationRecInter (str): Architekturparameter.
    - lossFunction, metric (str): Loss-/Metrik-Namen.
    - featureNames, normRulPy, normFeaturePy (array-like): Featurenamen und
      Normierungsparameter für Auswertungsplots.
    - le (sklearn.preprocessing.LabelEncoder | None): Label-Encoder bei Klassifikation.
    - earlyStoppingYesNo (bool), earlyStoppingEpochs (int): Early-Stopping.
    - trainEpochs (int): Maximale Epochenzahl.
    - lossOrModel (str): "loss" oder "model" – steuert Rückgabe von Training_And_Evaluation.
    - initialTrainingData (str): "Source", "Target" oder "All".
    - weightedTraining (dict): Gewichtungs-Konfiguration.
    - runInSeparateProcess (bool): Training in separatem Prozess starten.
    - logPathOut, logPathErr (str | None): Logdatei-Pfade.
    - numClasses (int): Klassenanzahl bei Klassifikation.
    - convRecBatchsizeOverOneMeanLength (float | None): Mittlere Zeitreihenlänge für
      Sliding-Window-Berechnung.
    - activateConvRegrBatchsizeOverOne (bool | None): Sliding-Window-Modus aktivieren.
    - dataMapping (dict): Beschreibungstexte für Plots/Doku.
    - plotLock (multiprocessing.Lock | None): Mutex für Plots.
    - randomSeed (int | None): Zufallsseed.

    Rückgabe:
    - (float | tuple): Loss-Wert (bei lossOrModel="loss") oder (model, finalTrainEpochs,
      informationText) (bei lossOrModel="model").
    """


    # Ab hier Aufteilung in Sliding Windows (betrifft nur die lokale Variable)

    if activateConvRegrBatchsizeOverOne == True:  # Sliding Window (nur Regression mit CNN/LSTM)


        windowSize = math.ceil( currentParams["convRecBatchsizeOverOneWindowSizePercentageOfMeanLength"]
                                * convRecBatchsizeOverOneMeanLength )
        sourceTrainFeatures, sourceTrainClasslabels \
            = create_sliding_windows_with_padding(allFeatures=sourceTrainFeatures, allLabels=sourceTrainClasslabels,
                                                  windowSize=windowSize, featurePadding=0.0, labelPadding="first")
        sourceCheckFeatures, sourceCheckClasslabels \
            = create_sliding_windows_with_padding(allFeatures=sourceCheckFeatures, allLabels=sourceCheckClasslabels,
                                                  windowSize=windowSize, featurePadding=0.0, labelPadding="first")
        targetTrainFeatures, targetTrainClasslabels \
            = create_sliding_windows_with_padding(allFeatures=targetTrainFeatures, allLabels=targetTrainClasslabels,
                                                  windowSize=windowSize, featurePadding=0.0, labelPadding="first")
        targetCheckFeatures, targetCheckClasslabels \
            = create_sliding_windows_with_padding(allFeatures=targetCheckFeatures, allLabels=targetCheckClasslabels,
                                                  windowSize=windowSize, featurePadding=0.0, labelPadding="first")


    elif dataTask == "Classification" and ("CNN" in netType or "LSTM" in netType):
        # Klassifikation mit CNN/LSTM: 4D-Array (Zeitreihen x Fenster x Fensterlänge x Features)
        sourceTrainFeatures = np.array([np.expand_dims(x, axis=0) for x in sourceTrainFeatures])
        sourceCheckFeatures = np.array([np.expand_dims(x, axis=0) for x in sourceCheckFeatures])
        targetTrainFeatures = np.array([np.expand_dims(x, axis=0) for x in targetTrainFeatures])
        targetCheckFeatures = np.array([np.expand_dims(x, axis=0) for x in targetCheckFeatures])

    # Bestimme Batch Size in Prozent (später angewendet auf die Trainingsdatenmenge)
    batchPercentageSize = currentParams["batchSizePercentageOfTrainSize"]

    try:

        # Flush the output buffer to ensure all data is written to sys.stdout 
        sys.stdout.flush()
        sys.stderr.flush()

        if runInSeparateProcess == True:

            # Aufruf in separatem Prozess (RAM-Freigabe)
            queue = multiprocessing.Queue()
            process = multiprocessing.Process(target=Training_And_Evaluation,
                          args=(currentParams, sourceTrainFeatures, sourceTrainClasslabels, 
                                sourceTrainWeighting, sourceCheckFeatures, sourceCheckClasslabels,
                                sourceCheckWeighting, targetTrainFeatures, targetTrainClasslabels,
                                targetTrainWeighting, targetCheckFeatures,
                                targetCheckClasslabels, targetCheckWeighting, featureType, dataTask,
                                netType, verbose, pathes, activationDense, activationConv, paddingConv, paddingPool,
                                activationRecOut, activationRecInter, lossFunction, metric, 
                                featureNames, normRulPy, normFeaturePy, le,  
                                earlyStoppingYesNo, earlyStoppingEpochs, trainEpochs, 
                                activateDocu, lossOrModel, initialTrainingData, weightedTraining, runInSeparateProcess,
                                logPathOut, logPathErr, numClasses, batchPercentageSize, dataMapping,
                                plotLock, queue, randomSeed))
            process.start()
            process.join()  # Waits for the process to complete

            # Abbruch, wenn ein Prozess scheitert
            if process.exitcode is None:
                process.terminate()
                process.join()
                raise TimeoutError("Training_And_Evaluation Subprozess hängt (exitcode=None).")
            if process.exitcode != 0:
                raise RuntimeError(
                    f"Training_And_Evaluation Subprozess fehlgeschlagen (exitcode={process.exitcode}). "
                    f"Siehe Error-Log: {logPathErr}SubProc.txt"
                )
            # Ergebnis holen (mit Timeout)
            try:
                if lossOrModel == False:
                    finalEpochs = queue.get(timeout=10)
                    # Lade das Modell
                    with retry_file_op(open, pathes["tempCheckpointModelEarlyStop"] + ".json", "r") as file:
                        model_json = file.read()
                    model = tf.keras.models.model_from_json(model_json)
                    retry_file_op(model.load_weights, pathes["tempCheckpointModelEarlyStop"] + ".weights.h5")
                    os.remove(pathes["tempCheckpointModelEarlyStop"] + ".weights.h5")
                    os.remove(pathes["tempCheckpointModelEarlyStop"] + ".json")
                else:
                    loss = queue.get(timeout=10)
            except queue_mod.Empty:
                raise RuntimeError("Subprozess endete ohne Ergebnis in der Queue (queue.Empty).")


        else:
            if lossOrModel==False:
                model, finalEpochs \
                    = Training_And_Evaluation(currentParams, sourceTrainFeatures, sourceTrainClasslabels, 
                        sourceTrainWeighting, sourceCheckFeatures, sourceCheckClasslabels,
                        sourceCheckWeighting, targetTrainFeatures, targetTrainClasslabels,
                        targetTrainWeighting, targetCheckFeatures,
                        targetCheckClasslabels, targetCheckWeighting, featureType, dataTask,
                        netType, verbose, pathes, activationDense, activationConv, paddingConv, paddingPool, activationRecOut,
                        activationRecInter, lossFunction, metric, featureNames,
                        normRulPy, normFeaturePy, le,  earlyStoppingYesNo, earlyStoppingEpochs,
                        trainEpochs, activateDocu, lossOrModel,
                        initialTrainingData, weightedTraining, runInSeparateProcess, logPathOut, logPathErr, numClasses,
                        batchPercentageSize, dataMapping, plotLock, randomSeed=randomSeed)
            else:
                loss \
                    = Training_And_Evaluation(currentParams, sourceTrainFeatures, sourceTrainClasslabels, 
                        sourceTrainWeighting, sourceCheckFeatures, sourceCheckClasslabels,
                        sourceCheckWeighting, targetTrainFeatures, targetTrainClasslabels,
                        targetTrainWeighting, targetCheckFeatures,
                        targetCheckClasslabels, targetCheckWeighting, featureType, dataTask,
                        netType, verbose, pathes, activationDense, activationConv, paddingConv, paddingPool, activationRecOut,
                        activationRecInter, lossFunction, metric, featureNames,
                        normRulPy, normFeaturePy, le,  earlyStoppingYesNo, earlyStoppingEpochs,
                        trainEpochs, activateDocu, lossOrModel,
                        initialTrainingData, weightedTraining, runInSeparateProcess, logPathOut, logPathErr, numClasses,
                        batchPercentageSize, dataMapping, plotLock, randomSeed=randomSeed)


        if lossOrModel==False:
            return model, finalEpochs
        else:
            return loss


    except Exception as e:
        print(f"Exception in Training_And_Evaluation_Process_Coordination: {e}", flush=True)
        raise


def Training_And_Evaluation(currentParams, sourceTrainFeatures, sourceTrainClasslabels, 
            sourceTrainWeighting, sourceCheckFeatures, sourceCheckClasslabels, 
            sourceCheckWeighting, targetTrainFeatures, targetTrainClasslabels, targetTrainWeighting,
            targetCheckFeatures, targetCheckClasslabels, targetCheckWeighting,
            featureType, dataTask, netType, verbose, pathes, activationDense, activationConv, paddingConv, paddingPool,
            activationRecOut, activationRecInter, lossFunction, metric, featureNames,
            normRulPy, normFeaturePy, le,  earlyStoppingYesNo, earlyStoppingEpochs, trainEpochs,
            activateDocu, lossOrModel, initialTrainingData, weightedTraining,
            runInSeparateProcess, logPathOut, logPathErr, numClasses, batchPercentageSize, dataMapping,
            plotLock, queue=None, randomSeed=None):
    """
    Trainiert und evaluiert ein neuronales Netz mit einem gegebenen Hyperparametersatz.

    Parameter:
    - currentParams (dict): Hyperparametersatz (Ausgabe der Bayes'schen Optimierung oder
      manuell definiert).
    - sourceTrainFeatures, ..., targetCheckWeighting: Trainings- und Validierungsdaten
      (Features, Klassenlabels, Domänenlabels, Gewichte, Betriebsbedingungen) für
      Source- und Target-Domäne.
    - featureType, dataTask, netType (str): Daten-/Aufgaben-/Netz-Charakteristik.
    - verbose, activateDocu (bool): Steuerung der Ausgaben und Plots.
    - pathes (dict): Speicherpfade.
    - activationDense, activationConv, paddingConv, paddingPool, activationRecOut,
      activationRecInter (str): Architekturparameter.
    - lossFunction, metric (str): Loss-/Metrik-Namen.
    - featureNames, normRulPy, normFeaturePy: Featurenamen und Normierungsparameter.
    - le (sklearn.preprocessing.LabelEncoder | None): Label-Encoder bei Klassifikation.
    - earlyStoppingYesNo (bool), earlyStoppingEpochs (int): Early-Stopping-Konfiguration.
    - trainEpochs (int): Maximale Epochenzahl.
    - lossOrModel (str): "loss" (Rückgabe für Hyperopt) oder "model" (finales Training).
    - initialTrainingData (str): "Source", "Target" oder "All".
    - weightedTraining (dict): Konfiguration des gewichteten Trainings.
    - runInSeparateProcess (bool): Ausführung in separatem Prozess.
    - logPathOut, logPathErr (str | None): Logdatei-Pfade.
    - numClasses (int): Klassenanzahl bei Klassifikation.
    - batchPercentageSize (float | None): Batchgröße als Anteil der Trainingsdaten.
    - dataMapping (dict): Beschreibungstexte für Plots/Doku.
    - plotLock (multiprocessing.Lock | None): Mutex für Plots.
    - queue (multiprocessing.Queue | None): Queue für Rückgabewert bei separatem Prozess.
    - randomSeed (int | None): Zufallsseed.

    Rückgabe:
    - (float | tuple): Loss-Wert bei lossOrModel="loss"; (model, finalEpochs,
      informationText) bei lossOrModel="model". Bei Ausführung in separatem Prozess über
      queue zurückgegeben.
    """


    # Seed für Netzinitialisierung und Datenmischen
    if randomSeed is not None:
        tf.keras.utils.set_random_seed(int(randomSeed))


    # Optional: Power-Law-Verschärfung der Gewichte
    if weightedTraining["activate"] == True:
        a = currentParams["enforcementPowerLaw_a"]
        sourceTrainWeighting = sourceTrainWeighting.copy() ** a  # Kopie
        sourceCheckWeighting = sourceCheckWeighting.copy() ** a
        targetTrainWeighting = targetTrainWeighting.copy() ** a
        targetCheckWeighting = targetCheckWeighting.copy() ** a

    try:

        # Logging in Datei (bei Ausführung in separatem Prozess)
        if (not (logPathOut==None or logPathErr==None)) and runInSeparateProcess:
            outFile = retry_file_op(open, logPathOut + 'SubProc.txt', 'a', encoding="utf-8")
            errFile = retry_file_op(open, logPathErr + 'SubProc.txt', 'a', encoding="utf-8")
            sys.stdout = outFile
            sys.stderr = errFile

        # Get the current RAM usage
        ramUsage = psutil.virtual_memory().used
        print(f"Genutzter RAM am Anfang der Iteration: {ramUsage / (1024 ** 3):.2f} GB\n", flush=True)

        # Netz erzeugen und trainieren

        finalEpochs = {}

        if verbose == True:
            print("\nStarte Netzgenerierung und Training", flush=True)

        # Modell erzeugen und trainieren
        model, finalEpochs["finalTrainEpochs"], informationText \
            = Get_Net(sourceTrainFeatures=sourceTrainFeatures, sourceTrainClasslabels=sourceTrainClasslabels,
                      sourceTrainWeighting=sourceTrainWeighting, sourceCheckFeatures=sourceCheckFeatures,
                      sourceCheckClasslabels=sourceCheckClasslabels, sourceCheckWeighting=sourceCheckWeighting,
                      targetTrainFeatures=targetTrainFeatures, targetTrainClasslabels=targetTrainClasslabels,
                      targetTrainWeighting=targetTrainWeighting, targetCheckFeatures=targetCheckFeatures,
                      targetCheckClasslabels=targetCheckClasslabels, targetCheckWeighting=targetCheckWeighting,
                      featureType=featureType, dataTask=dataTask, netType=netType, verbose=verbose,
                      activateDocu=activateDocu, pathes=pathes, hyperparameter=currentParams,
                      activationDense=activationDense, activationConv=activationConv, paddingConv=paddingConv,
                      paddingPool=paddingPool, activationRecOut=activationRecOut, activationRecInter=activationRecInter,
                      lossFunction=lossFunction, metric=metric, earlyStoppingYesNo=earlyStoppingYesNo,
                      earlyStoppingEpochs=earlyStoppingEpochs, trainEpochs=trainEpochs,
                      initialTrainingData=initialTrainingData, weightedTraining=weightedTraining,
                      numClasses=numClasses, batchPercentageSize=batchPercentageSize, dataMapping=dataMapping)


        modelEvaluate = model

        if activateDocu==True:  # Netzstruktur plotten
            if plotLock is not None:  # Lock bei paralleler Ausführung
                plotLock.acquire()
            try:
                tf.keras.utils.plot_model(modelEvaluate, to_file=pathes["plotNet"],
                                          show_shapes=True, show_layer_names=True)
            except Exception as e:
                print(f"Modell konnte nicht geplottet werden. Versuche kleinere DPI-Zahl: {e}", flush=True)
                dpi = 96
                maxRetries = 5
                for attempt in range(maxRetries):
                    try:
                        tf.keras.utils.plot_model(modelEvaluate, to_file=pathes["plotNet"],
                                                  show_shapes=True, show_layer_names=True, dpi=dpi)
                        break # Erfolgreich
                    except Exception as e:
                        print(f"Modell konnte nicht geplottet werden mit dpi={dpi}. Versuche kleinere DPI-Zahl: {e}", flush=True)
                        dpi = dpi - 10 # Verringere DPI Zahl
                        if attempt == maxRetries - 1: # Abbruch, wenn Loop durch
                            print(f"Modell konnte nicht geplottet werden. Alle Versuche sind fehlgeschlagen: {e}", flush=True)
                            # PNG-Fallback
                            try:
                                plotNetPng = pathes["plotNet"].replace(".pdf", ".png")
                                tf.keras.utils.plot_model(modelEvaluate, to_file=plotNetPng,
                                                          show_shapes=True, show_layer_names=True)
                                print(f"Modell als PNG-Fallback gespeichert: {plotNetPng}", flush=True)
                            except Exception as e2:
                                # Text-Fallback mit model.summary()
                                print(f"Auch PNG-Fallback fehlgeschlagen: {e2}. Speichere model.summary() als Textdatei.", flush=True)
                                try:
                                    import io
                                    stream = io.StringIO()
                                    modelEvaluate.summary(print_fn=lambda x: stream.write(x + '\n'))
                                    summaryPath = pathes["plotNet"].replace(".pdf", "_summary.txt")
                                    with retry_file_op(open, summaryPath, "w") as f:
                                        f.write(stream.getvalue())
                                    print(f"model.summary() als Textfallback gespeichert: {summaryPath}", flush=True)
                                except Exception as e3:
                                    print(f"Auch Text-Fallback fehlgeschlagen, keine Netzdokumentation gespeichert: {e3}", flush=True)
            finally:
                if plotLock is not None:
                    plotLock.release()

        # Evaluation der Netze auf den Testdaten (Source und Target)


        # Hyperparameteroptimierung: nur Loss, finale Evaluation: zusätzlich Plots und ungewichtete Metriken

        # Evaluation auf den Source-Daten
        if weightedTraining["activate"] == True:
            # Gewichteter Source-Loss
            sourceCheckWeightingSel = sourceCheckWeighting
            tempStrSourceWeight = "gew "
        else: 
            # Ohne gewichtetes Training: ungewichtete Source-Daten
            sourceCheckWeightingSel = None
            tempStrSourceWeight = ""

        # Target Daten immer ohne Ähnlichkeitsgewichte evaluieren
        targetCheckWeightingSel = None
        tempStrTargetWeight = ""


        if dataTask == "Regression":
            # Regression: Gewicht je Punkt durch die Länge der Zeitreihe teilen


            # Klassifikation: keine Längengewichte

            # Einarbeitung Längenanpassungsgewichte
            sourceCheckWeightingSel = add_length_weighting(features=sourceCheckFeatures, weighting=sourceCheckWeightingSel)
            targetCheckWeightingSel = add_length_weighting(features=targetCheckFeatures, weighting=targetCheckWeightingSel)
            # Target-Loss ohne Ähnlichkeitsgewichte, mit Längengewichten

        docu = {"activateDocu": activateDocu}
        if activateDocu == True:
            docu["featureNames"] = featureNames
            docu["normRulPy"] = normRulPy
            docu["normFeaturePy"] = normFeaturePy

        # Batch Size der Evaluation fest auf 32
        defaultBatchSizeEvaluation = 32

        # Evaluierung des Netzes mit Source-Daten.
        if activateDocu == True:
            docu["informationText"] = informationText + " - COORDINATION Test " + tempStrSourceWeight + dataMapping["sourceCheck"]
            docu["path1"] = pathes["plotResults"] + "-Test_S"
            docu["path2"] = pathes["faultMetrics"] + "-Test_S"
        lossS = Evaluate_Nets(model=modelEvaluate, features=sourceCheckFeatures, labels=sourceCheckClasslabels, weights=sourceCheckWeightingSel,
                      featureType=featureType, dataTask=dataTask, docu=docu, batchSize=defaultBatchSizeEvaluation, le=le,
                      alsoReturnMetrics=False)

        # Evaluierung des Netzes mit Target-Daten.
        if activateDocu == True:
            docu["informationText"] = informationText + " - COORDINATION Test " + tempStrTargetWeight + dataMapping["targetCheck"]
            docu["path1"] = pathes["plotResults"] + "-Test_T"
            docu["path2"] = pathes["faultMetrics"] + "-Test_T"
        lossT = Evaluate_Nets(model=modelEvaluate, features=targetCheckFeatures, labels=targetCheckClasslabels, weights=targetCheckWeightingSel,
                      featureType=featureType, dataTask=dataTask, docu=docu, batchSize=defaultBatchSizeEvaluation, le=le,
                      alsoReturnMetrics=False)

        if initialTrainingData == "Source": # Training auf Source Daten (S, wS)
            loss = lossS  # Hyperparameteroptimierung mit dem Source-Loss
        elif initialTrainingData == "Target":  # nur Target
            loss = lossT  # Hyperparameteroptimierung mit dem Target-Loss
        elif initialTrainingData == "All":  # Source und Target
            loss = lossT  # Hyperparameteroptimierung mit dem Target-Loss

        if verbose == True:
            print("Ende Training_And_Evaluation Loop", flush=True)

        # Logging in Datei (bei Ausführung in separatem Prozess)
        if (not (logPathOut is None or logPathErr is None)) and runInSeparateProcess:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout.close()
            sys.stderr.close()
            outFile.close()
            errFile.close()


        if runInSeparateProcess == False:
            if lossOrModel == False:
                return model, finalEpochs
            else:
                return loss
        else: # In separatem Prozess Rückgabe über die Queue
            if lossOrModel == False:
                # Modell über eine temporäre Datei übergeben
                modelJson = model.to_json()
                with retry_file_op(open, pathes["tempCheckpointModelEarlyStop"] + ".json", 'w') as file:
                    file.write(modelJson) # Architektur
                retry_file_op(model.save_weights, pathes["tempCheckpointModelEarlyStop"] + ".weights.h5") # Gewichte

                queue.put(finalEpochs) # Put the result in the queue
            else:
                queue.put(loss) # Put the result in the queue

    except Exception as e:
        print(f"Exception in Training_And_Evaluation: {e}", flush=True)
        raise

