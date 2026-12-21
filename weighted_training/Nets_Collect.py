"""
Autor: Marcel Braig
Version: 6.0
Datum: 14.12.2026
Koordinationsfunktionen für das Erzeugen, Trainieren und Bereitstellen der Netze. Stellt eine
einheitliche Schnittstelle (`Get_Net`) bereit, hinter der je nach netType (MLP, CNN, LSTM) die
passende Architektur erzeugt und mit dem Mini-Batch-Trainings-Loop trainiert wird.
"""

# Bibliotheken einladen

# Standard Bibliotheken
import tensorflow as tf
import numpy as np
import math

# Einladen des selbst erstellten Codes
from Nets_Only import MLP_Net, CNN_Net, LSTM_Net
from Train_Nets import Train_Loop_Batch


def Get_Net(sourceTrainFeatures, sourceTrainClasslabels, sourceTrainWeighting, sourceCheckFeatures, sourceCheckClasslabels,
            sourceCheckWeighting, targetTrainFeatures, targetTrainClasslabels, targetTrainWeighting, targetCheckFeatures,
            targetCheckClasslabels, targetCheckWeighting, featureType, dataTask, netType, verbose, activateDocu, pathes,
            hyperparameter, activationDense, activationConv, paddingConv, paddingPool, activationRecOut, activationRecInter,
            lossFunction, metric, earlyStoppingYesNo, earlyStoppingEpochs, trainEpochs, initialTrainingData, weightedTraining,
            numClasses, batchPercentageSize, dataMapping):
    """
    Erstellt ein Netz passender Architektur (über `Generate_Net`) und führt anschließend das Training (über
    `Train_Net`) durch.

    Parameter:
    - sourceTrain*/sourceCheck*/targetTrain*/targetCheck* (numpy.ndarray): Source-/Target-Daten
      (Features, Labels, Gewichtung) für Training und Validierung ("Check").
    - featureType (str): "Points" (MLP) oder "TimeSeries" (CNN, LSTM).
    - dataTask (str): "Regression" oder "Classification".
    - netType (str): "MLP", "CNN" oder "LSTM".
    - verbose, activateDocu (bool): Steuerung der Ausgaben/Plots.
    - pathes (dict): Pfade für Loss-Plots und Checkpoint-Dateien.
    - hyperparameter (dict): Aktuelles Hyperparameter-Set.
    - activationDense, activationConv, paddingConv, paddingPool, activationRecOut, activationRecInter
      (str): Architekturparameter.
    - lossFunction, metric (str): Loss-/Metrik-Bezeichnungen.
    - earlyStoppingYesNo (bool), earlyStoppingEpochs (int): Early-Stopping-Konfiguration.
    - trainEpochs (int): Maximale Anzahl an Trainingsepochen.
    - initialTrainingData (str): "Source", "Target" oder "All".
    - weightedTraining (dict): Aktivierungs-Information für gewichtetes Training.
    - numClasses (int): Anzahl Klassen (bei Klassifikation).
    - batchPercentageSize (float): Batch-Größe als Anteil der Trainingsdaten.
    - dataMapping (dict): Beschreibungstexte je Datentyp für die Doku.

    Rückgabe:
    - tuple: (model, finalTrainEpochs, informationText) - das trainierte Modell, die tatsächlich
      durchgeführten Trainings-Epochen sowie ein beschreibender Info-Text für Plots und Speicherdateien.
    """

    if "MLP" not in netType:  # CNN und LSTM: Länge der Sliding Windows
        windowSize = sourceTrainFeatures[0].shape[1]
    else:
        windowSize = None

# Netz erzeugen

    model = Generate_Net(sourceTrainFeatures=sourceTrainFeatures, featureType=featureType, dataTask=dataTask,
                         netType=netType, hyperparameter=hyperparameter, activationDense=activationDense,
                         activationConv=activationConv, paddingConv=paddingConv, paddingPool=paddingPool,
                         activationRecOut=activationRecOut, activationRecInter=activationRecInter,
                         lossFunction=lossFunction, metric=metric, numClasses=numClasses, windowSize=windowSize,
                         verbose=verbose)

# Netz trainieren

    model, finalTrainEpochs, informationText \
        = Train_Net(model=model, sourceTrainFeatures=sourceTrainFeatures, sourceTrainClasslabels=sourceTrainClasslabels,
                    sourceTrainWeighting=sourceTrainWeighting, sourceCheckFeatures=sourceCheckFeatures,
                    sourceCheckClasslabels=sourceCheckClasslabels, sourceCheckWeighting=sourceCheckWeighting,
                    targetTrainFeatures=targetTrainFeatures, targetTrainClasslabels=targetTrainClasslabels,
                    targetTrainWeighting=targetTrainWeighting, targetCheckFeatures=targetCheckFeatures,
                    targetCheckClasslabels=targetCheckClasslabels, targetCheckWeighting=targetCheckWeighting,
                    dataTask=dataTask, netType=netType, verbose=verbose, activateDocu=activateDocu,
                    pathPlotLoss=pathes["plotTraining"], pathCheckpoint=pathes["tempCheckpointModelEarlyStop"],
                    featureType=featureType, earlyStoppingYesNo=earlyStoppingYesNo,
                    earlyStoppingEpochs=earlyStoppingEpochs, trainEpochs=trainEpochs,
                    initialTrainingData=initialTrainingData, weightedTraining=weightedTraining,
                    batchPercentageSize=batchPercentageSize, dataMapping=dataMapping)

    return model, finalTrainEpochs, informationText # Trainiertes Netz übergeben


# Funktionen


def Generate_Net(sourceTrainFeatures, featureType, dataTask, netType, hyperparameter, activationDense, activationConv,
                 paddingConv, paddingPool, activationRecOut, activationRecInter, lossFunction, metric, numClasses,
                 windowSize, verbose):
    """
    Bestimmt Eingangs-/Ausgangsdimensionen, ruft die passende Builder-Funktion (MLP_Net, CNN_Net, LSTM_Net) auf und
    kompiliert das Modell (Adam-Optimizer, gewichtete Metrik).

    Parameter:
    - sourceTrainFeatures (numpy.ndarray): Wird nur zur Bestimmung von `dimInputLayer` verwendet.
    - featureType (str): "Points" oder "TimeSeries".
    - dataTask (str): "Regression" oder "Classification".
    - netType (str): Netzart.
    - hyperparameter (dict): Hyperparameter-Set.
    - activationDense, activationConv, paddingConv, paddingPool, activationRecOut, activationRecInter
      (str): Architekturparameter.
    - lossFunction, metric (str): Werden zum Compilieren verwendet.
    - numClasses (int): Anzahl Klassen bei Klassifikation.
    - windowSize (int | None): Feste Sliding-Window-Größe oder None.
    - verbose (bool): Steuerung der `summary()`-Ausgabe.

    Rückgabe:
    - model (keras.Model): Erzeugtes und kompiliertes Modell.
    """

    # Dimension Input/Output bestimmen

    # Dimension des Input-Layers (d. h. Anzahl der Features) bestimmen
    if featureType == "TimeSeries": # Features sind Zeitreihen
        dimInputLayer = sourceTrainFeatures[0].shape[-1]
    elif featureType == "Points" and dataTask == "Regression":  # Punkte, noch in Zeitreihen verpackt (für RUL-Plots)
        dimInputLayer = sourceTrainFeatures[0].shape[1]
    elif featureType == "Points" and dataTask == "Classification": # Features sind einzelne Punkte
        dimInputLayer = sourceTrainFeatures.shape[1]
    else:
        raise Exception("Unbekannter Feature Typ!")

    # Dimension des Output-Layers bestimmen
    if dataTask == "Regression": # Regressionsaufgabe
        dimOutputLayer = 1
    elif dataTask == "Classification": # Klassifikationsaufgabe
        dimOutputLayer = numClasses
    else:
        raise Exception("Unbekannte Data Task!")

    # Netz erzeugen

    if netType == "MLP":
        model = MLP_Net(dimInputLayer=dimInputLayer, dimOutputLayer=dimOutputLayer, hyperparameter=hyperparameter,
                        activationDense=activationDense, dataTask=dataTask, verbose=verbose)
    elif netType == "CNN":
        model = CNN_Net(dimInputLayer=dimInputLayer, dimOutputLayer=dimOutputLayer, hyperparameter=hyperparameter,
                        activationDense=activationDense, activationConv=activationConv, paddingConv=paddingConv,
                        paddingPool=paddingPool, dataTask=dataTask, verbose=verbose, windowSize=windowSize)
    elif netType == "LSTM":
        model = LSTM_Net(dimInputLayer=dimInputLayer, dimOutputLayer=dimOutputLayer, hyperparameter=hyperparameter,
                         activationDense=activationDense, activationRecOut=activationRecOut, activationRecInter=activationRecInter,
                         dataTask=dataTask, verbose=verbose, windowSize=windowSize)
    else:
        raise Exception("Unbekannter Netztyp!")

    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=hyperparameter["learnRate"]), loss=lossFunction,
                  weighted_metrics=[metric])  # Gewichte auch für die Metrik

    return model


def Train_Net(model, sourceTrainFeatures, sourceTrainClasslabels, sourceTrainWeighting, sourceCheckFeatures,
              sourceCheckClasslabels, sourceCheckWeighting, targetTrainFeatures, targetTrainClasslabels, targetTrainWeighting,
              targetCheckFeatures, targetCheckClasslabels, targetCheckWeighting, dataTask, netType, verbose, activateDocu,
              pathPlotLoss, pathCheckpoint, featureType, earlyStoppingYesNo, earlyStoppingEpochs, trainEpochs,
              initialTrainingData, weightedTraining, batchPercentageSize, dataMapping):
    """
    Stellt je nach Trainingsdaten (Source, Target oder beide) die Trainings- und Validierungsdaten samt Gewichten
    zusammen, berechnet die absolute Batch-Größe und trainiert mit `Train_Loop_Batch`.

    Parameter:
    - model (keras.Model): Zu trainierendes Modell.
    - sourceTrain*/sourceCheck*/targetTrain*/targetCheck* (numpy.ndarray): Eingabedaten.
    - dataTask, netType, featureType (str): Aufgaben-/Netz-/Feature-Charakteristik.
    - verbose, activateDocu (bool): Steuerung der Ausgaben/Plots.
    - pathPlotLoss, pathCheckpoint (str): Speicherpfade für Plots und Modellgewichte.
    - earlyStoppingYesNo (bool), earlyStoppingEpochs (int): Early-Stopping-Konfiguration.
    - trainEpochs (int): Maximale Epochenzahl.
    - initialTrainingData (str): "Source", "Target" oder "All".
    - weightedTraining (dict): Aktivierungsstruktur für gewichtetes Training.
    - batchPercentageSize (float): Batch-Größe als Anteil der Trainingsdaten.
    - dataMapping (dict): Beschreibungstexte für den Info-Text.

    Rückgabe:
    - tuple: (model, finalTrainEpochs, informationText).
    """

    if initialTrainingData == "Source":  # Training auf den Source Daten
        trainFeatures=sourceTrainFeatures   # Für das Training
        trainLabels=sourceTrainClasslabels
        checkFeatures=sourceCheckFeatures   # Für Early Stopping
        checkLabels=sourceCheckClasslabels
        if weightedTraining["activate"] == True:
            trainWeighting=sourceTrainWeighting
            checkWeighting=sourceCheckWeighting
            informationText = "TRAIN_NET Train gew " + dataMapping["sourceTrain"] + " - Test gew " + dataMapping["sourceCheck"] # Zur Doku und Speicherung
        else:
            trainWeighting = None
            checkWeighting = None
            informationText = "TRAIN_NET Train " + dataMapping["sourceTrain"] + " - Test " + dataMapping["sourceCheck"] # Zur Doku und Speicherung
    elif initialTrainingData == "Target": # Training auf den Target Daten
        trainFeatures=targetTrainFeatures
        trainLabels=targetTrainClasslabels
        trainWeighting=None
        checkFeatures=targetCheckFeatures
        checkLabels=targetCheckClasslabels
        checkWeighting=None
        informationText = "TRAIN_NET Train " + dataMapping["targetTrain"] + " - Test " + dataMapping["targetCheck"] # Zur Doku und Speicherung
    elif initialTrainingData == "All": # Training auf den Source und Target Daten
        trainFeatures= np.concatenate((sourceTrainFeatures, targetTrainFeatures))
        trainLabels= np.concatenate((sourceTrainClasslabels, targetTrainClasslabels))
        checkFeatures=targetCheckFeatures
        checkLabels=targetCheckClasslabels
        if weightedTraining["activate"] == True:
            trainWeighting= np.concatenate((sourceTrainWeighting, targetTrainWeighting))
            checkWeighting=None
            informationText = "TRAIN_NET Train gew " + dataMapping["sourceTrain"] + " + gew " + dataMapping["targetTrain"] + " - Test " + dataMapping["targetCheck"] # Zur Doku und Speicherung
        else:
            trainWeighting= None
            checkWeighting=None
            informationText = "TRAIN_NET Train " + dataMapping["sourceTrain"] + " + " + dataMapping["targetTrain"] + " - Test " + dataMapping["targetCheck"] # Zur Doku und Speicherung
    else:
        raise Exception("Unbekannter Initial Training Data Typ!")

    # Batch Size = Anteil x Anzahl Trainingsinstanzen
    if "MLP" in netType and dataTask == "Classification":  # eine Instanz je Zeitreihe
        totalInstances = len(trainFeatures)
    else:
        totalInstances = sum(arr.shape[0] for arr in trainFeatures)  # CNN/LSTM: eine Instanz je Sliding Window, MLP-Regression: je Zeitpunkt
    batchSize = math.ceil(batchPercentageSize * totalInstances)  # aufrunden (mindestens 1)

    model, ownHistory, finalTrainEpochs \
        = Train_Loop_Batch(model=model, trainFeatures=trainFeatures, trainLabels=trainLabels, trainWeighting=trainWeighting,
                          checkFeatures=checkFeatures, checkLabels=checkLabels, checkWeighting=checkWeighting,
                          batchSize=batchSize, trainEpochs=trainEpochs, earlyStoppingYesNo=earlyStoppingYesNo,
                          earlyStoppingEpochs=earlyStoppingEpochs, featureType=featureType, dataTask=dataTask,
                          informationText=informationText, pathPlotLoss=pathPlotLoss, pathCheckpoint=pathCheckpoint,
                          verbose=verbose, activateDocu=activateDocu)

    return model, finalTrainEpochs, informationText
