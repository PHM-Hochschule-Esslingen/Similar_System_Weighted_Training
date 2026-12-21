"""
Autor: Marcel Braig
Version: 5.0
Datum: 14.12.2026
Hilfsfunktionen für die Datenaufbereitung: Normalisierung, Train-/Val-/Test-Aufteilung in Source/Target,
Sliding-Window-Generierung, Berechnung von Ähnlichkeitsgewichten und Konvertierung zwischen Punkt- und
Zeitreihenformat.
"""

# Bibliotheken einladen

# Standard Bibliotheken
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib

matplotlib.use('Agg')  # nicht-interaktives Backend
import matplotlib.pyplot as plt
import warnings
import copy
from collections import Counter
from sklearn import preprocessing

# Eigene Bibliotheken
import sys
from py_plot import plot_histo
from Helper_Functions import retry_file_op


# Daten normalisieren
def normalize_data(signal, whatToDo, norm=None, verbose=False):
    """
    Normalisiert bzw. standardisiert ein Signal-Array oder berechnet die zugehörigen Transformationsparameter.

    Parameter:
    - signal (numpy.ndarray): Daten-Array, in dem Spalten Features und Zeilen Instanzen entsprechen.
    - whatToDo (str): Modus - "standPara"/"norm01Para"/"norm-11Para" zum Bestimmen der Parameter,
      "stand"/"norm01"/"norm-11" zum Anwenden, "Rstand"/"Rnorm01"/"Rnorm-11" zum Rücktransformieren.
    - norm (dict | None): Bei den Anwendungs- und Rücktransformations-Modi vorberechnete Parameter
      (z. B. {"mean":..., "std":...} oder {"minValues":..., "maxValues":...}).
    - verbose (bool): Wenn True, werden Histogramme und Statistiken nach der Normalisierung ausgegeben.

    Rückgabe:
    - (numpy.ndarray | dict): Bei Para-Modi das Parameter-Dictionary, sonst das transformierte Signal.
    """

    # Prüfen, ob alle Werte Gleitkommazahlen sind
    for element in np.nditer(signal):
        if not np.issubdtype(type(element.item()), np.floating):
            raise Exception("Daten sind keine Gleitkommazahlen, sinnvolles Rechnen für Normalisieren nicht möglich!")

    # Option 1: Bestimme Normalisierungs-/Standardisierungsparameter

    if whatToDo == "standPara" or whatToDo == "norm01Para" or whatToDo == "norm-11Para":

        norm = {}
        if whatToDo == "standPara": # Standardisierungsparameter
            norm["mean"] = np.mean(signal, axis=0)
            norm["std"] = np.sqrt(np.var(signal, axis=0))
            if np.any(np.asarray(norm["std"] == 0)):
                warnings.warn("Achtung, bei den bestimmten Normalisierungsparametern ist die Standardabweichung 0.")

        elif whatToDo == "norm01Para": # Normalisierungsparameter zwischen 0 und 1
            norm["maxValues"] = np.max(signal, axis=0)
            norm["minValues"] = np.min(signal, axis=0)
            if np.any(np.asarray(norm["maxValues"] == norm["minValues"])):
                warnings.warn("Achtung, bei den bestimmten Normalisierungsparametern sind Min und Max gleich.")

        elif whatToDo == "norm-11Para": # Normalisierungsparameter zwischen -1 und 1
            norm["maxValues"] = np.max(signal, axis=0)
            norm["minValues"] = np.min(signal, axis=0)
            if np.any(np.asarray(norm["maxValues"] == norm["minValues"])):
                warnings.warn("Achtung, bei den bestimmten Normalisierungsparametern sind Min und Max gleich.")

        return norm  

    # Option 2: (Re)Normalisiere bzw. (Re)standardisiere

    # Normalisiere bzw. standardisiere
    elif whatToDo == "stand" or whatToDo == "norm01" or whatToDo == "norm-11":

        signal = np.array(signal, copy=True)  # Kopie, damit das Original unverändert bleibt

        if whatToDo == "stand": # Standardisieren auf Normalverteilung
            zeroDev = (norm["std"] == 0)  # Standardabweichung 0 abfangen
            signal[:,~zeroDev] = (signal[:,~zeroDev] - norm["mean"][~zeroDev]) / norm["std"][~zeroDev]
            signal[:,zeroDev] = signal[:,zeroDev] * 0
            if isinstance(zeroDev, (list, tuple, set, np.ndarray)):
                if any(zeroDev):
                    # Indizes, an denen zeroDev True ist
                    indicesZero = np.where(zeroDev)[0]
                    warnings.warn(f"Achtung beim Standardisieren: Standardabweichung ist bei den Feature-Nummern {indicesZero} "
                                    "gleich 0. Weiße allen Einträgen den Wert 0 zu!")
            else:
                if zeroDev:
                    warnings.warn("Achtung, Standardabweichung ist beim Standardisieren = 0. "
                                  "Weiße allen Einträgen den Wert 0 zu!")

        elif whatToDo == "norm01": # Normalisieren zwischen 0 und 1
            zeroDev = norm["maxValues"] == norm["minValues"]  # Spannweite 0 abfangen
            signal[:,~zeroDev] = ((signal[:,~zeroDev] - norm["minValues"][~zeroDev])
                                  / ( norm["maxValues"][~zeroDev] - norm["minValues"][~zeroDev] ))
            signal[:,zeroDev] = signal[:,zeroDev] * 0
            if isinstance(zeroDev, (list, tuple, set, np.ndarray)):
                if any(zeroDev): warnings.warn("Achtung, Min und Max ist beim Normalisieren identisch. "
                                               "Weiße allen Einträgen den Wert 0 zu!")
            else:
                if zeroDev: warnings.warn("Achtung, Min und Max ist beim Normalisieren identisch. "
                                          "Weiße allen Einträgen den Wert 0 zu!")

        elif whatToDo == "norm-11": # Normalisieren zwischen -1 und 1
            zeroDev = norm["maxValues"] == norm["minValues"]  # Spannweite 0 abfangen
            signal[:,~zeroDev] = (( signal[:,~zeroDev] - (norm["minValues"][~zeroDev] + norm["maxValues"][~zeroDev])/2 )
                                  / ( (norm["maxValues"][~zeroDev] - norm["minValues"][~zeroDev] )/2 ))
            signal[:,zeroDev] = signal[:,zeroDev] * 0
            if isinstance(zeroDev, (list, tuple, set, np.ndarray)):
                if any(zeroDev): warnings.warn("Achtung, Min und Max ist beim Normalisieren identisch. "
                                               "Weiße allen Einträgen den Wert 0 zu!")
            else:
                if zeroDev: warnings.warn("Achtung, Min und Max ist beim Normalisieren identisch. "
                                          "Weiße allen Einträgen den Wert 0 zu!")

        if verbose==True:
            # Test Plot
            if signal.ndim == 1: # Nur eine Messgröße
                plt.figure()
                plt.hist(signal , bins=100)
                plt.title("Datenverteilung nach Normalisierung")
                print( "Mean: " + str(np.mean(signal, axis=0)) )
                print( "Var: " + str(np.var(signal, axis=0)) )
                print( "Max:" + str(np.max(signal, axis=0)) )
                print( "Min: " + str(np.min(signal, axis=0)) )
                print("---")
            else: # Mehr als eine Messgröße
                for i in range(signal.shape[1]): # Für jede Messgröße
                    plt.figure()
                    plt.hist(signal[:,i] , bins=100)
                    plt.title("Datenverteilung nach Normalisierung")
                    print( "Mean: " + str(np.mean(signal[:,i], axis=0)) )
                    print( "Var: " + str(np.var(signal[:,i], axis=0)) )
                    print( "Max:" + str(np.max(signal[:,i], axis=0)) )
                    print( "Min: " + str(np.min(signal[:,i], axis=0)) )
                print("---")

    # Rücktransformation
    elif whatToDo == "Rstand" or whatToDo == "Rnorm01" or whatToDo == "Rnorm-11":     

        if whatToDo == "Rstand":  # Rücktransformation der Standardisierung
            signal = signal * norm["std"] + norm["mean"]
        elif whatToDo == "Rnorm01":  # Rücktransformation von [0, 1]
            signal = signal * ( norm["maxValues"] - norm["minValues"] ) + norm["minValues"]
        elif whatToDo == "Rnorm-11":  # Rücktransformation von [-1, 1]
            signal = signal * ( (norm["maxValues"] - norm["minValues"])/2 ) + (norm["minValues"] + norm["maxValues"])/2   

    else:
        raise Exception("Unbekanntes ToDo")

    return signal


# Aufteilung in Source/Target und Train/Val/Test (Features, Klassen- und Domänenlabels)
def devide_data_and_substitute_labels(features, labels, domains, optCond, nameOfTargetDataset, sourceTestSize,
                                      targetTestSize, sourceValSize, targetValSize, task, featureType, path, fairSplitFaults,
                                      fairSplitOperationCond, howManyExcludedOperCondTargetTrainVal, usedTargetTrainingDataPart,
                                      sourceTargetSeeds, names): # "names" Für Doku der Aufteilung
    """
    Teilt die Features, Klassen- und Domänenlabel in Source-/Target-Anteile mit Train-/Val-/Test-Aufteilung auf.

    Parameter:
    - features (numpy.ndarray): Feature-Array (Punkte oder Zeitreihen).
    - labels (numpy.ndarray): Klassenlabels oder RUL-Werte.
    - domains (numpy.ndarray): Domänen-/Systemtyp-Labels jeder Messung.
    - optCond (numpy.ndarray): Betriebsbedingungs-Labels jeder Messung.
    - nameOfTargetDataset (str): Name der Target-Domäne (z. B. "Blende7", "NU204_E_original_rot").
    - sourceTestSize, targetTestSize (float): Anteil der Source-/Target-Daten für die Tests (in [0,1]).
    - sourceValSize, targetValSize (float): Anteil der Source-/Target-Daten für die Validierung.
    - task (str): "Classification" oder "Regression".
    - featureType (str): "Points" oder "TimeSeries".
    - path (str): Pfad-Präfix zum Ablegen der Verteilungsplots und der Split-Doku.
    - fairSplitFaults (bool): Stratifizierung zusätzlich nach Fehlerart.
    - fairSplitOperationCond (bool): Stratifizierung zusätzlich nach Betriebsbedingung.
    - howManyExcludedOperCondTargetTrainVal (int | None): Anzahl Betriebsbedingungen, die aus
      Target-Trainings-/Validierungsdaten ausgeschlossen werden sollen.
    - usedTargetTrainingDataPart (float): Anteil der verfügbaren Target-Trainingsdaten, der genutzt wird.
    - sourceTargetSeeds (dict): {"sourceSeed": int, "targetSeed": int} für Reproduzierbarkeit.
    - names (numpy.ndarray): Messreihennamen, die in die Split-Doku geschrieben werden.

    Rückgabe:
    - tuple: Source-/Target-Train/Test/Val-Features, -Klassenlabels,
      -Domänenlabels, den jeweiligen Indexen sowie dem LabelEncoder `le` (oder None bei Regression).
    """


    # String-Klassenlabels in Zahlen umwandeln (alphabetisch)
    if task == "Classification":
        le = preprocessing.LabelEncoder()
        le.fit(labels)
        labels = le.transform(labels)

    # Indexe für Unterteilung in Source/Target jeweils Train-, Test- und Val-Daten generieren

    # Stratifizierung der Aufteilung
    if task == "Regression":  # Regression: Stratifizierung nach Domäne
        stratifyValues = domains
    elif task == "Classification":  # Klassifikation: Stratifizierung nach Domäne, optional Fehlerart und Betriebsbedingung
        stratifyValues = domains # Lagertypen
        if fairSplitFaults == True: # Fehlerarten
            stratifyValues = stratifyValues + "_fault" + labels.astype(str)
        if fairSplitOperationCond == True: # Betriebsbedingungen
            stratifyValues = stratifyValues + "_oCond" + optCond
    else:
        raise Exception("Falsche Task ausgewählt")

    (sourceTrainIdx, sourceTestIdx, sourceValIdx,
    targetTrainIdx, targetTestIdx, targetValIdx) \
        = get_source_target_train_test_val_idx(domains=domains, nameOfTargetDataset=nameOfTargetDataset, sourceTestSize=sourceTestSize,
                                               targetTestSize=targetTestSize, sourceValSize=sourceValSize, targetValSize=targetValSize,
                                               usedTargetTrainingDataPart=usedTargetTrainingDataPart, sourceTargetSeeds=sourceTargetSeeds,
                                               stratifyValues=stratifyValues)

     # Optional: Betriebsbedingungen aus den Target-Train/Val-Daten ausschließen
    if task == "Classification" and (howManyExcludedOperCondTargetTrainVal is not None):
        print("Achtung: Es werden gezielt in den Trainings- und Validierungsdaten im Target Bereich Betriebsbedingungen entfernt. D.h. das " +
              "Verhältnis zwischen Train/Val/Test stimmt nicht mehr mit dem vorgegebenen überein, da nun weniger Trainingsdaten! Zudem kann es " +
              "vorkommen, dass wenn die betriebsbedingungsUNabhängige Einteilung aktiviert ist, Fehlertypen in den Target Trainings- und Validierungsdaten " +
              "fehlen (denn dann kann es z. B. sein, dass ein Fehlertyp nur in der entfernten Betriebsbedingung existiert). Daher am besten dazu die " +
              "fehler- und betriebsbedingungsABhängige Einteilung aktivieren!")

        uniqueOptCond = list(set(optCond))  # vorhandene Betriebsbedingungen

        combinedSeed = sourceTargetSeeds["sourceSeed"] ^ sourceTargetSeeds["targetSeed"]  # XOR der beiden Seeds

        removalRng = np.random.RandomState( combinedSeed )

        selOptCond = removalRng.choice(uniqueOptCond, size=howManyExcludedOperCondTargetTrainVal, replace=False)
        excludeIndexes = [i for i, element in enumerate(optCond) if element in selOptCond] # Indexe, die diese Betriebsbedingungen haben
        targetTrainIdx = [item for item in targetTrainIdx if item not in excludeIndexes]
        targetValIdx = [item for item in targetValIdx if item not in excludeIndexes] # Entfernen der excludeIndexes aus targetValIdx


    if featureType == "Points" and task == "Classification":  # Features liegen bereits als Punkte vor
        sourceTrainFeatures = features[sourceTrainIdx, :]
        sourceTestFeatures = features[sourceTestIdx, :]
        sourceValFeatures = features[sourceValIdx, :]
        targetTrainFeatures = features[targetTrainIdx, :]
        targetTestFeatures = features[targetTestIdx, :]
        targetValFeatures = features[targetValIdx, :]
    else:  # sonst Aufteilung auf Zeitreihenebene
        sourceTrainFeatures = features[sourceTrainIdx]
        sourceTestFeatures = features[sourceTestIdx]
        sourceValFeatures = features[sourceValIdx]
        targetTrainFeatures = features[targetTrainIdx]
        targetTestFeatures = features[targetTestIdx]
        targetValFeatures = features[targetValIdx]


    # Aufteilung der Klassenlabels in Source/Target jeweils Train- und Test-Daten
    sourceTrainClasslabels = labels[sourceTrainIdx]
    sourceTestClasslabels = labels[sourceTestIdx]
    sourceValClasslabels = labels[sourceValIdx]
    targetTrainClasslabels = labels[targetTrainIdx]
    targetTestClasslabels = labels[targetTestIdx] 
    targetValClasslabels = labels[targetValIdx] 

    # Zuweisen der Domänen-Labels
    sourceTrainDomainlabels = np.ones(sourceTrainClasslabels.shape, dtype = int) # Wenn Source-Data, dann Label = 1
    sourceTestDomainlabels = np.ones(sourceTestClasslabels.shape, dtype = int)
    sourceValDomainlabels = np.ones(sourceValClasslabels.shape, dtype = int)
    targetTrainDomainlabels = np.zeros(targetTrainClasslabels.shape, dtype = int) # Wenn Target-Data, dann Label = 0
    targetTestDomainlabels = np.zeros(targetTestClasslabels.shape, dtype = int)
    targetValDomainlabels = np.zeros(targetValClasslabels.shape, dtype = int)

    # Plotten der Datenverteilungen
    plot_histo(stratifyValues[sourceTrainIdx], "Sourceverteilung Train")
    plt.tight_layout()
    retry_file_op(plt.savefig, path + 'SourceTrain.pdf')
    plot_histo(stratifyValues[sourceTestIdx], "Sourceverteilung Test")
    plt.tight_layout()
    retry_file_op(plt.savefig, path + 'SourceTest.pdf')
    plot_histo(stratifyValues[sourceValIdx], "Sourceverteilung Val")
    plt.tight_layout()
    retry_file_op(plt.savefig, path + 'SourceVal.pdf')
    plot_histo(stratifyValues[targetTrainIdx], "Targetverteilung Train")
    plt.tight_layout()
    retry_file_op(plt.savefig, path + 'TargetTrain.pdf')
    plot_histo(stratifyValues[targetTestIdx], "Targetverteilung Test")
    plt.tight_layout()
    retry_file_op(plt.savefig, path + 'TargetTest.pdf')
    plot_histo(stratifyValues[targetValIdx], "Targetverteilung Val")
    plt.tight_layout()
    retry_file_op(plt.savefig, path + 'TargetVal.pdf')
    plt.close('all')

    # Abspeichern der Datenaufteilung in .txt-Datei (zur Doku)
    sourceTrainNames = names[sourceTrainIdx]
    sourceTrainDomain = domains[sourceTrainIdx]
    sourceTestNames = names[sourceTestIdx]
    sourceTestDomain = domains[sourceTestIdx]
    sourceValNames = names[sourceValIdx]
    sourceValDomain = domains[sourceValIdx]
    targetTrainNames = names[targetTrainIdx]
    targetTrainDomain = domains[targetTrainIdx]
    targetTestNames = names[targetTestIdx]
    targetTestDomain = domains[targetTestIdx]
    targetValNames = names[targetValIdx]
    targetValDomain = domains[targetValIdx]

    with retry_file_op(open, path + 'SplitNames.txt', "w") as f:
        f.write("SourceTrain:\n")
        for name, domain, idx in zip(sourceTrainNames, sourceTrainDomain, sourceTrainIdx):
            f.write(f"{name}\t({domain})\tIdx:{idx}\n")
        f.write("\nSourceTest:\n")
        for name, domain, idx in zip(sourceTestNames, sourceTestDomain, sourceTestIdx):
            f.write(f"{name}\t({domain})\tIdx:{idx}\n")
        f.write("\nSourceVal:\n")
        for name, domain, idx in zip(sourceValNames, sourceValDomain, sourceValIdx):
            f.write(f"{name}\t({domain})\tIdx:{idx}\n")
        f.write("\nTargetTrain:\n")
        for name, domain, idx in zip(targetTrainNames, targetTrainDomain, targetTrainIdx):
            f.write(f"{name}\t({domain})\tIdx:{idx}\n")
        f.write("\nTargetTest:\n")
        for name, domain, idx in zip(targetTestNames, targetTestDomain, targetTestIdx):
            f.write(f"{name}\t({domain})\tIdx:{idx}\n")
        f.write("\nTargetVal:\n")
        for name, domain, idx in zip(targetValNames, targetValDomain, targetValIdx):
            f.write(f"{name}\t({domain})\tIdx:{idx}\n")


    return sourceTrainFeatures, sourceTestFeatures, sourceValFeatures, sourceTrainClasslabels, sourceTestClasslabels, \
        sourceValClasslabels, sourceTrainDomainlabels, sourceTestDomainlabels, sourceValDomainlabels,\
        targetTrainFeatures, targetTestFeatures, targetValFeatures, targetTrainClasslabels, targetTestClasslabels, \
        targetValClasslabels, targetTrainDomainlabels, targetTestDomainlabels, targetValDomainlabels, sourceTrainIdx, \
        targetTrainIdx, sourceTestIdx, targetTestIdx, sourceValIdx, targetValIdx, le if 'le' in locals() else None


# Aufteilung in Source und Target Daten mit Unterteilung in jeweils Train und Test (mittels Indexe)
def get_source_target_train_test_val_idx(domains, nameOfTargetDataset, sourceTestSize, targetTestSize, sourceValSize,
                                         targetValSize, usedTargetTrainingDataPart, sourceTargetSeeds, stratifyValues=None):
    """
    Bestimmt die Indizes für die Aufteilung der Daten in Source-/Target-Bereiche und jeweils Train-, Test- und Val-
    Datenmengen.

    Parameter:
    - domains (numpy.ndarray): Domänenlabels je Messung.
    - nameOfTargetDataset (str): Name der Target-Domäne.
    - sourceTestSize, targetTestSize, sourceValSize, targetValSize (float): Anteile der jeweiligen
      Daten-Untermengen.
    - usedTargetTrainingDataPart (float): Anteil der verfügbaren Target-Trainings- und Validierungsdaten.
    - sourceTargetSeeds (dict): Seeds für reproduzierbare Aufteilungen.
    - stratifyValues (numpy.ndarray | None): Werte, nach denen stratifiziert werden soll (z. B.
      Domäne + Fehlerart).

    Rückgabe:
    - tuple[list[int], ...]: (sourceTrainIdx, sourceTestIdx, sourceValIdx, targetTrainIdx, targetTestIdx,
      targetValIdx).
    """

    # Teile auf in Source und Target anhand Targetnamen
    sourceIdx = [i for i, x in enumerate(domains != nameOfTargetDataset) if x]
    targetIdx = [i for i, x in enumerate(domains == nameOfTargetDataset) if x]
    sourceStratifyValues = stratifyValues[sourceIdx]  # Stratifizierung
    targetStratifyValues = stratifyValues[targetIdx]

    # Aufteilung in Training, Test und Validation jeweils für Source und Target Daten

    # Source: Berechne Anzahl Instanzen für jede Menge
    nTotal = len(sourceIdx)
    nVal = int(sourceValSize * nTotal) # rundet ab zum nächsten Int
    nTest = int(sourceTestSize * nTotal)
    nTrain = nTotal - nVal - nTest
    sourceTrainIdx, sourceTestIdx = train_test_split(sourceIdx, test_size=nTest, stratify=sourceStratifyValues, random_state=sourceTargetSeeds["sourceSeed"])
    sourceTrainStratifyValues = stratifyValues[sourceTrainIdx]
    sourceTrainIdx, sourceValIdx = train_test_split(sourceTrainIdx, train_size=nTrain, stratify=sourceTrainStratifyValues, random_state=sourceTargetSeeds["sourceSeed"])

    # Target: Berechne Anzahl Instanzen für jede Menge
    nTotal = len(targetIdx)
    nVal = int(targetValSize * nTotal) # rundet ab zum nächsten Int
    nTest = int(targetTestSize * nTotal)
    nTrain = nTotal - nVal - nTest
    if nVal<1 or nTest<1 or nTrain<1:
        raise Exception(f"Zu wenig verfügbare Daten für gewählte Datenaufteilung. Anzahl Val-Daten: {nVal}, "
                        f"Anzahl Test-Daten: {nTest}, Anzahl Train-Daten: {nTrain}.")
    targetTrainIdx, targetTestIdx = train_test_split(targetIdx, test_size=nTest, stratify=targetStratifyValues, random_state=sourceTargetSeeds["targetSeed"])

    # Künstliche Reduzierung der verfügbaren Target-Trainingsdaten/Validierungsdaten
    nTrainSel = int(nTrain * usedTargetTrainingDataPart) # rundet ab zum nächsten Int
    nValSel = int(nVal * usedTargetTrainingDataPart)
    if nValSel<1 or nTrainSel<1:
        raise Exception("Zu wenig verfügbare Daten für gewählte künstliche Reduzierung der Target Val und Train Datenmenge: "
                        f"Anzahl red. Val-Daten: {nValSel}, Anzahl red. Train-Daten: {nTrainSel}.")

    if usedTargetTrainingDataPart < 1:
        targetTrainStratifyValues = stratifyValues[targetTrainIdx]
        # Wenn keine Stratifizierung möglich ist, manuelle Auswahl
        satPos = can_stratify_split(testSize=nTrainSel + nValSel, y=targetTrainStratifyValues)
        if satPos:
            _, targetTrainIdx = train_test_split(targetTrainIdx, test_size=(nTrainSel + nValSel), stratify=targetTrainStratifyValues, random_state=sourceTargetSeeds["targetSeed"])
        else:
            print("Warnung: 'stratify' um Daten auszusortieren nicht anwendbar. Nutze manuelle Aufteilung bei Aussortierung, "
                  "wobei Wert darauf gelegt wird, dass in dem zu behaltenden Teil möglichst alle stratifyValues gleich verteilt vorkommen.")
            targetTrainIdx = train_test_split_try_best(y=targetTrainIdx, nSamples=(nTrainSel + nValSel), stratify=targetTrainStratifyValues, randomState=sourceTargetSeeds["targetSeed"])

    # Train/Val-Aufteilung, wenn möglich stratifiziert
    targetTrainStratifyValues = stratifyValues[targetTrainIdx]
    satPos = can_stratify_split(testSize=nTrainSel, y=targetTrainStratifyValues)
    if satPos:
        targetTrainIdx, targetValIdx = train_test_split(targetTrainIdx, train_size=nTrainSel, stratify=targetTrainStratifyValues, random_state=sourceTargetSeeds["targetSeed"])
    else:
        print("Warnung: 'stratify' um Daten in Train und Val zu unterteilen nicht anwendbar. Nutze zufällige Aufteilung.")
        targetTrainIdx, targetValIdx = train_test_split(targetTrainIdx, train_size=nTrainSel, random_state=sourceTargetSeeds["targetSeed"])


    return sourceTrainIdx, sourceTestIdx, sourceValIdx, targetTrainIdx, targetTestIdx, targetValIdx


def can_stratify_split(testSize, y=None):
    """
    Prüft, ob für ein gegebenes Label-Array `y` und eine vorgegebene Testgröße eine stratifizierte Aufteilung mit
    `train_test_split` möglich ist (mindestens 2 Beispiele pro Klasse, ausreichende Train-/Test-Mengen, ...).

    Parameter:
    - testSize (float | int): Anteil (float in (0,1)) oder absolute Anzahl (int) der Testbeispiele.
    - y (array-like | None): Zielbezeichnungen für die Stratifizierung. None = keine Stratifizierung
      angefordert.

    Rückgabe:
    - (bool): True, wenn eine stratifizierte Aufteilung möglich ist, sonst False.
    """

    if y is None:
        return True  # keine Stratifizierung angefordert

    y = np.asarray(y)
    nSamples = len(y)

    # (A) Es müssen mindestens 2 Proben vorhanden sein, um eine Aufteilung durchzuführen.
    if nSamples < 2:
        return False

    # Bestimme test_count aus testSize
    if isinstance(testSize, float):
        if 0 < testSize < 1:
            testCount = int(np.ceil(testSize * nSamples))  # Prozent
        else:
            testCount = int(testSize)  # absolute Anzahl
    elif isinstance(testSize, int):
        testCount = testSize
    else:
        raise ValueError("`testSize` must be float or int.")

    trainCount = nSamples - testCount

    # (B) Sicherstellen, dass sowohl der Trainings- als auch der Testsatz mindestens 1 Beispiel enthalten.
    if trainCount <= 0 or testCount <= 0:
        return False

    classCounts = Counter(y)

    # (C) Jede Klasse muss mindestens zwei Beispiele enthalten (eines für das Training, eines für den Test).
    if min(classCounts.values()) < 2:
        return False

    # (D) Die Anzahl der einzigartigen Klassen darf die Anzahl der Beispiele in der kleineren Teilmenge
    # (Trainings- oder Testmenge) nicht überschreiten.
    if len(classCounts) > min(trainCount, testCount):
        return False

    # Alle Prüfungen bestanden – stratifizierte Aufteilung ist möglich
    return True


def train_test_split_try_best(y, nSamples, stratify, randomState):
    """
    Manuelle Round-Robin-Auswahl von `nSamples` Indizes aus `y`, sodass möglichst alle in `stratify` vorkommenden
    Klassen gleichmäßig vertreten sind.

    Parameter:
    - y (array-like): Pool an Indizes/Beispielen, aus dem ausgewählt werden soll.
    - nSamples (int): Gewünschte Anzahl ausgewählter Beispiele.
    - stratify (array-like): Klassenlabels zu jedem Element in `y` (gleiche Länge).
    - randomState (int): Seed für die zufällige Vermischung der Eingabe.

    Rückgabe:
    - (numpy.ndarray): Array mit den ausgewählten Indizes (Länge ≤ nSamples).
    """

    y = np.array(y)
    stratify = np.array(stratify)

    # Zufällig neu anordnen
    rng = np.random.RandomState(randomState)
    perm = rng.permutation(len(y))  # Erstellen einer Permutation von Indizes
    y = y[perm] # Wende die Permutation auf beide Arrays an
    stratify = stratify[perm]

    # Klassen in der Reihenfolge ihres ersten Auftretens
    uniqueClasses, indices = np.unique(stratify, return_index=True)
    uniqueClasses =uniqueClasses[np.argsort(indices)]

    classToIndices = {cls: y[stratify == cls].tolist() for cls in uniqueClasses} # Indizes pro Klasse abrufen

    ySel = []
    done = False

    while not done:
        done = True
        for cls in uniqueClasses:
            if len(classToIndices[cls]) > 0 and len(ySel) < nSamples:
                ySel.append(classToIndices[cls].pop(0))
                done = False
            if len(ySel) == nSamples:
                break

    return np.array(ySel)


# Zeitreihen in Punkte für das MLP auflösen und mischen (Gewichte nach Länge angepasst)
def transform_timeseries_to_points_for_mlp(features, labels=None, domainLabels=None, weights=None, verbose=True):
    """
    Wandelt zeitreihenartige Features in einzelne Punkte für ein MLP um, indem alle Zeitreihen konkateniert und
    gemischt werden.

    Parameter:
    - features (numpy.ndarray): Array von Zeitreihen (eine Zeitreihe pro Eintrag).
    - labels (numpy.ndarray | None): RUL-/Klassenlabels pro Zeitpunkt; entfällt, wenn nicht benötigt.
    - domainLabels (numpy.ndarray | None): Domänenlabel pro Zeitreihe (wird auf jeden Punkt ausgedehnt).
    - weights (numpy.ndarray | None): Trainingsgewichte pro Zeitreihe (werden auf jeden Punkt ausgedehnt).
    - verbose (bool): Wenn True, werden Start-/Endausgaben getätigt.

    Rückgabe:
    - tuple: Je nach übergebenen Argumenten unterschiedlich (featureArray, [labelArray,] [domainArray,]
      weightsArray).
    """

    if verbose == True:
        print("Starte Auflösung der Zeitreihen zu normalen Punktdaten für MLP!")

    # Zusammenfügen aller einzelnen Arrays zu einem großen Array
    featureArray = np.concatenate((features))

    if labels is not None: # (Labels optional)
        labelArray = np.concatenate((labels))

    if domainLabels is not None: # (Domänenlabels optional)
        domainArray = multiply_one_value_by_series(featureArray=features, value=domainLabels)

    # Gewichte auf jeden Messpunkt ausdehnen
    weightsArray = multiply_one_value_by_series(featureArray=features, value=weights)


    # Shuffeln der Trainingsdaten
    shuffle = np.random.permutation(featureArray.shape[0])
    featureArray = featureArray[shuffle]
    if labels is not None: # (Labels optional)
        labelArray = labelArray[shuffle]
    if domainLabels is not None: # (Domänenlabels optional)
        domainArray = domainArray[shuffle]
    if weights is not None: # Gewichte für gewichtetes Training
        weightsArray = weightsArray[shuffle]

    if verbose == True:
        print("Ende Auflösung der Zeitreihen zu normalen Punktdaten für MLP!")

    if domainLabels is not None and labels is not None: 
        return featureArray, labelArray, domainArray, weightsArray
    elif labels is not None:
        return featureArray, labelArray, weightsArray
    elif domainLabels is not None:
        return featureArray, domainArray, weightsArray
    else:
        raise Exception("Unberücksichtigter Fall")


# Bereite die Ähnlichkeitsdistanzmatrix so auf, dass man Gewichte für das gewichtete Training erhält
def get_weighting(distanceSimMat, namePyDaten, sourceTrainIdx, targetTrainIdx, sourceTestIdx, targetTestIdx, sourceValIdx,
                  targetValIdx, parameter, targetDomain, testData):
    """
    Berechnet aus einer Ähnlichkeitsdistanzmatrix Trainingsgewichte für jede Messreihe, abhängig von deren
    mittlerer Distanz zu den Train-/Val-Target-Messreihen.

    Parameter:
    - distanceSimMat (dict): Distanzmatrix mit Schlüsseln "nameDomains" und "valuesSeparateByMeasures".
    - namePyDaten (numpy.ndarray): Messreihennamen aller in den Daten enthaltenen Messungen.
    - sourceTrainIdx, targetTrainIdx, sourceTestIdx, targetTestIdx, sourceValIdx, targetValIdx
      (list[int]): Indizes der jeweiligen Datenuntermengen.
    - parameter (dict): {"method": "linear"|"ratio"} und ggf. weitere Felder zur Steuerung.
    - targetDomain (str): Name der Target-Domäne.
    - testData (bool): Wenn True, wird auf den vollständigen Konsistenzcheck zwischen Daten und
      Distanzmatrix verzichtet (für reduzierte Testdurchläufe).

    Rückgabe:
    - tuple[numpy.ndarray, ...]: (sourceTrainWeighting, targetTrainWeighting, sourceTestWeighting,
      targetTestWeighting, sourceValWeighting, targetValWeighting).
    """

    # Erwartet Distanzmatrizen, keine Ähnlichkeitswerte

    # Prüfen, ob alle Messreihen der Daten in der Distanzmatrix vorkommen
    if not all(item in distanceSimMat["nameDomains"] for item in namePyDaten):
        raise Exception("Messreihen in den Daten fehlen in der Ähnlichkeitsdistanzmatrix")

    # Die Distanzmatrix muss aus genau diesen Daten bestimmt sein (außer im Testmodus)
    if testData == False:
        if not all(item in namePyDaten for item in distanceSimMat["nameDomains"][:,0]):
            raise Exception("In der Ähnlichkeitsdistanzmatrix kommen Messreihen vor, die nicht in den Daten vorkommen")

    # Mittlere Distanz jeder Messreihe zu den Target-Train/Val-Messreihen
    targetNamesTV = namePyDaten[targetTrainIdx + targetValIdx]
    targetColls = np.isin(distanceSimMat["nameDomains"][:,0] , targetNamesTV)
    distanceToTargetDomain = dict()
    for iterMeasures in range(distanceSimMat["nameDomains"].shape[0]):
        distanceToTargetDomain[ distanceSimMat["nameDomains"][iterMeasures, 0] ] \
            = np.mean(distanceSimMat["valuesSeparateByMeasures"][iterMeasures, targetColls])

    # Wandle Distanzwerte zu Gewichten für Training um

    weightsTraining = copy.copy(distanceToTargetDomain)
    # Entferne Messreihen, die in der Distanzmatrix, aber nicht in den Daten vorkommen
    for key in list(weightsTraining.keys()):
        if key not in namePyDaten:
            del weightsTraining[key]


    if parameter["method"] == "linear":  # linear: ähnlichste Source-Reihe 1, unähnlichste 0

        # Weise allen Target Messreihen das Gewicht 1 zu
        targetNames = [item[0] for item in distanceSimMat["nameDomains"] if item[1] == targetDomain]
        targetNames = [key for key in targetNames if key in weightsTraining] # Namen der Zeitreihen in weightsTraining

        for key in weightsTraining:
            if key in targetNames: # Wenn zur Target-Domäne gehört
                weightsTraining[key] = 1

        # Weise allen Source Messreihen Gewichte von 1 bis 0 zu

        # Nur Source-Messreihen
        filteredData = {k: v for k, v in weightsTraining.items() if k not in targetNames}

        # Sortiere das gefilterte Wörterbuch nach Werten (größte Distanz zuerst)
        sortedFilteredData = sorted(filteredData.items(), key=lambda item: item[1], reverse=True)

        # Weise den sortierten Elementen Indizes zu (größte Distanz erhält kleinsten Index, nämlich 0)
        indexedData = {key: index for index, (key, value) in enumerate(sortedFilteredData)}

        # Finde den größten Indexwert
        maxIndex = max(indexedData.values())

        # Index / größter Index -> Gewichte von 0 bis 1
        normalizedIndexedData = {key: index / maxIndex for key, index in indexedData.items()}

        # Aktualisiere das ursprüngliche Dictionary mit den normalisierten Indexwerten
        for key in normalizedIndexedData:
            weightsTraining[key] = normalizedIndexedData[key]

    elif parameter["method"] == "ratio":  # ratio: Gewicht relativ zur mittleren Ähnlichkeit innerhalb der Target-Domäne

        # Maximum abziehen (ohne Target-Testreihen)

        targetNamesTest = namePyDaten[targetTestIdx] # Namen der Target-Testreihen
        filteredData = {k: v for k, v in weightsTraining.items() if k not in targetNamesTest}

        subValue = max(filteredData.values()) + 1e-5
        weightsTraining = {key: value - subValue for key, value in weightsTraining.items()} # Subtrahiere von jedem Eintrag den Maximalwert

        # Nur Target-Train/Val-Messreihen
        filteredData = {k: v for k, v in weightsTraining.items() if k in targetNamesTV}

        # Mittlere Distanz der Target-Train/Val-Messreihen
        meanTargetSim = np.mean(list(filteredData.values()))

        # Teile alle Ähnlichkeiten durch diese mittlere Ähnlichkeit
        weightsTraining = {key: index / meanTargetSim for key, index in weightsTraining.items()}

        # Negative Gewichte auf 0 setzen
        for key, value in list(weightsTraining.items()):
            if value < 0:
                warnings.warn(f"Achtung, negatives Gewicht erkannt: {key} = {value}. Setze es auf 0. Target Domäne ist {targetDomain}")
                weightsTraining[key] = 0.0  # Setze auf 0

    else:

        raise Exception("Unbekannte Methode zur Wahl der Trainingsgewichte!")

    # Untergrenze 1e-6
    min_weight = 1e-6
    for key in weightsTraining:
        if weightsTraining[key] < min_weight:
            weightsTraining[key] = min_weight
            warnings.warn("Achtung, Gewicht ist sehr nahe bei Null, setze es auf 1e-6 um Probleme bei gewichtetem Training in Keras zu verhindern")


    # Gewichte den Aufteilungen über die Namen zuordnen
    sourceTrainNames = namePyDaten[sourceTrainIdx]
    targetTrainNames = namePyDaten[targetTrainIdx]
    sourceTestNames = namePyDaten[sourceTestIdx]
    targetTestNames = namePyDaten[targetTestIdx]
    sourceValNames = namePyDaten[sourceValIdx]
    targetValNames = namePyDaten[targetValIdx]

    sourceTrainWeighting = []
    targetTrainWeighting = []
    sourceTestWeighting = []
    targetTestWeighting = []
    sourceValWeighting = []
    targetValWeighting = []

    for measName in sourceTrainNames:
        sourceTrainWeighting.append(weightsTraining[measName])

    for measName in targetTrainNames:
        targetTrainWeighting.append(weightsTraining[measName])

    for measName in sourceTestNames:
        sourceTestWeighting.append(weightsTraining[measName])

    for measName in targetTestNames:
        targetTestWeighting.append(weightsTraining[measName])

    for measName in sourceValNames:
        sourceValWeighting.append(weightsTraining[measName])

    for measName in targetValNames:
        targetValWeighting.append(weightsTraining[measName])

    return np.array(sourceTrainWeighting), np.array(targetTrainWeighting), np.array(sourceTestWeighting), \
        np.array(targetTestWeighting), np.array(sourceValWeighting), np.array(targetValWeighting)


def get_density_ratio_weighting(features, sourceTrainIdx, targetTrainIdx, sourceTestIdx, targetTestIdx, sourceValIdx,
                                targetValIdx, randomSeed=None):
    """
    Baseline-Gewichtung über einen probabilistischen Domänenklassifikator (Importance Weighting über das
    Dichteverhältnis p_T(x)/p_S(x)).

    Parameter:
    - features (numpy.ndarray[object]): Feature-Array je Zeitreihe (1D: ein Punkt, 2D: Zeitpunkte × Merkmale).
    - sourceTrainIdx, targetTrainIdx, sourceTestIdx, targetTestIdx, sourceValIdx, targetValIdx (list[int]):
      Indizes der Datenuntermengen.
    - randomSeed (int | None): Seed für den Klassifikator.

    Rückgabe:
    - tuple[numpy.ndarray, ...]: (sourceTrainWeighting, targetTrainWeighting, sourceTestWeighting,
      targetTestWeighting, sourceValWeighting, targetValWeighting).
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    def to_samples(idxList):
        X, g = [], []
        for k, i in enumerate(idxList):
            arr = np.asarray(features[i], dtype=float)
            arr = arr.reshape(1, -1) if arr.ndim == 1 else arr.reshape(arr.shape[0], -1)
            X.append(arr)
            g.append(np.full(arr.shape[0], k))
        return np.vstack(X), np.concatenate(g)

    srcFit = list(sourceTrainIdx) + list(sourceValIdx)
    tgtFit = list(targetTrainIdx) + list(targetValIdx)
    Xs, gs = to_samples(srcFit)
    Xt, gt = to_samples(tgtFit)
    # Probengewichte: jede Zeitreihe zählt gleich, jede Domäne in Summe gleich (Prior 0,5/0,5)
    sws = 1.0 / np.bincount(gs)[gs]; sws = sws / sws.sum()
    swt = 1.0 / np.bincount(gt)[gt]; swt = swt / swt.sum()
    X = np.vstack((Xs, Xt))
    y = np.concatenate((np.zeros(len(Xs)), np.ones(len(Xt))))
    sw = np.concatenate((sws, swt)) * len(X) / 2.0

    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(C=1.0, max_iter=5000, random_state=randomSeed)
    clf.fit(scaler.transform(X), y, sample_weight=sw)

    def series_weights(idxList):
        w = []
        for i in idxList:
            arr = np.asarray(features[i], dtype=float)
            arr = arr.reshape(1, -1) if arr.ndim == 1 else arr.reshape(arr.shape[0], -1)
            p = np.clip(clf.predict_proba(scaler.transform(arr))[:, 1], 1e-6, 1 - 1e-6)
            w.append(np.mean(p / (1 - p)))
        return np.array(w, dtype=float)

    subsets = [sourceTrainIdx, targetTrainIdx, sourceTestIdx, targetTestIdx, sourceValIdx, targetValIdx]
    weights = [series_weights(list(s)) for s in subsets]
    normTarget = np.mean(np.concatenate((weights[1], weights[5]))) # Mittel über Target-Train/Val-Reihen
    weights = [np.maximum(w / normTarget, 1e-6) for w in weights]
    return tuple(weights)


# Gesamt-Downsampling-Faktor der Conv- und Pooling-Schichten
def determine_convolution_downsampling_factor(net):
    """
    Bestimmt den Gesamt-Downsampling-Faktor eines Keras-Netzes anhand seiner Conv1D- und Pooling-Schichten.

    Parameter:
    - net (keras.Model): Zu analysierendes Modell.

    Rückgabe:
    - downsampFactor (int): Produkt der Strides aller Conv1D- und Pooling-Schichten.
    """

    downsampFactor = 1
    # Layertypen bestimmen
    layerName = []
    for count in range(len(net.layers)):
         layer = net.layers[count]
         layerName.append(layer.__class__.__name__)
     # Faltungs- und Poolinglayer heraussuchen
    convLayer = []
    poolLayer = []
    for count in range(len(net.layers)):
         if ("Pooling" in layerName[count]) and ("Global" not in layerName[count]):
             poolLayer.append(count)
         if "Conv1D" in layerName[count]:
             convLayer.append(count) 
    for count in convLayer:
        myLayer = net.get_layer(index=count)
        if myLayer.padding != 'causal':
             raise ValueError('Bei den 1D-Faltungsschichten ist keine kausale Faltung eingestellt!')
        downsampFactor = downsampFactor * myLayer.strides[0]
    for count in poolLayer:
         myLayer = net.get_layer(index=count) 
         if myLayer.padding != 'same':
             raise ValueError('Bei den Pooling-Schichten ist keine same Faltung eingestellt!')
         downsampFactor = downsampFactor * myLayer.strides[0]

    return downsampFactor


def sliding_windows_single_sequence_with_padding(features, labels, windowSize, step=1, featurePadding=0.0, labelPadding="zero"):
    """
    Erzeugt für eine einzelne Sequenz alle gleitenden Fenster mit Padding am Anfang, sodass für jeden Original-
    Zeitschritt ein Fenster entsteht.

    Parameter:
    - features (numpy.ndarray): Feature-Array der Form (seqLen, numFeatures).
    - labels (numpy.ndarray): Label-Array der Form (seqLen,) oder (seqLen, 1).
    - windowSize (int): Größe der gleitenden Fenster.
    - step (int): Schrittweite zwischen aufeinanderfolgenden Fenstern.
    - featurePadding (float | numpy.ndarray): Padding-Wert/-Vektor für die Features am Anfang.
    - labelPadding (str): "zero" für Null-Padding oder "first" für Wiederholung des ersten Labels.

    Rückgabe:
    - tuple[numpy.ndarray, numpy.ndarray]: (windowsFeat, windowsLabels) - die Fenster-Features mit
      Form (numWindows, windowSize, numFeatures) und ein Label pro Fenster.
    """

    seqLen = features.shape[0]
    numFeatures = features.shape[1]

    # --- Feature Padding ---
    if isinstance(featurePadding, (int, float)):
        featurePad = np.full((windowSize - 1, numFeatures), featurePadding)
    else:
        # featurePadding als Array der Form (numFeatures,)
        featurePad = np.tile(featurePadding, (windowSize - 1, 1))

    paddedFeatures = np.vstack((featurePad, features))

    # --- Label Padding ---
    if len(labels.shape) == 1:
        labels = labels.reshape(-1, 1)

    if labelPadding == "zero":
        labelPad = np.zeros((windowSize - 1, 1))
    elif labelPadding == "first":
        labelPad = np.full((windowSize - 1, 1), labels[0])
    else:
        raise ValueError("labelPadding muss entweder 'zero' oder 'first' sein")

    paddedLabels = np.vstack((labelPad, labels))

    # --- Schiebefenster erstellen ---
    windowsFeat = []
    windowsLabels = []

    # Anzahl der Sliding Windows: jetzt = seqLen (wegen Padding)
    for start in range(0, seqLen, step):
        end = start + windowSize
        windowsFeat.append(paddedFeatures[start:end])
        windowsLabels.append(paddedLabels[end - 1])  # Letztes Label im Fenster verwenden

    return np.array(windowsFeat), np.array(windowsLabels).squeeze(-1)


def create_sliding_windows_with_padding(allFeatures, allLabels, windowSize, step=1, featurePadding=0.0, labelPadding="zero"):
    """
    Wendet `sliding_windows_single_sequence_with_padding` auf eine Liste/Array mehrerer Sequenzen an und liefert je
    Sequenz ein eigenes Fenster-Array zurück.

    Parameter:
    - allFeatures (Iterable[numpy.ndarray]): Liste/Array der Eingabesequenzen.
    - allLabels (Iterable[numpy.ndarray]): Liste/Array der zugehörigen Labels.
    - windowSize, step, featurePadding, labelPadding: Wie in
      `sliding_windows_single_sequence_with_padding`.

    Rückgabe:
    - tuple[numpy.ndarray, numpy.ndarray]: (allWindowsFeat, allWindowsLabels) als Object-Arrays mit
      je einem Sequenz-Eintrag.
    """

    allWindowsFeat = []
    allWindowsLabels = []

    numSequences = len(allFeatures)
    for i in range(numSequences):
        featWindows, labelWindows = sliding_windows_single_sequence_with_padding(
            allFeatures[i], allLabels[i], windowSize, step, featurePadding=featurePadding, labelPadding=labelPadding)
        allWindowsFeat.append(featWindows)
        allWindowsLabels.append(labelWindows)


    # Object-Array erzwingen (auch bei gleich langen Zeitreihen)
    # 1. Ziel-Array in der richtigen Größe erstellen (Länge der Liste)
    tempArr = np.empty(len(allWindowsFeat), dtype=object)
    tempLabels = np.empty(len(allWindowsLabels), dtype=object)
    # 2. Liste in das Object-Array übertragen
    tempArr[:] = allWindowsFeat
    tempLabels[:] = allWindowsLabels
    allWindowsFeat = tempArr
    allWindowsLabels = tempLabels

    return allWindowsFeat, allWindowsLabels


def multiply_one_value_by_series(featureArray, value):
    """
    Dehnt einen Wert pro Zeitreihe (z. B. Domänenlabel oder Gewicht) auf alle Sliding Windows der jeweiligen
    Zeitreihe aus, indem der Wert so oft wiederholt wird, wie die Zeitreihe Fenster hat.

    Parameter:
    - featureArray (Iterable[numpy.ndarray]): Liste/Array der Zeitreihen-Sliding-Windows. Aus jeder
      Zeitreihe wird die Anzahl der Fenster (`shape[0]`) gelesen.
    - value (Iterable): Wert pro Zeitreihe, der vervielfältigt werden soll (numerisch oder String).

    Rückgabe:
    - (numpy.ndarray): Zusammenhängendes 1D-Array mit den vervielfältigten Werten.
    """

    # Vervielfältigen
    collectList = []

    for i, windows in enumerate(featureArray): # Für jede Zeitreihe

        nWindows = max(1,windows.shape[0])  # Anzahl Sliding Windows (mindestens 1)
        collectList.append(np.full(nWindows, value[i]))

    returnValue = np.concatenate(collectList)

    return returnValue

def add_length_weighting(features, weighting):
    """
    Passt eine bestehende Gewichtung pro Zeitreihe so an, dass längere Zeitreihen (mehr Sliding Windows) ein
    kleineres Gewicht pro Fenster bekommen, indem das Zeitreihengewicht durch die Anzahl der Fenster geteilt wird.

    Parameter:
    - features (Iterable[numpy.ndarray]): Sliding-Window-Arrays je Zeitreihe.
    - weighting (numpy.ndarray | None): Gewicht pro Zeitreihe oder None für 1-Gewichtung.

    Rückgabe:
    - (numpy.ndarray): Längen-angepasste Gewichtung pro Zeitreihe.
    """

    if weighting is None:
        weighting = np.ones(len(features))  # 1-Gewichtung
    else:
        weighting = np.array(weighting, copy=True) # Kopie, um In-Place-Änderungen zu verhindern

    for i, windows in enumerate(features): # Für jede Zeitreihe
        nWindows = max(1,windows.shape[0])  # Anzahl Sliding Windows (mindestens 1)
        weighting[i] = weighting[i] / nWindows

    return weighting

def extract_time_series(features, weighting, featureType, dataTask, domainLabels=None, classLabels=None):
    """
    Bündelt alle Sliding Windows aller Zeitreihen in einem einzigen 3D-Array (bei Klassifikation äquivalent: eine
    Dimension wird entfernt, da pro Zeitreihe nur ein Fenster vorliegt).

    Parameter:
    - features (Iterable[numpy.ndarray]): Sliding-Window-Arrays je Zeitreihe.
    - weighting (numpy.ndarray | None): Gewicht pro Zeitreihe.
    - featureType (str): Muss "TimeSeries" sein, sonst Exception.
    - dataTask (str): "Regression" oder "Classification" (steuert Vervielfältigung der Werte).
    - domainLabels (numpy.ndarray | None): Domänenlabels je Zeitreihe (optional).
    - classLabels (Iterable | None): Klassen- oder RUL-Labels je Zeitreihe (optional).

    Rückgabe:
    - tuple: Je nach übergebenen Argumenten (features, [classLabels,] [domainLabels,] weighting).
    """


    if featureType != "TimeSeries":
        raise Exception("Datentyp sind keine Zeitreihen, d. h. keine Extraktion der Zeitreihen nötig!")

    if dataTask == "Regression":  # Regression: Werte je Sliding Window vervielfältigen
        if domainLabels is not None:
            domainLabels = multiply_one_value_by_series(featureArray=features, value=domainLabels)
        if classLabels is not None:
            classLabels = np.concatenate(classLabels, axis=0)
        if weighting is not None:
            weighting = multiply_one_value_by_series(featureArray=features, value=weighting)

    # Zusammenpacken der Features in 3dim
    features = np.concatenate(features, axis=0)

    if classLabels is not None and domainLabels is not None:
        return features, classLabels, domainLabels, weighting
    elif classLabels is not None:
        return features, classLabels, weighting
    elif domainLabels is not None:
        return features, domainLabels, weighting
    else:
        return features, weighting

def coordinate_combine_data_for_batch(features, weights, featureType, dataTask, verbose, labels=None, domainLabels=None):
    """
    Verzweigt zwischen den verschiedenen Konvertierungsfunktionen, um aus messungsweise getrennten Sliding Windows
    oder Punkten ein einziges, gemeinsames Trainings-/Evaluations-Array zu bauen, das direkt an
    `model.train`/`model.evaluate` übergeben werden kann.

    Parameter:
    - features: Eingabedaten (Punkte oder Sliding Windows).
    - weights (numpy.ndarray | None): Gewichte je Zeitreihe.
    - featureType (str): "Points" oder "TimeSeries".
    - dataTask (str): "Regression" oder "Classification".
    - verbose (bool): Steuerung der Ausgaben in den Hilfsfunktionen.
    - labels (numpy.ndarray | None): Klassen-/RUL-Labels (optional).
    - domainLabels (numpy.ndarray | None): Domänenlabels (optional).

    Rückgabe:
    - tuple: Kombinierte Daten je nach Eingabe (featuresCombined, [labelsCombined,]
      [domainLabelsCombined,] weightsCombined).
    """

    if featureType == "Points" and dataTask == "Regression":  # Bei MLP bei Regression
        # Zeitreihen in Punkte umwandeln und mischen (MLP)
        if domainLabels is not None and labels is not None:
            featuresCombined, labelsCombined, domainLabelsCombined, weightsCombined \
                = transform_timeseries_to_points_for_mlp(features=features, labels=labels, domainLabels=domainLabels,
                                                         weights=weights, verbose=verbose)
        elif labels is not None:
            featuresCombined, labelsCombined, weightsCombined \
                = transform_timeseries_to_points_for_mlp(features=features, labels=labels,
                                                         weights=weights, verbose=verbose)
        elif domainLabels is not None:
            featuresCombined, domainLabelsCombined, weightsCombined \
                = transform_timeseries_to_points_for_mlp(features=features, domainLabels=domainLabels,
                                                         weights=weights, verbose=verbose)
        else:
            raise Exception("Unberücksichtigter Fall")

    elif featureType == "TimeSeries":
        # TimeSeries: alle Sliding Windows zusammenfassen
        if domainLabels is not None and labels is not None:
            featuresCombined, labelsCombined, domainLabelsCombined, weightsCombined \
                = extract_time_series(features=features, weighting=weights, featureType=featureType,
                                    dataTask=dataTask, domainLabels=domainLabels, classLabels=labels)
        elif labels is not None:
            featuresCombined, labelsCombined, weightsCombined \
                = extract_time_series(features=features, weighting=weights, featureType=featureType,
                                    dataTask=dataTask, classLabels=labels)
        elif domainLabels is not None:
            featuresCombined, domainLabelsCombined, weightsCombined\
                = extract_time_series(features=features, weighting=weights, featureType=featureType,
                                    dataTask=dataTask, domainLabels=domainLabels)
        else:
            featuresCombined, weightsCombined\
                = extract_time_series(features=features, weighting=weights, featureType=featureType,
                                    dataTask=dataTask)

    else:
        featuresCombined = features
        labelsCombined = labels
        weightsCombined = weights

    # Reg MLP:              featuresCombined (#Messungpunkte, #Features), labelsCombined (#Messungpunkte), weightsCombined (#Messungpunkte)
    # Reg CNN Batch > 1:    featuresCombined (#Slidingwindow, Slidingwindowlänge, #Features), labelsCombined (#Slidingwindow,), weightsCombined (#Slidingwindow,)
    # Cla MLP:              featuresCombined (#Messungen, #Features), labelsCombined (#Messungen,), weightsCombined (#Messungen,)
    # Cla CNN Batch > 1:    featuresCombined (#Messungen, Zeitreihenlänge, #Features), labelsCombined (#Messungen,), weightsCombined (#Messungen,)

    if domainLabels is not None and labels is not None:
        return featuresCombined, labelsCombined, domainLabelsCombined, weightsCombined
    elif labels is not None:
        return featuresCombined, labelsCombined, weightsCombined
    elif domainLabels is not None:
        return featuresCombined, domainLabelsCombined, weightsCombined
    else:
        raise Exception("Unberücksichtigter Fall")