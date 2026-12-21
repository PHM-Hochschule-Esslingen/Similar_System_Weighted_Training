"""
Autor: Marcel Braig
Version: 5.0
Datum: 14.12.2026
Kontrollskript: Steuert das Laden der Datensätze (Filter, Lager), definiert
alle Trainings-, Netz- und Evaluationsparameter und koordiniert den Transfer-Learning-
Ablauf (sequenziell oder parallel über ProcessPoolExecutor). Enthält zusätzlich die
Hilfsfunktionen zum Zusammenführen von Einzeliterations-Ergebnissen sowie Datei-Such-
und Löschfunktionen.
"""


# Bibliotheken einladen

# Standard Bibliotheken
import pickle, os, time, shutil, glob, logging, warnings
import numpy as np
import tensorflow as tf
from pathlib import Path

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_EXCEPTION
from multiprocessing import Manager

# Eigene Bibliotheken
from Helper_Functions import combine_dics, calculate_mean, calculate_median, calculateStd, domain_sort_key, retry_file_op, pickle_load_with_retry, pickle_dump_with_retry
from Load_Data import Load_Bearing, Load_Filter
import sys
from Coordination import Train_With_One_Source_Target_Split
from Train_Nets import assert_keras_sample_weight_behavior


def parse_cli_args():
    """
    Optionale Kommandozeilenparameter. Jeder nicht angegebene Parameter behält die im Skript
    fest eingetragene Einstellung.

    Beispiele:
    - python Transfer_Learning_Main.py --data Filter --net MLP --ttrp 1 --train-on All --weighting similarity --measure "pattern spade"
    - python Transfer_Learning_Main.py --data Bearing --net MLP --ttrp 0.2 --train-on All --weighting densityRatio

    Rückgabe:
    - argparse.Namespace mit den Feldern data, net, ttrp, train_on, weighting, measure, targets,
      workers, test.
    """
    import argparse
    parser = argparse.ArgumentParser(description="Similarity-weighted training (Transfer_Learning_Main)")
    parser.add_argument("--data", choices=["Filter", "Bearing"], default=None, help="Datensatz")
    parser.add_argument("--net", choices=["MLP", "CNN", "LSTM"], default=None, help="Netztyp")
    parser.add_argument("--ttrp", type=float, default=None, help="Target Training Proportion (z. B. 1, 0.5, 0.2)")
    parser.add_argument("--train-on", dest="train_on", choices=["Source", "Target", "All"], default=None,
                        help="Initiales Training auf Source (S/wS), Target (T) oder beiden (ST/wST)")
    parser.add_argument("--weighting", choices=["none", "similarity", "densityRatio"], default=None,
                        help="Gewichtung: keine, Ähnlichkeitsgewichtung oder Baseline Dichteverhältnis")
    parser.add_argument("--measure", default=None, help='Ähnlichkeitsmaß wie im Dateinamen der Matrizen, z. B. "pattern spade"')
    parser.add_argument("--targets", nargs="+", default=None, help="Nur diese Target-Domänen rechnen (Standard: alle)")
    parser.add_argument("--workers", type=int, default=None, help="Anzahl paralleler Prozesse (Standard: alle Kerne)")
    parser.add_argument("--test", action="store_true", help="Schneller Testdurchlauf (reduzierte Daten und Parameter)")
    # Abgebrochenen Lauf fortsetzen (fertige Wiederholungen überspringen)
    parser.add_argument("--resume", action="store_true",
                        help="Abgebrochenen Lauf fortsetzen: Ergebnisordner nicht löschen und Wiederholungen mit "
                             "vorhandenen FINAL_metric_it<n>-Test_S/T-Dateien überspringen")
    return parser.parse_args()


def main():
    """
    Haupteinstiegspunkt des Transfer-Learning-Skripts.

    Parameter:
    - (keine).

    Rückgabe:
    - None.
    """

    # Prüfe ob GPU verfügbar
    print('GPU name: ', tf.config.experimental.list_physical_devices('GPU'))

    # Prüfen, ob Keras das erwartete sample_weight-Verhalten hat
    assert_keras_sample_weight_behavior()

    # Startzeit festhalten
    startTime = time.time()

    # Optionale Kommandozeilenparameter (überschreiben die Einstellungen unten)
    cliArgs = parse_cli_args()

    # Testparameter für einen schnellen Durchlauf
    TEST_PARA = False
    TEST_DATA = False
    if cliArgs.test:
        TEST_PARA = True
        TEST_DATA = True

    # Nutze parallele Berechnung (True/False)
    ACTIVATE_PARALLEL = True
    MAX_WORKERS = None # Nutze alle Worker
    if cliArgs.workers is not None:
        MAX_WORKERS = cliArgs.workers

    # Training in separatem Prozess (RAM-Freigabe)
    RUN_IN_SEPARATE_PROCESS = True  # für Debugging auf False setzen

    # Netztyp
    NET_TYPE = "MLP"
    if cliArgs.net is not None:
        NET_TYPE = cliArgs.net


    # Daten wählen

    # Daten
    SELECTED_DATA = "Filter"
    if cliArgs.data is not None:
        SELECTED_DATA = cliArgs.data

    if SELECTED_DATA == "Filter":
        task = "Regression"
    elif SELECTED_DATA == "Bearing":
        task = "Classification"
    else:
        raise Exception("SELECTED_DATA nicht implementiert!")

    # Batch Size > 1 für CNN/LSTM bei Regression: False = alle zurückliegenden Werte (Batch Size 1),
    # True = Sliding Window fester Breite
    if task == "Regression" and ("CNN" in NET_TYPE or "LSTM" in NET_TYPE):
        ACTIVATE_CONV_REGR_BATCHSIZE_OVER_ONE = True
    else:
        ACTIVATE_CONV_REGR_BATCHSIZE_OVER_ONE = None

    # Künstliche Reduzierung der Target-Trainings- und Validierungsdaten (TTrP), Source-Daten vollständig
    if SELECTED_DATA == "Bearing":
        USED_TARGET_TRAINING_DATA_PART = 0.2
    elif SELECTED_DATA == "Filter":
        USED_TARGET_TRAINING_DATA_PART = 0.5 # d.h. 2 Train, 1 Val
    else:
        raise Exception("SELECTED_DATA nicht implementiert!")
    if cliArgs.ttrp is not None:  # ganze Zahlen als int (Ordnernamen wie "TTrP1")
        USED_TARGET_TRAINING_DATA_PART = int(cliArgs.ttrp) if float(cliArgs.ttrp).is_integer() else float(cliArgs.ttrp)


    # Datenauswahl muss mit der Berechnung der Distanzmatrizen in MATLAB übereinstimmen

    if SELECTED_DATA == "Filter":

        # Nur ausgewählte Domänen
        if TEST_DATA == False:
            HOW_MANY_SERIES_PER_DOMAIN = 10 # Anzahl betrachteter Zeitreihen je Domäne
            SELECTED_DOMAIN_NAMES = ["37.5", "62.5", "87.5", "100"]
        else: # Test, zur Reduzierung der Rechenzeit
            HOW_MANY_SERIES_PER_DOMAIN = 5 # Anzahl betrachteter Zeitreihen je Domäne
            SELECTED_DOMAIN_NAMES = ["37.5", "62.5"]

    elif SELECTED_DATA == "Bearing":

        # Nur ausgewählte Betriebsbedingungen und Anzahl Messungen je Kombination
        if TEST_DATA == False:
            SELECTED_SPEED_NAMES = ["500", "1000"] # Welche Drehzahl
            SELECTED_FORCE_NAMES = ["4", "5"]  # Kraft in mm-Angabe (nur zur Auswahl)
            HOW_MANY_MEASURES_PER_OPER_FOR_REAL = 10
        else: # Test, zur Reduzierung der Rechenzeit
            SELECTED_SPEED_NAMES = ["500"] # Welche Drehzahl
            SELECTED_FORCE_NAMES = ["4"]  # Kraft in mm-Angabe
            HOW_MANY_MEASURES_PER_OPER_FOR_REAL = 2

        TIME_SERIES_MEAN = True  # gemittelte Zeitreihen verwenden

        # Aufteilung in Train/Test/Val
        FAIR_SPLIT_OPERATION_COND = False  # zufällige Aufteilung
        FAIR_SPLIT_FAULTS = False  # zufällige Aufteilung

        HOW_MANY_EXCLUDED_OPER_COND_TARGET_TRAIN_VAL = None  # Anzahl aus Target-Train/Val ausgeschlossener Betriebsbedingungen


    else:
        raise Exception("SELECTED_DATA nicht zulässig!")

    # Trainingseinstellungen

    # Sollen Domänen-Labels mit in Features (True/False)
    FEATUREINTEGRATION_DOMAIN_LABELS = False

    # Gewichtetes Training mit Distanzmatrizen
    WEIGHTED_TRAINING = dict()
    WEIGHTED_TRAINING["activate"] = True
    if WEIGHTED_TRAINING["activate"] == True:
        # Ähnlichkeitsmaß
        WEIGHTED_TRAINING["measure"] = "elastic amss"
        # Normierung
        WEIGHTED_TRAINING["method"] = "ratio"  # Gewicht relativ zur Ähnlichkeit innerhalb der Target-Domäne
        WEIGHTED_TRAINING["enforcementPowerLaw"] = True
    # Power-Law-Transformation w^a (a ist ein Hyperparameter)
    # Überschreiben per Kommandozeile: --weighting none | similarity | densityRatio
    if cliArgs.weighting is not None:
        if cliArgs.weighting == "none":
            WEIGHTED_TRAINING = {"activate": False}
        else:
            WEIGHTED_TRAINING = {"activate": True,
                                 "measure": cliArgs.measure if cliArgs.weighting == "similarity" else "densityRatio",
                                 "method": "ratio" if cliArgs.weighting == "similarity" else "densityRatio",
                                 "enforcementPowerLaw": True,
                                 "targetWeightsOne": cliArgs.weighting == "densityRatio"}  # Baseline: Target-Reihen Gewicht 1
            if cliArgs.weighting == "similarity" and not cliArgs.measure:
                raise Exception("Bei --weighting similarity muss --measure angegeben werden!")


    # Keras: Loss = Summe(w * loss) / N, weighted_metrics = Summe(w * metric) / Summe(w)


    # Trainingsdaten (S/wS: Source, T: Target, ST/wST: All)
    INITIAL_TRAINING_DATA = "Source"   # Standard, per --train-on änderbar
    if cliArgs.train_on is not None:
        INITIAL_TRAINING_DATA = cliArgs.train_on

    # Anzahl Wiederholungen (je Target Domäne) mit zufälliger Aufteilung in Train/Val/Test
    if TEST_PARA == True:
        NUMBER_ITERATIONS_TRAIN_VAL_TEST_SPLIT = 2
    else:
        NUMBER_ITERATIONS_TRAIN_VAL_TEST_SPLIT = 30

    # Datenaufteilung
    SOURCE_TEST_SIZE = 0.3  # Anteil Testdaten Source
    TARGET_TEST_SIZE = 0.3  # Anteil Testdaten Target
    SOURCE_VAL_SIZE = 0.2  # Anteil Validierungsdaten Source
    TARGET_VAL_SIZE = 0.2  # Anteil Validierungsdaten Target

    # Maximale Epochenzahlen
    if TEST_PARA == True:
        TRAIN_EPOCHS = 4  # maximale Epochenzahl
        EARLY_STOPPING_EPOCHS = 2  # Geduld Early Stopping
    else:
        TRAIN_EPOCHS = 200

        if SELECTED_DATA == "Bearing":
            EARLY_STOPPING_EPOCHS = 20
        else:
            EARLY_STOPPING_EPOCHS = 10

    # Hyperparameter-Optimierung
    HYP_OPT_YES_NO = True  # Hyperparameteroptimierung durchführen
    if TEST_PARA == True:
        HYP_OPT_STEPS = 2  # Anzahl Schritte Hyperparameteroptimierung
    else:
        HYP_OPT_STEPS = 500
    HYP_OPT_EARLY_STOPPING = 50

    # Ausgabe in Logdateien
    LOG_IN_FILE = True


    # Abfangen falscher Einstellungen


    # Abfangen, wenn Gewichtung aktiv ist bei reinem initialen Training mit Target Daten
    if INITIAL_TRAINING_DATA == "Target" and WEIGHTED_TRAINING["activate"] == True:
        print("Bei einem reinen initialen Training mit Target Daten macht eine Ähnlichkeitsgewichtung keinen Sinn, "
              "setzte WEIGHTED_TRAINING['activate'] == False")
        WEIGHTED_TRAINING["activate"] = False

    # Abfangen, wenn MLP oder Klassifikation und ACTIVATE_CONV_REGR_BATCHSIZE_OVER_ONE ungleich None
    if ("MLP" in NET_TYPE or task == "Classification") and ACTIVATE_CONV_REGR_BATCHSIZE_OVER_ONE is not None:
        print("Beim MLP und bei Klassifikation ist die Batch Size immer flexibel, da keine oder gleich lange Zeitreihen. "
              "Setze daher 'ACTIVATE_CONV_REGR_BATCHSIZE_OVER_ONE' auf None")
        ACTIVATE_CONV_REGR_BATCHSIZE_OVER_ONE = None


    # Kontrollausgabe
    print("Trainiere initial auf " + INITIAL_TRAINING_DATA)
    if WEIGHTED_TRAINING["activate"] == True:
        print("Nutze Ähnlichkeitsdistanzmatrix zur Gewichtung")
        if WEIGHTED_TRAINING["enforcementPowerLaw"] == True:
            print("Nutze Power Law-Funktion zur Verstärkung des Gewichtabfalls")

    print(f"Nutze {USED_TARGET_TRAINING_DATA_PART * 100}% der Target Trainings- und Validierungsdaten")

    # Speicherpfade

    directory = "Results/" + SELECTED_DATA + "_" + NET_TYPE
    specialTrainOps = "_onlyInitTrain" # (Ordnernamen wie in den Paper-Läufen)
    if INITIAL_TRAINING_DATA == "Target":
        specialTrainOps = specialTrainOps + "_trainOnT"
    elif INITIAL_TRAINING_DATA == "Source":
        specialTrainOps = specialTrainOps + "_trainOnS"
    elif INITIAL_TRAINING_DATA == "All":
        specialTrainOps = specialTrainOps + "_trainOnA"

    if WEIGHTED_TRAINING["activate"] == True:
        specialTrainOps = specialTrainOps + "_wTrain" + WEIGHTED_TRAINING["measure"]

    directory = directory + specialTrainOps + "_TTrP" + str(USED_TARGET_TRAINING_DATA_PART)

    # Warnung, damit im Log-File die Konfiguration steht
    warnings.warn('Durchlauf: ' + SELECTED_DATA + '_' + NET_TYPE + specialTrainOps)

    # Löschen alter Dateien
    if HYP_OPT_YES_NO == True: # Löschen des alten Ordners, wenn er existiert
        if os.path.isdir(directory) and not cliArgs.resume: # bei --resume nicht löschen
            shutil.rmtree(directory)
        if cliArgs.resume and os.path.isdir(directory):
            # Übersichtsgrafiken und Zusammenfassungen vorher entfernen (werden neu erzeugt)
            for f in (glob.glob(directory + "/plottedData_*") + glob.glob(directory + "/FINAL_*")
                      + glob.glob(directory + "/savedVariables.pkl")):
                os.remove(f)
        # Erzeuge Ordner
        myPath = Path(directory)
        myPath.mkdir(parents=True, exist_ok=True)
    else:  # ohne Hyperparameteroptimierung alte Kombinationen behalten
        delete_files_without_string(directory, "bestHyperparameters")

    # Loggen des Outputs in File und nicht Ausgabe in Konsole
    if LOG_IN_FILE == True:
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        out_file = retry_file_op(open, directory + '/OutLogFile_main.txt', 'w', encoding="utf-8")
        err_file = retry_file_op(open, directory + '/ErrorLogFile_main.txt', 'w', encoding="utf-8")
        sys.stdout = out_file
        sys.stderr = err_file


    # Netzspezifische Einstellungen

    allNetParameter = {}

    # Erforderliche Feature-Typen abhängig von Netz
    if "MLP" in NET_TYPE:
        allNetParameter.update({"featureType": "Points"})  # Features als Punkte
    elif "CNN" in NET_TYPE or "LSTM" in NET_TYPE:
        allNetParameter.update({"featureType": "TimeSeries"})  # Features als Zeitreihen


    # Datensätze laden

    if SELECTED_DATA == "Filter":

        DATASET = "featuresPy"  # Filterdaten (Zeitreihen)

        database = Load_Filter(dataset=DATASET, selectedDomainNames=SELECTED_DOMAIN_NAMES,
                               howManySeriesPerDomain=HOW_MANY_SERIES_PER_DOMAIN,
                               featureIntegrationDomainLabels=FEATUREINTEGRATION_DOMAIN_LABELS,
                               directory=directory, selectedData=SELECTED_DATA)
        database["dataTask"] = task

        del SELECTED_DATA, task

    elif SELECTED_DATA == "Bearing":

        DATASET = "features"
        if allNetParameter["featureType"] == "Points":
            DATASET = DATASET + "Py_classic"  # klassische Features (je Testlauf ein Punkt)
        elif allNetParameter["featureType"] == "TimeSeries":
            DATASET = DATASET + "Py_timeseries_mean"  # Zeitreihenwerte (je Testlauf eine Zeitreihe)

        database = Load_Bearing(dataset=DATASET, selectedSpeedNames=SELECTED_SPEED_NAMES,
                                selectedForceNames=SELECTED_FORCE_NAMES,
                                howManyMeasuresPerOperForReal=HOW_MANY_MEASURES_PER_OPER_FOR_REAL,
                                featureIntegrationDomainLabels=FEATUREINTEGRATION_DOMAIN_LABELS,
                                featureType=allNetParameter["featureType"],
                                directory=directory, selectedData=SELECTED_DATA)
        database["dataTask"] = task

        del SELECTED_DATA, task


    else:
        raise Exception("SELECTED_DATA nicht implementiert!")

    # Ziel-Datenformat für weitere Verarbeitung:
    # Classification:
    # - MLP: [#Zeitreihen (hier Punkte), #Features]
    # - CNN/LSTM: [#Zeitreihen, #SlidingWindows=1, #Zeitpunkte, #Features]
    # Regression:
    # - MLP: [#Zeitreihen, #Zeitpunkte (verschieden), #Features]
    # - CNN/LSTM: BatchSize=1: [#Zeitreihen, #Zeitpunkte (verschieden), #Features]
    #                     BatchSize>1: [#Zeitreihen, #SlidingWindows (verschieden), SlidingWindowGröße, #Features]

    # Prüfen, ob jeder Messungsname nur einmal vorkommt
    if len(database["namePy"]) != len(set(database["namePy"])):
        raise Exception("Es gibt doppelte Messungsnamen!")

    # Regression: RUL = 0 darf nur am Ende vorkommen
    if database["dataTask"] == "Regression":
        for measureCheck in database["labelPy"]:
            numberZeroRUL = np.sum(measureCheck == 0)
            if numberZeroRUL > 1:
                raise Exception("Es gibt mehr als einen RUL-Wert der 0 ist!")

    # Abspeichern der Datennamen und Datenreihenfolge
    with retry_file_op(open, directory + '/usedDataNames.txt', "w") as f:
        for name in database["namePy"]:
            f.write(f"{name}\n")

    # Distanzmatrizen laden

    if WEIGHTED_TRAINING["activate"] == True and WEIGHTED_TRAINING["method"] != "densityRatio":

        # Vorliegende Distanzmatrizen (Distanzen, keine Ähnlichkeiten)
        distanceSimMatPath = 'Data/' + database["data"] + '/'
        dirname = os.path.dirname(__file__)
        distanceSimMatPath = Path(os.path.join(dirname, distanceSimMatPath)) # Pfad zu den Matrizen
        matches = [p for p in distanceSimMatPath.iterdir() if p.is_dir() and p.name.startswith("simMats"+database["data"])] # Existierende Ordner mit simMats
        if len(matches) != 1:
            raise Exception("Mehrere oder keine in Frage kommende SimMat-Ordner gefunden!")

        distanceSimMatFiles = find_files_with_string(directory=matches[0], string=['simMatrixPy', WEIGHTED_TRAINING["measure"]], recursive=False) # Existierende Matrizen-Files
        # Nur die Distanzmatrizen des gewählten Maßes laden, die Auswahl erfolgt danach über die Target-Domäne

        distanceSimMats = dict()
        for curMatName in distanceSimMatFiles:  # je Target-Domäne und Maß
            target, simMeas, nameDomains, valuesSeparateByMeasures = pickle_load_with_retry(os.path.join(curMatName))

            nameDomains = nameDomains.astype(str)  # als Strings

            distanceSimMats[target] = dict()
            distanceSimMats[target]["target"] = target
            distanceSimMats[target]["simMeas"] = simMeas
            distanceSimMats[target]["nameDomains"] = nameDomains
            distanceSimMats[target]["valuesSeparateByMeasures"] = valuesSeparateByMeasures

    else:
        distanceSimMats = None
    # Feste Netz-Hyperparameter

    # Aktivierungsfunktionen
    allNetParameter.update({"ACTIVATION_DENSE": "relu"}) # Aktivierungsfunktion der Dense Layer
    allNetParameter.update({"ACTIVATION_CONV": "relu"}) # Aktivierungsfunktion der Conv Layer
    allNetParameter.update({"ACTIVATION_REC_OUT": "tanh"})  # begrenzt den Zellzustand auf [-1, 1]
    allNetParameter.update({"ACTIVATION_REC_INTER": "sigmoid"})  # Aktivierung der Gates


    # Padding
    allNetParameter.update({"PADDING_CONV": "causal"})  # kausales Padding (keine Information aus der Zukunft)
    allNetParameter.update({"PADDING_POOL": "same"})  # same: Pooling auch über unvollständige Fenster am Ende

    # Stride: Conv = 1, Pooling = pool_size

    # Pooling: MaxPooling


    # Trainingsparameter


    # Loss-Funktion
    if database["dataTask"] == "Regression":
        LOSS_FUNCTION = "MeanSquaredError"
        METRIC = "mae"
    elif database["dataTask"] == "Classification":
        LOSS_FUNCTION = "SparseCategoricalCrossentropy"  # Mehrklassen-Klassifikation mit Softmax
        METRIC = "sparse_categorical_accuracy"
    else:
        raise Exception('database["dataTask"] nicht definiert')


    # Zusammenführen
    parameters = {
        "netType": NET_TYPE,
        "sourceTestSize": SOURCE_TEST_SIZE,
        "targetTestSize": TARGET_TEST_SIZE,
        "sourceValSize": SOURCE_VAL_SIZE,
        "targetValSize": TARGET_VAL_SIZE,
        "earlyStoppingEpochs": EARLY_STOPPING_EPOCHS,
        "trainEpochs": TRAIN_EPOCHS,
        "hypOptYesNo": HYP_OPT_YES_NO,
        "hypOptSteps": HYP_OPT_STEPS,
        "hypOptEarlyStopping": HYP_OPT_EARLY_STOPPING,
        "lossFunction": LOSS_FUNCTION,
        "metric": METRIC,
        "initialTrainingData": INITIAL_TRAINING_DATA,
        "weightedTraining": WEIGHTED_TRAINING,
        "featureintegrationDomainLabels": FEATUREINTEGRATION_DOMAIN_LABELS,
        "usedTargetTrainingDataPart": USED_TARGET_TRAINING_DATA_PART,
        "activateConvRegrBatchsizeOverOne": ACTIVATE_CONV_REGR_BATCHSIZE_OVER_ONE
    }


    parameters.update(allNetParameter) # Hinzufügen der netzspezifischen Parameter

    if database["data"] == "Bearing":
        parameters["selectedSpeedNames"] = SELECTED_SPEED_NAMES
        parameters["selectedForceNames"] = SELECTED_FORCE_NAMES
        parameters["howManyMeasuresPerOperForReal"] = HOW_MANY_MEASURES_PER_OPER_FOR_REAL
        parameters["timeSeriesMean"] = TIME_SERIES_MEAN
        parameters["fairSplitOperationCond"] = FAIR_SPLIT_OPERATION_COND
        parameters["fairSplitFaults"] = FAIR_SPLIT_FAULTS
        parameters["howManyExcludedOperCondTargetTrainVal"] = HOW_MANY_EXCLUDED_OPER_COND_TARGET_TRAIN_VAL

        del SELECTED_SPEED_NAMES, SELECTED_FORCE_NAMES, HOW_MANY_MEASURES_PER_OPER_FOR_REAL, TIME_SERIES_MEAN, \
            FAIR_SPLIT_OPERATION_COND, FAIR_SPLIT_FAULTS, HOW_MANY_EXCLUDED_OPER_COND_TARGET_TRAIN_VAL

    elif database["data"] == "Filter":
        parameters["howManySeriesPerDomain"] = HOW_MANY_SERIES_PER_DOMAIN
        parameters["selectedDomainNames"] = SELECTED_DOMAIN_NAMES
        parameters["fairSplitOperationCond"] = None
        parameters["fairSplitFaults"] = None
        parameters["howManyExcludedOperCondTargetTrainVal"] = None

        del HOW_MANY_SERIES_PER_DOMAIN, SELECTED_DOMAIN_NAMES


    else:
        raise Exception("database['data'] nicht zulässig!")

    del NET_TYPE, SOURCE_TEST_SIZE, SOURCE_VAL_SIZE, TARGET_VAL_SIZE, EARLY_STOPPING_EPOCHS, TRAIN_EPOCHS
    del HYP_OPT_YES_NO, HYP_OPT_STEPS, HYP_OPT_EARLY_STOPPING, LOSS_FUNCTION, METRIC, INITIAL_TRAINING_DATA, WEIGHTED_TRAINING


    # Funktionsaufruf

    uniqueDomains = list(set(database["domainPy"]))
    # Optional nur ausgewählte Target-Domänen (Standard: alle)
    if cliArgs.targets:
        missing = [d for d in cliArgs.targets if d not in uniqueDomains]
        if missing:
            raise Exception(f"Unbekannte Target-Domäne(n): {missing}; vorhanden: {sorted(uniqueDomains)}")
        uniqueDomains = [d for d in uniqueDomains if d in cliArgs.targets]


    # Seed für denselben Zufallsausgangspunkt aller Netztypen (setzt NumPy-, Backend- und Python-Seed)
    tf.keras.utils.set_random_seed(1) # https://keras.io/examples/keras_recipes/reproducibility_recipes/

    # Fester Seed je Iteration (reproduzierbare Aufteilungen)
    randomSeeds = np.random.permutation(NUMBER_ITERATIONS_TRAIN_VAL_TEST_SPLIT)

    # Bei --resume fertige Wiederholungen überspringen (fertig = Gütewerte für Test_S und Test_T vorhanden)
    def iteration_done(targetDomain, numRep):
        base = directory + "/" + targetDomain + "/FINAL_metric_it" + str(numRep)
        return bool(glob.glob(base + "-Test_S*.pkl")) and bool(glob.glob(base + "-Test_T*.pkl"))
    if cliArgs.resume:
        nDone = sum(iteration_done(d, r) for d in uniqueDomains for r in range(NUMBER_ITERATIONS_TRAIN_VAL_TEST_SPLIT))
        print(f"--resume: {nDone} von {len(uniqueDomains) * NUMBER_ITERATIONS_TRAIN_VAL_TEST_SPLIT} Wiederholungen "
              f"bereits fertig, werden übersprungen", flush=True)
        # Dateien halbfertiger Wiederholungen entfernen
        nDel = 0
        for d in uniqueDomains:
            for f in glob.glob(directory + "/" + d + "/*_allIt*"): # Zusammenfassungen je Target werden neu erzeugt
                os.remove(f)
                nDel += 1
            for r in range(NUMBER_ITERATIONS_TRAIN_VAL_TEST_SPLIT):
                if not iteration_done(d, r):
                    for f in glob.glob(directory + "/" + d + "/*"):
                        if re.search(r"_it" + str(r) + r"(?!\d)", os.path.basename(f)):
                            os.remove(f)
                            nDel += 1
        print(f"--resume: {nDel} Dateien halbfertiger Wiederholungen entfernt", flush=True)

    # Pfad erstellen (wenn noch nicht existiert)
    for targetDomain in uniqueDomains:
        pathWithTarget = directory + "/" + targetDomain
        myPath = Path(pathWithTarget)
        myPath.mkdir(parents=True, exist_ok=True)


    if ACTIVATE_PARALLEL == True:  # Option 1: parallele Berechnung

        with Manager() as manager:

            plotLock = manager.Lock()  # Lock für plot_model (Graphviz nicht prozesssicher)

            # Kombinationen aus Target-Domäne und Iteration (für viele Kerne)
            parallelProcessSettings = []
            for targetDomain in uniqueDomains:  # äußere Schleife: Target-Domäne
                for numRep in range(NUMBER_ITERATIONS_TRAIN_VAL_TEST_SPLIT):  # innere Schleife: Wiederholungen
                    if cliArgs.resume and iteration_done(targetDomain, numRep): # fertig -> überspringen
                        continue
                    parallelProcessSettings.append([targetDomain, numRep, randomSeeds[numRep]])

            # Benötigte Daten zusammentragen
            requiredInformations = []
            for index, (targetDomain, numRep, randomSeed) in enumerate(parallelProcessSettings): # Picke Domäne und Iterationsnummer heraus

                databaseSel = database # Alle Daten (Transfer zwischen den Domänen)

                requiredInformations.append(
                        {"targetDomain": targetDomain, "uniqueDomains": uniqueDomains,
                         "numberIterationsTrainValTestSplit": NUMBER_ITERATIONS_TRAIN_VAL_TEST_SPLIT, "directory": directory,
                         "numRep": numRep, "randomSeed": randomSeed, "database": databaseSel, "parameters": parameters,
                         "task": databaseSel["dataTask"], "netType": parameters["netType"], "selectedData": databaseSel["data"],
                         "specialTrainOps": specialTrainOps, "hypOptYesNo": parameters["hypOptYesNo"],
                         "activateParallel": ACTIVATE_PARALLEL, "runInSeparateProcess": RUN_IN_SEPARATE_PROCESS,
                         "logInFile": LOG_IN_FILE, "testData": TEST_DATA,
                         "plotLock": plotLock}
                        )

                if parameters["weightedTraining"]["activate"] == True: # Füge Gewichtungsmatrix hinzu
                    requiredInformations[-1]["distanceSimMat"] = distanceSimMats[targetDomain] if distanceSimMats is not None else None # None bei densityRatio

            # Paralleler Aufruf


            with ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:

                # Jeder Prozess erhält eine eigene Kopie der Arrays (kein gemeinsamer Speicher)

                # Einträge je Dictionary als Keyword-Argumente übergeben
                futures = [executor.submit(Train_With_One_Source_Target_Split, **d) for d in requiredInformations]

                # Warten, bis entweder alle fertig sind oder der erste Future mit Exception endet
                done, notDone = wait(futures, return_when=FIRST_EXCEPTION)

                # Prüfen, ob bei den fertigen Futures ein Fehler aufgetreten ist
                for f in done:
                    exc = f.exception()
                    if exc is not None:
                        print(f"Fehler in Worker-Prozess: {exc}", flush=True)

                        # Noch laufende Futures abbrechen
                        for nf in notDone:
                            nf.cancel()

                        executor.shutdown(wait=False, cancel_futures=True)

                        # Alle Child-Prozesse sofort beenden
                        import psutil
                        current = psutil.Process()
                        for child in current.children(recursive=True):
                            child.kill()

                        # Exception hochwerfen -> bricht main() ab
                        raise exc


    else:  # Option 2: sequenzielle Berechnung

        for targetDomain in uniqueDomains: # Äußere Schleife: Picke Domäne heraus

            databaseSel = database # Alle Daten (Transfer zwischen den Domänen)

            for numRep in range(NUMBER_ITERATIONS_TRAIN_VAL_TEST_SPLIT):  # innere Schleife: Wiederholungen
                if cliArgs.resume and iteration_done(targetDomain, numRep): # fertig -> überspringen
                    continue

                if parameters["weightedTraining"]["activate"] == True: # Gewichtungsmatrix
                    pasDistanceSimMat = distanceSimMats[targetDomain] if distanceSimMats is not None else None # None bei densityRatio
                else:
                    pasDistanceSimMat = None

                Train_With_One_Source_Target_Split(targetDomain=targetDomain, uniqueDomains=uniqueDomains,
                                                   numberIterationsTrainValTestSplit=NUMBER_ITERATIONS_TRAIN_VAL_TEST_SPLIT,
                                                   directory=directory, numRep=numRep, randomSeed=randomSeeds[numRep],
                                                   database=databaseSel, parameters=parameters, task=databaseSel["dataTask"],
                                                   netType=parameters["netType"], selectedData=databaseSel["data"],
                                                   specialTrainOps=specialTrainOps, hypOptYesNo=parameters["hypOptYesNo"],
                                                   activateParallel=ACTIVATE_PARALLEL, runInSeparateProcess=RUN_IN_SEPARATE_PROCESS,
                                                   logInFile=LOG_IN_FILE, testData=TEST_DATA, distanceSimMat=pasDistanceSimMat)


    # Variablen speichern, die nur einmal gespeichert werden müssen

    pickle_dump_with_retry([parameters, DATASET], directory + "/" + "savedVariables" + ".pkl")


    # Finale Gütewerte je Target-Domäne und über alle Domänen mitteln

    Combine_Results(directory=directory, task=database["dataTask"])


    # Siehe separate Datei "Final_Evaluation"

    print('\nFertig: The script took {0} hours !'.format( (time.time() - startTime)/60/60))


    # Ausgaben zurück auf die Konsole
    if LOG_IN_FILE == True:
        sys.stdout.close()
        sys.stderr.close()
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        out_file.close()
        err_file.close()


import re

def Combine_Results(directory, task):
    """
    Aggregiert die für jede Iteration und Target-Domäne separat gespeicherten Metrik-Dateien.

    Parameter:
    - directory (str): Ordner mit den Ergebnisunterordnern.
    - task (str): "Regression" oder "Classification".

    Rückgabe:
    - None: Aggregierte Dateien werden in directory gespeichert.
    """

    # FINALE Gütewerte mitteln über alle Iterationen und dann über alle Target-Domänen

    nameFiles = "FINAL" + "_metric"

    # Evaluationsarten der Speicherfiles und Name der zu speichernden Datei "allIt"
    differentEvaluations = [[r"_it.*-Test_S(_mean|_median)?\.pkl", "_allIt-Test_S"], # FINAL_metric_it...-Test_S.pkl
                            [r"_it.*-Test_T(_mean|_median)?\.pkl", "_allIt-Test_T"]] # FINAL_metric_it...-Test_T.pkl

    existingFolders = sorted(next(os.walk(directory))[1], key=domain_sort_key)

    # 1. Je Target-Domäne die Iterationen zu einer Datei kombinieren
    for folder in existingFolders:  # je Target-Domäne

        existingFiles = sorted( glob.glob("./" + directory + "/" + folder + "/" + nameFiles + "_it*" + "pkl"), key=lambda f: int(re.search(r'_it(\d+)', f).group(1)) ) # Alle existierenden Speicherdateien
            # Dateien nach Iterationsnummer sortiert

        for subs in differentEvaluations:  # je Evaluationsart

            pattern = re.compile(".*" + nameFiles + subs[0])
            res = [i for i in existingFiles if bool(pattern.fullmatch(i))]

            if task == "Classification":

                comDict = {}
                metrics = []

                for fileName in res:
                    metrics.append(pickle_load_with_retry(fileName))

                allKeys = sorted({k for m in metrics for k in m})
                for measure in list(allKeys):
                    # Alle Klassen über alle Iterationen berücksichtigen

                    curPart = []

                    for numberFiles in range(len(metrics)):

                        if measure in metrics[numberFiles].keys():
                            curPart.append(metrics[numberFiles][measure])
                        else:
                            warnings.warn("Eine Klasse fehlt in einer Datei")

                    if measure == "accuracy":  # accuracy ist eine einzelne Zahl
                        comDict[measure] = curPart
                    else: # Alle anderen Measures sind dicts
                        comDict[measure] = combine_dics(curPart) # Kombiniere gleiche Kenngrößen

                # Speichern der kombinierten Datei
                pickle_dump_with_retry(comDict, directory + "/" + folder + "/" + nameFiles + subs[1] + ".pkl")

            elif task == "Regression":

                metricsMean = []
                metricsMedian = []

                for fileName in res:
                    # Bei Regression Mean- und Median-Dateien trennen
                    loaded = pickle_load_with_retry(fileName)
                    if "mean" in fileName:
                        metricsMean.append(loaded)
                    elif "median" in fileName:
                        metricsMedian.append(loaded)
                    else:
                        raise Exception("Es wurde ein unerwarteter Dateityp gefunden!")

                comDictMean = combine_dics(metricsMean) # Kombiniere gleiche Kenngrößen
                comDictMedian = combine_dics(metricsMedian)

                # Speichern der kombinierten Datei
                pickle_dump_with_retry(comDictMean, directory + "/" + folder + "/" + nameFiles + subs[1] + "_mean.pkl")
                pickle_dump_with_retry(comDictMedian, directory + "/" + folder + "/" + nameFiles + subs[1] + "_median.pkl")

            else:

                raise Exception("task muss Classification oder Regression sein")


    # 2. Alle Target-Domänen kombinieren (je Evaluationsart)
    for subs in differentEvaluations:  # je Evaluationsart

        if task == "Classification":
            metrics = []
        elif task == "Regression":
            metricsMean = []
            metricsMedian = []

        targetDomainNames = []

        for folder in existingFolders:  # je Target-Domäne

            if task == "Classification":
                metrics.append(pickle_load_with_retry(directory + "/" + folder + "/" + nameFiles + subs[1] + ".pkl"))

            elif task == "Regression":
                metricsMean.append(pickle_load_with_retry(directory + "/" + folder + "/" + nameFiles + subs[1] + "_mean.pkl"))
                metricsMedian.append(pickle_load_with_retry(directory + "/" + folder + "/" + nameFiles + subs[1] + "_median.pkl"))

            targetDomainNames.append(folder) # Zugehöriger Name Target Domäne

        # a) Mittelung über alle Target-Domänen und Iterationen
        if task == "Classification":

            comDict = {}
            meanDict = {}
            medianDict = {}
            stdDict = {}

            # Alle auftretenden Kenngrößen
            allKeys = sorted({k for m in metrics for k in m})

            # Füge zusammen
            for measure in allKeys: # Für alle Kenngrößen in der Evaluation

                curPart = []

                for numberFiles in range(len(metrics)): # Packe gleiche Kenngrößen zusammen

                    if measure in metrics[numberFiles].keys():
                        curPart.append(metrics[numberFiles][measure])
                    else:
                        print(subs[1] + ": Classification-Kenngröße '" + measure + "' fehlt bei gewählter Target Domäne '" + targetDomainNames[numberFiles] +
                              "' beim Test auf Daten '" + subs[1][-10:-4] + "' - kann z.B. sein, wenn eine Lagerdomäne nicht alle Schädigungen")

                if measure == "accuracy":  # accuracy ist eine einzelne Zahl
                    comDict[measure] = sum(curPart,[])
                    meanDict[measure] = np.mean(comDict[measure])
                    medianDict[measure] = np.median(comDict[measure])
                    stdDict[measure] = np.std(comDict[measure])

                else: # Alle anderen Measures sind dicts
                    comDict[measure] = combine_dics(curPart)  # gleiche Kenngrößen kombinieren
                    meanDict[measure] = calculate_mean(comDict[measure]) # Berechnen des Mittelwerts
                    medianDict[measure] = calculate_median(comDict[measure])  # Berechnen des Medians
                    stdDict[measure] = calculateStd(comDict[measure]) # Berechnen der Standardabweichung

            # Speichern der kombinierten Datei
            pickle_dump_with_retry([comDict, meanDict, medianDict, stdDict],
                                   directory + "/" + nameFiles + "_allTDomains" + subs[1] + ".pkl")

        elif task == "Regression":

            comDictMean = combine_dics(metricsMean)  # Mittelwerte kombinieren
            meanDictMean = calculate_mean(comDictMean) # Berechnen des Mittelwerts
            stdDictMean = calculateStd(comDictMean) # Berechnen der Standardabweichung

            comDictMedian = combine_dics(metricsMedian)  # Mediane kombinieren
            medianDictMedian = calculate_median(comDictMedian)  # Berechnen des Medians
            stdDictMedian = calculateStd(comDictMedian) # Berechnen der Standardabweichung

            # Speichern der kombinierten Datei
            pickle_dump_with_retry([comDictMean, meanDictMean, stdDictMean, comDictMedian, medianDictMedian, stdDictMedian],
                                   directory + "/" + nameFiles + "_allTDomains" + subs[1] + ".pkl")

        else:

            raise Exception("task muss Classification oder Regression sein")

        # b) Separat je Target-Domäne
        if task == "Classification":

            meanDictSepTarget = []
            medianDictSepTarget = []
            stdDictSepTarget = []

            for curTarget in metrics: # Für alle Target-Domänen

                meanDictTemp = {}
                medianDictTemp = {}
                stdDictTemp = {}

                for measure in curTarget.keys():
                    if measure == "accuracy":  # accuracy ist eine einzelne Zahl
                        meanDictTemp[measure] = np.mean(curTarget[measure])
                        medianDictTemp[measure] = np.median(curTarget[measure])
                        stdDictTemp[measure] = np.std(curTarget[measure])
                    else: # Alle anderen Measures sind dicts
                        meanDictTemp[measure] = calculate_mean(curTarget[measure]) # Berechnen des Mittelwerts
                        medianDictTemp[measure] = calculate_median(curTarget[measure]) # Berechnen des Median
                        stdDictTemp[measure] = calculateStd(curTarget[measure]) # Berechnen der Standardabweichung

                meanDictSepTarget.append( meanDictTemp )
                medianDictSepTarget.append( medianDictTemp )
                stdDictSepTarget.append( stdDictTemp )

            # Transfer von Liste in Dictionary
            comDictSepTarget = dict(zip(targetDomainNames, metrics))
            meanDictSepTarget = dict(zip(targetDomainNames, meanDictSepTarget))
            medianDictSepTarget = dict(zip(targetDomainNames, medianDictSepTarget))
            stdDictSepTarget = dict(zip(targetDomainNames, stdDictSepTarget))

            # Speichern der kombinierten Datei
            pickle_dump_with_retry([comDictSepTarget, meanDictSepTarget, medianDictSepTarget, stdDictSepTarget],
                                   directory + "/" + nameFiles + "_sepTDomains" + subs[1] + ".pkl")

        elif task == "Regression":

            meanDictMeanSepTarget = []
            stdDictMeanSepTarget = []
            for curTarget in metricsMean: # Für alle Target-Domänen
                meanDictMeanSepTarget.append( calculate_mean(curTarget) )
                stdDictMeanSepTarget.append( calculateStd(curTarget) )

            medianDictMedianSepTarget = []
            stdDictMedianSepTarget = []
            for curTarget in metricsMedian:  # Für alle Target-Domänen
                medianDictMedianSepTarget.append(calculate_median(curTarget))
                stdDictMedianSepTarget.append(calculateStd(curTarget))

            # Transfer von Liste in Dictionary
            comDictMeanSepTarget = dict(zip(targetDomainNames, metricsMean))
            meanDictMeanSepTarget = dict(zip(targetDomainNames, meanDictMeanSepTarget))
            stdDictMeanSepTarget = dict(zip(targetDomainNames, stdDictMeanSepTarget))

            comDictMedianSepTarget = dict(zip(targetDomainNames, metricsMedian))
            medianDictMedianSepTarget = dict(zip(targetDomainNames, medianDictMedianSepTarget))
            stdDictMedianSepTarget = dict(zip(targetDomainNames, stdDictMedianSepTarget))

            # Speichern der kombinierten Datei
            pickle_dump_with_retry([comDictMeanSepTarget, meanDictMeanSepTarget, stdDictMeanSepTarget, comDictMedianSepTarget,
                                    medianDictMedianSepTarget, stdDictMedianSepTarget],
                                   directory + "/" + nameFiles + "_sepTDomains" + subs[1] + ".pkl")

        else:

            raise Exception("Unbekannter Tasktyp")


    # Benötigte Trainingsepochen zusammentragen
    finalEpochs = dict()
    finalEpochsRetrain = dict()
    finalEpochsFinetuning = dict()

    for folder in existingFolders:  # je Target-Domäne

        finalEpochs[folder] = []
        finalEpochsRetrain[folder] = []
        finalEpochsFinetuning[folder] = []

        existingFiles = sorted( glob.glob("./" + directory + "/" + folder + "/finalEpochs_it*" + "pkl"), key=lambda f: int(re.search(r'_it(\d+)', f).group(1)) ) # Alle existierenden Speicherdateien
            # Dateien nach Iterationsnummer sortiert

        for curIter in existingFiles:
            tempFile = pickle_load_with_retry(curIter)
            finalEpochs[folder].append(tempFile["finalTrainEpochs"])
            if "finalTrainEpochsRetrain" in tempFile:
                finalEpochsRetrain[folder].append(tempFile["finalTrainEpochsRetrain"])
            if "finalTrainEpochsFinetuning" in tempFile:
                finalEpochsFinetuning[folder].append(tempFile["finalTrainEpochsFinetuning"])

    # Speichern der kombinierten Datei
    pickle_dump_with_retry(finalEpochs, directory + "/FINAL_finalEpochs.pkl")

    if any(finalEpochsRetrain[folder] for folder in finalEpochsRetrain):
        pickle_dump_with_retry(finalEpochsRetrain, directory + "/FINAL_finalEpochsRetrain.pkl")

    if any(finalEpochsFinetuning[folder] for folder in finalEpochsFinetuning):
        pickle_dump_with_retry(finalEpochsFinetuning, directory + "/FINAL_finalEpochsFinetuning.pkl")


    # Hyperparameter-Iterationszahlen zusammentragen
    hypOptIterationsCounts = dict()

    for folder in existingFolders:
        hypOptIterationsCounts[folder] = []

        existingFiles = sorted(glob.glob("./" + directory + "/" + folder + "/bestHyperparameters_it*_iterationsCount.pkl"), key=lambda f: int(re.search(r'_it(\d+)', f).group(1)))
        # Dateien nach Iterationsnummer sortiert

        for curIter in existingFiles:
            hypOptIterationsCounts[folder].append(pickle_load_with_retry(curIter))

    # Speichern der kombinierten Datei
    pickle_dump_with_retry(hypOptIterationsCounts, directory + "/FINAL_hypOptIterationsCounts.pkl")


def delete_files_without_string(root_folder, string):
    """
    Löscht rekursiv alle Dateien in root_folder, deren Name den angegebenen String NICHT enthält.

    Parameter:
    - root_folder (str): Wurzelverzeichnis, das rekursiv durchsucht wird.
    - string (str): Teilstring, den die zu behaltenden Dateien enthalten müssen.

    Rückgabe:
    - None.
    """

    for root, dirs, files in os.walk(root_folder):
        for file in files:
            if string not in file:
                file_path = os.path.join(root, file)
                os.remove(file_path)

import fnmatch

import fnmatch
def find_files_with_string(directory, string, recursive=True):
    """
    Sucht in einem Verzeichnis nach Dateien, deren Namen ALLE angegebenen Teilstrings enthalten.

    Parameter:
    - directory (str): Zu durchsuchendes Verzeichnis.
    - string (str | list[str]): Ein oder mehrere Teilstrings, die im Dateinamen
      enthalten sein müssen.
    - recursive (bool): Wenn True, werden Unterverzeichnisse rekursiv durchsucht.

    Rückgabe:
    - list[str]: Liste der vollständigen Dateipfade aller passenden Dateien.
    """

    # Normalize input: allow a single string or a list of strings
    if isinstance(string, str):
        string = [string]

    matches = []

    for root, dirnames, filenames in os.walk(directory):
        if not recursive:
            dirnames[:] = []

        for filename in filenames:
            # Check if ALL substrings appear in the filename
            if all(s in filename for s in string):
                matches.append(os.path.join(root, filename))

        if not recursive:
            break

    return matches


# Aufruf


convertWarningsToExceptions = False
logWarningsInFile = False

if convertWarningsToExceptions == True:
    # Convert warnings to exceptions
    warnings.filterwarnings("error")

if logWarningsInFile == True:
    # Schreibe Warnings in File
    import datetime # Configure logging to write to a file
    timeForWarnings = '{date:%Y-%m-%d_%H_%M_%S}'.format( date=datetime.datetime.now() )
    pathForWarnings= os.getcwd() + '/Results'
    logging.basicConfig( filename= pathForWarnings + '/warnings' + timeForWarnings + '.log',  filemode='w', level=logging.WARNING)
    logging.captureWarnings(True) # Capture warnings and redirect them to the logging system
    warnings.warn('This is a test warning.') # Example warning


if __name__ == '__main__':
    main()


if logWarningsInFile == True:
    # Remove all handlers associated with the root logger object
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.shutdown() # End logging

