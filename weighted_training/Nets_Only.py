"""
Autor: Marcel Braig
Version: 5.0
Datum: 14.12.2026
Sammlung der Netz-Architekturen (MLP, CNN, LSTM) als Builder-
Funktionen, die jeweils ein Keras-Modell entsprechend den übergebenen Hyperparametern erzeugen.
"""

import tensorflow as tf
from tensorflow.keras.layers import Conv1D, LSTM, MaxPooling1D, GlobalMaxPooling1D, GlobalAveragePooling1D, Dense, Dropout, Flatten, Input
from tensorflow.keras.models import Sequential


# Netzarchitekturen

def MLP_Net(dimInputLayer, dimOutputLayer, hyperparameter, activationDense, dataTask, verbose):
    """
    Erzeugt ein Multilayer-Perzeptron-Modell für Regression oder Klassifikation.

    Parameter:
    - dimInputLayer (int): Anzahl der Eingabe-Features.
    - dimOutputLayer (int): Anzahl der Ausgabeneuronen (1 bei Regression, Klassenanzahl bei Klassifikation).
    - hyperparameter (dict): Enthält "numberHidLayer" sowie pro Hidden Layer "layerSize{i}" und
      "dropoutRate{i}".
    - activationDense (str): Aktivierungsfunktion der versteckten Dense-Schichten (z. B. "relu").
    - dataTask (str): "Regression" (Linear-Output) oder "Classification" (Softmax-Output).
    - verbose (bool): Wenn True, wird `model.summary()` ausgegeben.

    Rückgabe:
    - model (keras.Model): Erzeugtes, unkompiliertes MLP-Modell.
    """

    # Erzeugen des Netzes
    model = Sequential()

    # Input Schicht hinzufügen
    model.add(Input(shape=(dimInputLayer,)))

    # Dense-Schichten hinzufügen
    numberHidLayer = hyperparameter["numberHidLayer"]
    if numberHidLayer== int(numberHidLayer): # Umwandeln von float zu int
        numberHidLayer =  int(numberHidLayer)

    for i in range(0, numberHidLayer):
        layerSize = hyperparameter["layerSize" + str(i)]
        dropoutRate = hyperparameter["dropoutRate" + str(i)]

        model.add(Dense(layerSize, activation=activationDense))
        model.add(Dropout(dropoutRate))

    # Ausgabeschicht
    if dataTask == "Regression":
        model.add(Dense(dimOutputLayer, activation='linear'))
    elif dataTask == "Classification":
        model.add(Dense(dimOutputLayer, activation='softmax'))
    else:
        raise Exception("Falsches Aufgabe")

    if verbose == True:
        print(model.summary())

    return model


def CNN_Net(dimInputLayer, dimOutputLayer, hyperparameter, activationDense, activationConv, paddingConv, paddingPool, dataTask, verbose, windowSize):
    """
    Erzeugt ein 1D-CNN für Regression oder Klassifikation, gefolgt von Dense-Schichten.

    Parameter:
    - dimInputLayer (int): Anzahl der Eingabe-Features pro Zeitschritt.
    - dimOutputLayer (int): Anzahl der Ausgabeneuronen.
    - hyperparameter (dict): "numberHidLayerConv", "numberHidLayerDense", pro Schicht
      "numFiltersConv{i}", "filterSizeConv{i}", "poolSizeConv{i}", "layerSizeDense{i}",
      "dropoutRateDense{i}".
    - activationDense, activationConv (str): Aktivierungsfunktionen für Dense- bzw. Conv-Schichten.
    - paddingConv (str): Padding für Conv-Schichten (typisch "causal").
    - paddingPool (str): Padding für Pooling-Schichten (typisch "same").
    - dataTask (str): "Regression" oder "Classification".
    - verbose (bool): Steuerung der `summary()`-Ausgabe.
    - windowSize (int | None): Feste Fenstergröße oder None bei variabler Sequenzlänge.

    Rückgabe:
    - model (keras.Model): Erzeugtes, unkompiliertes CNN-Modell.
    """

    # Erzeugen des Netzes
    model = Sequential()

    # Input Schicht hinzufügen
    if windowSize is None: # Variable Länge der Zeitreihen
        model.add(Input(shape=(None, dimInputLayer)))
    else:  # gleich lange Zeitreihen (Sliding Window bzw. Klassifikation)
        model.add(Input(shape=(windowSize, dimInputLayer)))

    # Conv-Schichten hinzufügen
    numberHidLayerConv = hyperparameter["numberHidLayerConv"]
    if numberHidLayerConv== int(numberHidLayerConv): # Umwandeln von float zu int
        numberHidLayerConv =  int(numberHidLayerConv)

    for i in range(0, numberHidLayerConv-1):
        numFiltersConv = hyperparameter["numFiltersConv" + str(i)]
        filterSizeConv = hyperparameter["filterSizeConv" + str(i)]
        poolSizeConv = hyperparameter["poolSizeConv" + str(i)]

        model.add(Conv1D(numFiltersConv, kernel_size=(filterSizeConv), strides=1, padding=paddingConv, activation=activationConv))
        model.add(MaxPooling1D(pool_size=poolSizeConv, strides=poolSizeConv, padding=paddingPool))

    # Letzte Conv-Schicht (danach Global Pooling)
    numFiltersConv = hyperparameter["numFiltersConv" + str(numberHidLayerConv-1)]
    filterSizeConv = hyperparameter["filterSizeConv" + str(numberHidLayerConv-1)]

    model.add(Conv1D(numFiltersConv, kernel_size=(filterSizeConv), strides=1, padding=paddingConv, activation=activationConv))

    if windowSize is None: # Variable Länge der Zeitreihen
        if dataTask == "Regression":  # Regression: GlobalAveragePooling
            model.add(GlobalAveragePooling1D())
        elif dataTask == "Classification":
            model.add(GlobalMaxPooling1D())
    else:  # gleich lange Zeitreihen (Sliding Window bzw. Klassifikation)
        model.add(Flatten())

    # Dense-Schichten hinzufügen
    numberHidLayerDense = hyperparameter["numberHidLayerDense"]
    if numberHidLayerDense== int(numberHidLayerDense): # Umwandeln von float zu int
        numberHidLayerDense =  int(numberHidLayerDense)

    for i in range(0, numberHidLayerDense):
        layerSizeDense = hyperparameter["layerSizeDense" + str(i)]
        dropoutRateDense = hyperparameter["dropoutRateDense" + str(i)]

        model.add(Dense(layerSizeDense, activation=activationDense))
        model.add(Dropout(dropoutRateDense))

    # Ausgabeschicht
    if dataTask == "Regression":
        model.add(Dense(dimOutputLayer, activation='linear'))
    elif dataTask == "Classification":
        model.add(Dense(dimOutputLayer, activation='softmax'))
    else:
        raise Exception("Falsches Aufgabe")

    if verbose == True:
        print(model.summary())

    return model


def LSTM_Net(dimInputLayer, dimOutputLayer, hyperparameter, activationDense, activationRecOut, activationRecInter, dataTask, verbose, windowSize):
    """
    Erzeugt ein LSTM-Netz mit konfigurierbarer Anzahl rekurrenter und Dense-Schichten.

    Parameter:
    - dimInputLayer (int): Anzahl der Eingabe-Features pro Zeitschritt.
    - dimOutputLayer (int): Anzahl der Ausgabeneuronen.
    - hyperparameter (dict): "numberHidLayerLSTM", "numberHidLayerDense", pro Schicht
      "layerSizeLSTM{i}", "dropoutRateInLSTM{i}", "dropoutRateRecurLSTM{i}", "layerSizeDense{i}",
      "dropoutRateDense{i}".
    - activationDense (str): Aktivierungsfunktion der Dense-Schichten.
    - activationRecOut (str): Output-Aktivierung der LSTM-Zelle.
    - activationRecInter (str): Aktivierung der internen Gates.
    - dataTask (str): "Regression" oder "Classification".
    - verbose (bool): Steuerung der `summary()`-Ausgabe.
    - windowSize (int | None): Feste Fenstergröße oder None bei variabler Sequenzlänge.

    Rückgabe:
    - model (keras.Model): Erzeugtes, unkompiliertes LSTM-Modell.
    """

    # Erzeugen des Netzes
    model = Sequential()

    # Input Schicht hinzufügen
    if windowSize is None: # Variable Länge der Zeitreihen
        model.add(Input(shape=(None, dimInputLayer)))
    else:  # gleich lange Zeitreihen (Sliding Window bzw. Klassifikation)
        model.add(Input(shape=(windowSize, dimInputLayer)))

    # LSTM-Schichten hinzufügen
    numberHidLayerLSTM = hyperparameter["numberHidLayerLSTM"]
    if numberHidLayerLSTM== int(numberHidLayerLSTM): # Umwandeln von float zu int
        numberHidLayerLSTM =  int(numberHidLayerLSTM)

    for i in range(0, numberHidLayerLSTM-1):  # letzte Schicht separat
        layerSizeLSTM = hyperparameter['layerSizeLSTM' + str(i)]
        dropoutRateInLSTM = hyperparameter["dropoutRateInLSTM" + str(i)]
        dropoutRateRecurLSTM =  hyperparameter["dropoutRateRecurLSTM" + str(i)]

        model.add(LSTM(layerSizeLSTM, activation=activationRecOut, recurrent_activation=activationRecInter, return_sequences=True,
                       dropout=dropoutRateInLSTM, recurrent_dropout=dropoutRateRecurLSTM))


    # Letzte LSTM Schicht wählen
    layerSizeLSTM = hyperparameter['layerSizeLSTM' + str(numberHidLayerLSTM-1)]
    dropoutRateInLSTM = hyperparameter["dropoutRateInLSTM" + str(numberHidLayerLSTM-1)]
    dropoutRateRecurLSTM =  hyperparameter["dropoutRateRecurLSTM" + str(numberHidLayerLSTM-1)]

    if dataTask == "Regression":
        model.add(LSTM(layerSizeLSTM, activation=activationRecOut, recurrent_activation=activationRecInter, return_sequences=False,
                       dropout=dropoutRateInLSTM, recurrent_dropout=dropoutRateRecurLSTM))
    elif dataTask == "Classification":
        model.add(LSTM(layerSizeLSTM, activation=activationRecOut, recurrent_activation=activationRecInter, return_sequences=True,
                       dropout=dropoutRateInLSTM, recurrent_dropout=dropoutRateRecurLSTM))
        if windowSize is None:  # Variable Länge der Zeitreihen
            model.add(GlobalMaxPooling1D())
        else:  # gleich lange Zeitreihen (Sliding Window bzw. Klassifikation)
            model.add(Flatten())

    # Dense Schichten hinzufügen
    numberHidLayerDense = hyperparameter["numberHidLayerDense"]
    if numberHidLayerDense== int(numberHidLayerDense): # Umwandeln von float zu int
        numberHidLayerDense =  int(numberHidLayerDense)

    for i in range(0, numberHidLayerDense):
        layerSizeDense = hyperparameter['layerSizeDense' + str(i)]
        dropoutRate = hyperparameter['dropoutRateDense' + str(i)]

        model.add(Dense(layerSizeDense, activation=activationDense))
        model.add(Dropout(dropoutRate))

    # Ausgabeschicht
    if dataTask == "Regression":
        model.add(Dense(dimOutputLayer, activation='linear'))
    elif dataTask == "Classification":
        model.add(Dense(dimOutputLayer, activation='sigmoid'))
    else:
        raise Exception("Falsches Aufgabe")

    if verbose == True:
        print(model.summary())

    return model

