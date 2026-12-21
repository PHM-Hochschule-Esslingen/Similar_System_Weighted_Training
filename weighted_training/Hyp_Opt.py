"""
Autor: Marcel Braig
Version: 5.0
Datum: 14.12.2026
Definition der Hyperparameter-Suchräume für die Bayes'sche Hyperparameter-Optimierung.
"""

# Bibliotheken einladen

# Standard Bibliotheken
from hyperopt import hp
from hyperopt.pyll.base import scope
import numpy as np


# Hyperparameterbereiche

def Hyp_Opt_Parameter_Space(netType, data, activateConvRegrBatchsizeOverOne, enforcementPowerLaw):
    """
    Erzeugt den Hyperopt-Parameterraum (`space`) für einen vorgegebenen Netztyp und Datensatz.

    Parameter:
    - netType (str): Netzwerktyp ("MLP", "CNN" oder "LSTM").
    - data (str): Datensatzkennung ("Filter" oder "Bearing"); steuert datensatzspezifische
      Parameterbereiche (z. B. Filter-/Pool-Größen, Sliding-Window-Größe).
    - activateConvRegrBatchsizeOverOne (bool | None): Steuert, ob bei Faltungs-/Recurrent-Netzen mit
      Regression eine Batch-Größe > 1 (mit Sliding Window) verwendet werden soll. None bei Klassifikation,
      True/False bei Regression.
    - enforcementPowerLaw (bool): Wenn True, wird ein zusätzlicher Hyperparameter
      "enforcementPowerLaw_a" (>1) in den Suchraum aufgenommen, ansonsten auf den festen Wert 1 gesetzt.

    Rückgabe:
    - space (dict): Hyperopt-Suchraum-Definition als Dictionary, das direkt an `hyperopt.fmin` übergeben
      werden kann.
    """

    # Parameterräume für MLP-, CNN- und LSTM-Netze

    # MLP
    if 'MLP' in netType:
        minHidLayer = 1
        maxHidLayer = 10
        space = {
            'numberHidLayer': scope.int(hp.quniform('numberHidLayer', minHidLayer, maxHidLayer, 1)),
            'learnRate': hp.loguniform('learnRate', np.log(1e-5), np.log(0.02)),  # anfängliche Lernrate
            'learnRateFinetuning': hp.loguniform('learnRateFinetuning', np.log(1e-5), np.log(0.02)),
            'lastLayersRetrainPercentage': hp.uniform('lastLayersRetrainPercentage', 0, 1),
            'batchSizePercentageOfTrainSize': hp.uniform('batchSizePercentageOfTrainSize', 0, 1)  # Batch Size
        }

        for i in range(maxHidLayer):
            space['dropoutRate' + str(i)] = hp.uniform('dropoutRate' + str(i), 0, 0.5)
            space['layerSize' + str(i)] = scope.int(hp.quniform('layerSize' + str(i), 1, 200, 1))

    # CNN
    elif 'CNN' in netType:
        minHidLayerConv = 1
        maxHidLayerConv = 5
        minHidLayerDense = 1
        maxHidLayerDense = 5
        space = {
            'numberHidLayerConv': scope.int(hp.quniform('numberHidLayerConv', minHidLayerConv, maxHidLayerConv, 1)),
            'numberHidLayerDense': scope.int(hp.quniform('numberHidLayerDense', minHidLayerDense, maxHidLayerDense, 1)),
            'learnRate': hp.loguniform('learnRate', np.log(1e-5), np.log(0.02)),  # anfängliche Lernrate
            'learnRateFinetuning': hp.loguniform('learnRateFinetuning', np.log(1e-5), np.log(0.02)),
            'lastLayersRetrainPercentage': hp.uniform('lastLayersRetrainPercentage', 0, 1)
        }

        if activateConvRegrBatchsizeOverOne != False:  # Batch Size > 1 (Klassifikation immer, Regression optional)
            space['batchSizePercentageOfTrainSize'] = hp.uniform('batchSizePercentageOfTrainSize', 0, 1) # Batch Size relativ zur Trainingsdatengröße
            if activateConvRegrBatchsizeOverOne == True:  # Fenstergröße nur bei Regression (Filter)
                space['convRecBatchsizeOverOneWindowSizePercentageOfMeanLength'] = hp.uniform('convRecBatchsizeOverOneWindowSizePercentageOfMeanLength', 0, 1) # Fenstergröße in Prozent der mittleren Zeitreihenlänge

        for i in range(maxHidLayerConv):
            space['numFiltersConv' + str(i)] = scope.int(hp.quniform('numFiltersConv' + str(i), 5, 60, 1))
            if data == "Filter":
                space['filterSizeConv' + str(i)] = scope.int(hp.quniform('filterSizeConv' + str(i), 1, 20, 1))
            elif data == "Bearing":
                space['filterSizeConv' + str(i)] = scope.int(hp.quniform('filterSizeConv' + str(i), 1, 20, 1))
            elif data == "Battery":
                space['filterSizeConv' + str(i)] = scope.int(hp.quniform('filterSizeConv' + str(i), 1, 20, 1))
            else:
                raise Exception("Unbekannter Datentyp!")
        for i in range(maxHidLayerConv-1):
            if data == "Filter":
                space['poolSizeConv' + str(i)] = scope.int(hp.quniform('poolSizeConv' + str(i), 1, 5, 1))
            elif data == "Bearing":
                space['poolSizeConv' + str(i)] = scope.int(hp.quniform('poolSizeConv' + str(i), 1, 5, 1))
            elif data == "Battery":
                space['poolSizeConv' + str(i)] = scope.int(hp.quniform('poolSizeConv' + str(i), 1, 5, 1))
            else:
                raise Exception("Unbekannter Datentyp!")
        for i in range(maxHidLayerDense):
            space['dropoutRateDense' + str(i)] = hp.uniform('dropoutRateDense' + str(i), 0, 0.5)
            space['layerSizeDense' + str(i)] = scope.int(hp.quniform('layerSizeDense' + str(i), 1, 200, 1))

    # LSTM
    elif 'LSTM' in netType:
        minHidLayerLSTM = 1
        maxHidLayerLSTM = 5
        minHidLayerDense = 1
        maxHidLayerDense = 5
        space = {
            'numberHidLayerLSTM': scope.int(hp.quniform('numberHidLayerLSTM', minHidLayerLSTM, maxHidLayerLSTM, 1)),
            'numberHidLayerDense': scope.int(hp.quniform('numberHidLayerDense', minHidLayerDense, maxHidLayerDense, 1)),
            'learnRate': hp.loguniform('learnRate', np.log(1e-5), np.log(0.02)),  # anfängliche Lernrate
            'learnRateFinetuning': hp.loguniform('learnRateFinetuning', np.log(1e-5), np.log(0.02)),
            'lastLayersRetrainPercentage': hp.uniform('lastLayersRetrainPercentage', 0, 1)
        }

        if activateConvRegrBatchsizeOverOne != False:  # Batch Size > 1 (Klassifikation immer, Regression optional)
            space['batchSizePercentageOfTrainSize'] = hp.uniform('batchSizePercentageOfTrainSize', 0, 1) # Batch Size relativ zur Trainingsdatengröße
            if activateConvRegrBatchsizeOverOne == True:  # Fenstergröße nur bei Regression (Filter)
                space['convRecBatchsizeOverOneWindowSizePercentageOfMeanLength'] = hp.uniform('convRecBatchsizeOverOneWindowSizePercentageOfMeanLength', 0, 1)  # Fenstergröße in Prozent der mittleren Zeitreihenlänge

        for i in range(maxHidLayerLSTM):
            space['layerSizeLSTM' + str(i)] = scope.int(hp.quniform('layerSizeLSTM' + str(i), 1, 50, 1))  # Anzahl Units je LSTM-Schicht
            space['dropoutRateInLSTM' + str(i)] = hp.uniform('dropoutRateInLSTM' + str(i), 0, 0.5)
            space['dropoutRateRecurLSTM' + str(i)] = hp.uniform('dropoutRateRecurLSTM' + str(i), 0, 0.5)
        for i in range(maxHidLayerDense):
            space['dropoutRateDense' + str(i)] = hp.uniform('dropoutRateDense' + str(i), 0, 0.5)
            space['layerSizeDense' + str(i)] = scope.int(hp.quniform('layerSizeDense' + str(i), 1, 200, 1))

    else:
        raise Exception("Unbekannter netType")

# Optional: Power-Law-Verschärfung der Gewichte
    if enforcementPowerLaw == True:
        space["enforcementPowerLaw_a"] = hp.uniform('enforcementPowerLaw_a', 1, 4)
    else:
        space["enforcementPowerLaw_a"] = 1

    return space

