"""
Autor: Marcel Braig
Version: 5.0
Datum: 14.12.2026
Sammlung von Fehler-/Bewertungsmetriken für Regression (z. B. RUL-Vorhersage) und Klassifikation.
"""

# Bibliotheken einladen

# Standard Bibliotheken
import numpy as np
from sklearn.metrics import classification_report


def Regression_Error_Metrics(time, labels, predictedLabels, alpha, s, informationText):
    """
    Berechnet eine Sammlung von Fehlermetriken zur Bewertung der Prognoseleistung eines Regressionsmodells
    (insbesondere für RUL-Vorhersagen).

    Parameter:
    - time (numpy.ndarray): Zeitvektor der Datenpunkte.
    - labels (numpy.ndarray): Wahre Zielwerte (z. B. RUL-Werte).
    - predictedLabels (numpy.ndarray): Vom Modell vorhergesagte Zielwerte.
    - alpha (float): Hyperparameter für die relPH- und PHrate-Berechnung; legt die Breite des
      Toleranzbandes um den wahren Wert fest.
    - s (int): Nummer/Index des Test-Datensatzes (nur für die Konsolen-Ausgabe).
    - informationText (str): Beschreibender Text, der zu Beginn der Funktionsausgabe ausgegeben wird.

    Rückgabe:
    - prognosisMetric (dict): Dictionary mit den berechneten Fehlermetriken als Schlüssel-Wert-Paaren
      ("ME", "relME", "MSE", "relMSE", "RMSE", "relRMSE", "wRMSE", "MAE", "relMAE", "wMAE", "STDer",
      "MAARE", "relPH", "PHrate", "CRA").
    """

    print(informationText + ", Test-Datensatz", s)

    prognosisMetric = {}   

    # Wenn nötig, reshapen auf (n,)
    if labels.ndim > 1:
        labels = np.squeeze(labels)
    if predictedLabels.ndim > 1:
        predictedLabels = np.squeeze(predictedLabels)


    errors = np.subtract(labels, predictedLabels) # Fehlerwerte

    validMask = labels != 0  # Division durch 0 vermeiden
    relativeErrors = errors[validMask] / labels[validMask]

    # Fehlermetrik ME
    prognosisMetric["ME"] = errors.mean()

    # Fehlermetrik relativ ME
    prognosisMetric["relME"] = relativeErrors.mean()

    # Fehlermetrik MSE
    prognosisMetric["MSE"] = np.square(errors).mean()

    # Fehlermetrik relativ MSE
    prognosisMetric["relMSE"] = np.square(relativeErrors).mean()


    # Fehlermetrik RMSE
    prognosisMetric["RMSE"] = np.sqrt(prognosisMetric["MSE"])

    # Fehlermetrik relativ RMSE
    prognosisMetric["relRMSE"] = np.sqrt(prognosisMetric["relMSE"])

    # Fehlermetrik wRMSE
    weightsError = (time/time[-1])**3
    # Berechnen des Zählers
    sumNumerator = sum(weightsError * errors**2)
    # Berechnen des Nenners
    sumDenominator = sum(weightsError)
    # Berechnen der Metrik
    prognosisMetric["wRMSE"] = np.sqrt(sumNumerator/sumDenominator)


    # Fehlermetrik MAE
    prognosisMetric["MAE"] = np.abs(errors).mean()

    # Fehlermetrik relativ MAE
    prognosisMetric["relMAE"] = np.abs(relativeErrors).mean()

    # Fehlermetrik wMAE
    sumNumerator = sum(weightsError * np.abs(errors))
    # Berechnen der Metrik
    prognosisMetric["wMAE"] = sumNumerator/sumDenominator


    # Fehlermetrik STDer
    empiricalMean = np.mean(errors)
    # Berechnen des Zählers
    sumNumerator = sum((errors - empiricalMean)**2)
    # Varianz berechnen
    if len(errors) != 0: variance = sumNumerator / (len(errors)-1)
    else: variance = float("nan")
    # Metrik berechnen
    prognosisMetric["STDer"] = np.sqrt(variance)

    # Fehlermetrik MAARE
    sumMAARE = sum( np.arctan( np.abs(errors)[:-1] / labels[:-1] ) )
    # Metrik berechnen
    prognosisMetric["MAARE"] = sumMAARE / ( errors.shape[0] - 1)
    # Letzter Wert ausgelassen (wahre RUL 0)

    # Fehlermetrik relPH und PHrate
    tJEoL = time[-1]
    # Festlegen der positiven und negativen Grenze
    positiveAlphaBound = labels + alpha * tJEoL
    negativeAlphaBound = labels - alpha * tJEoL
    # Bestimmen, welche und wie viele der vorhergesagten RUL-Werte innerhalb der festgelegten Grenzen liegen
    nPHJ = 0
    inBoundryList = []
    for i in range(len(predictedLabels)):
        if (predictedLabels[i] < positiveAlphaBound[i]) & (predictedLabels[i] > negativeAlphaBound[i]):
            nPHJ += 1
            inBoundryList.append(True)
        else:
            inBoundryList.append(False)
    # Bestimme Zeit, ab der Vorhersage im Intervall verbleibt
    reverseInBoundryList = np.array( inBoundryList[::-1] ) # Von hinten beginnend betrachten
    if all(reverseInBoundryList == True):  # alle Punkte im Intervall
        tJa = time[0]
    elif reverseInBoundryList[0] == True:  # letzter Punkt im Intervall
        changedValuesMask = reverseInBoundryList[:-1] != reverseInBoundryList[1:]
        indicesOfChangedValues = np.where(changedValuesMask)[0]
        tJa = time[- (indicesOfChangedValues[0]+1)]
    else:  # letzter Punkt außerhalb -> relPH = 0
        tJa = tJEoL

    # Berechnen des relPH
    prognosisMetric["relPH"] = (tJEoL - tJa)/tJEoL

    # Berechnen der PHrate
    prognosisMetric["PHrate"] = nPHJ/len(inBoundryList)

    # Fehlermetrik CRA
    startTimePercentage = 0.2  # Startzeit relativ zum EoL
    CRASelected = time >= startTimePercentage * time[-1]
    CRASelected[-1] = False  # letzter Wert ausgelassen (wahre RUL 0)
    # Summe berechnen
    CRASumme = sum( 1 - np.abs(errors[CRASelected]) / labels[CRASelected] )
    # Metrik berechnen
    prognosisMetric["CRA"] = 1 / sum(CRASelected) * CRASumme


    return prognosisMetric


def Classification_Error_Metrics(labels, predictedLabels):
    """
    Berechnet die Standard-Klassifikationsmetriken (Precision, Recall, F1-Score, Support sowie Accuracy, Macro Avg
    und Weighted Avg) auf Basis von sklearn.metrics.classification_report.

    Parameter:
    - labels (array-like): Wahre Klassenlabels.
    - predictedLabels (array-like): Vom Modell vorhergesagte Klassenlabels.

    Rückgabe:
    - diagnosisMetric (dict): Verschachteltes Dictionary mit den Klassifikationsmetriken pro Klasse
      und den aggregierten Werten (accuracy, macro avg, weighted avg).
    """

    diagnosisMetric = classification_report(y_true=labels, y_pred=predictedLabels, output_dict=True)


    return diagnosisMetric

