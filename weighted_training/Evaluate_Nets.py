"""
Autor: Marcel Braig
Version: 5.0
Datum: 14.12.2026
Auswertung der trainierten Standard-Netze. Stellt Loss-, Metrik-, RUL-Plot- und
Confusion-Matrix-Ausgaben bereit, sowohl für Punkt-/Sliding-Window-Daten (Batch > 1) als auch für
Regression mit variabler Sequenzlänge (Batch = 1).
"""

# Bibliotheken einladen

# Standard Bibliotheken
import numpy as np
from pretty_cm import plot_from_data
import pickle

# Einladen des selbst erstellten Codes:
from Error_Metrics import Regression_Error_Metrics, Classification_Error_Metrics
from Helper_Functions import combine_dics, calculate_mean, calculate_median, retry_file_op, pickle_dump_with_retry
from py_plot import myfct_plot_and_save
from Data_Handling import normalize_data, coordinate_combine_data_for_batch


def Evaluate_Nets(model, features, labels, weights, featureType, dataTask, docu, batchSize=None, le=None, alsoReturnMetrics=False):
    """
    Wertet ein trainiertes Modell auf den übergebenen Daten aus.

    Parameter:
    - model (keras.Model): Trainiertes Modell.
    - features, labels: Auszuwertende Daten.
    - weights (numpy.ndarray | None): Sample-Gewichte oder None.
    - featureType (str): "Points" oder "TimeSeries".
    - dataTask (str): "Regression" oder "Classification".
    - docu (dict): Dokumentationsoptionen ("activateDocu", "featureNames", "normRulPy", "normFeaturePy",
      "path1", "path2", "informationText").
    - batchSize (int | None): Batchgröße oder None für Single-Sequence-Modus.
    - le (sklearn.preprocessing.LabelEncoder | None): Bei Klassifikation für die Klassennamen.
    - alsoReturnMetrics (bool): Wenn True, wird das vollständige Evaluations-Dictionary zurückgegeben,
      sonst nur der Loss.

    Rückgabe:
    - (float | dict): Loss oder Evaluations-Dictionary.
    """

    activateDocu = docu["activateDocu"]

    # Bestimme das Feature, das als "Zeit" genutzt werden soll
    if activateDocu == True and dataTask == "Regression":
        if any(docu["featureNames"] == "Zeit"):
            timeName = "Zeit"
        elif any(docu["featureNames"] == "Time"):
            timeName = "Time"
        elif any(docu["featureNames"] == "Ah_interpol"):
            timeName = "Ah_interpol"
        else:
            raise Exception("Es ist nicht klar, welches Feature als 'Zeit' genutzt werden soll!")


    # Evaluation mit fester Batch Size
    if batchSize is None:
        raise Exception("Evaluate_Nets: batchSize muss angegeben werden")

    # Daten für model.evaluate zusammenfassen
    featuresCombined, labelsCombined, weightsCombined \
        = coordinate_combine_data_for_batch(features=features, labels=labels, weights=weights,
                                            featureType=featureType, dataTask=dataTask, verbose=False)

    # Loss (optional zusätzlich Metriken)
    evaluationResults = model.evaluate(x=featuresCombined, y=labelsCombined, sample_weight=weightsCombined,
                                       return_dict=alsoReturnMetrics, batch_size=batchSize, verbose=0)

    if activateDocu == True and dataTask == "Classification":
        # Vorhersagen der Schadensarten für die Daten
        yPred = np.argmax(model.predict(featuresCombined, verbose=0), axis=-1)


        plot_from_data(y_test=labels, predictions=yPred, savePath=docu["path1"], columns=list(le.classes_))

        # Rohdaten speichern
        pickle_dump_with_retry([labels, yPred, list(le.classes_)], docu["path1"] + "_Data_Label_Pred.pkl")

        # Speichern der Informationen in informationText
        with retry_file_op(open, docu["path1"] + "_Info.txt", "x") as f:
            f.write(docu["informationText"])

        # Berechnen der Fehlermetriken
        metrics = Classification_Error_Metrics(labels=labels, predictedLabels=yPred)
        # Fehlermetriken speichern
        pickle_dump_with_retry(metrics, docu["path2"] + ".pkl")
        with retry_file_op(open, docu["path2"] + "_Info.txt", "x") as f: # Speichere Informationen in informationText
            f.write(docu["informationText"])

    if activateDocu == True and dataTask == "Regression":
        # Plotten RUL-Vorhersage + Fehlerprognosemetriken

        # Alle Zeitreihen einzeln auswerten
        metrics = []
        for i, (batch, batchLabel) in enumerate(zip(features, labels)):
            # Vorhersage
            if featureType == "Points":
                yPred = model.predict(batch, verbose=0)
                yPred = np.squeeze(yPred)
            elif featureType == "TimeSeries":
                yPred = model.predict(np.array(batch), verbose=0)[:,0]
            else:
                raise Exception("Falscher featureType")

            # Rücknormalisieren
            yPredReNorm = normalize_data(yPred, whatToDo="Rstand", norm=docu["normRulPy"])
            batchLabelReNorm = normalize_data(batchLabel, whatToDo="Rstand", norm=docu["normRulPy"])
            normTime = {"mean": docu["normFeaturePy"]["mean"][docu["featureNames"] == timeName],
                        "std": docu["normFeaturePy"]["std"][docu["featureNames"] == timeName]}
            if featureType == "Points":
                xReNorm = normalize_data(batch[:, docu["featureNames"] == timeName], whatToDo="Rstand", norm=normTime)
            elif featureType == "TimeSeries":
                # Letzter Zeitwert jedes Sliding Windows = Prognosezeitpunkt
                xReNorm = batch[:, -1, docu["featureNames"] == timeName][:,0]
                xReNorm = normalize_data(xReNorm, whatToDo="Rstand", norm=normTime)
            else:
                raise Exception("Falscher featureType")

            myfct_plot_and_save(x=[xReNorm, xReNorm], y=[batchLabelReNorm, yPredReNorm], legend=["True", "Predicted"],
                                title=docu["informationText"] + "; Test-Dataset: %s with shape: %s" % (i+1, labels[i].shape),
                                xAchsis="Time in s", yAchsis="RUL in s", positionLegend="upper right",
                                figsize=(5, 5), safePath=docu["path1"] + str(i+1), saveDataTrue=True)
            # Speichern der Informationen in informationText
            with retry_file_op(open, docu["path1"] + str(i+1) + "_Info.txt", "x") as f:
                f.write(docu["informationText"])

            # Berechnen der Fehlermetriken (jeweils für eine Zeitreihe)
            metrics.append(Regression_Error_Metrics(time=np.squeeze(xReNorm),
                                                  labels=batchLabelReNorm, predictedLabels=yPredReNorm,
                                                  alpha=0.1, s=i+1, informationText=docu["informationText"]))

    # Loss-Wert aus den Evaluationsmetriken auslesen
    if alsoReturnMetrics == False:
        try:
            lossIdx = model.metrics_names.index("loss")
        except ValueError:
            raise Exception("Kein 'loss' in model.metrics_names gefunden")
        loss = evaluationResults[lossIdx]


    if activateDocu == True and dataTask == "Regression":
        # Mitteln der Metriken über alle Messreihen
        metrics = combine_dics(metrics)
        metricsMean = calculate_mean(metrics)
        metricsMedian = calculate_median(metrics)

        pickle_dump_with_retry(metricsMean, docu["path2"] + "_mean.pkl")

        pickle_dump_with_retry(metricsMedian, docu["path2"] + "_median.pkl")

        with retry_file_op(open, docu["path2"] + "_Info.txt", "x") as f:  # Speichere Informationen in informationText
            f.write(docu["informationText"])

    if alsoReturnMetrics == False:
        return loss
    else:
        return evaluationResults
