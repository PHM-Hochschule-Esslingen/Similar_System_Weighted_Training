"""
Autor: Marcel Braig
Version: 5.0
Datum: 14.12.2026
Trainings-Schleifen für die Standard-Netze, Prüfung des Keras-Verhaltens bei Sample-Gewichten sowie eigene
Early-Stopping- und ModelCheckpoint-Callbacks. Bei Regression werden die Ähnlichkeitsgewichte zusätzlich durch die
Anzahl der Instanzen je Zeitreihe geteilt (Längengewichte).
"""

# Bibliotheken einladen

# Standard Bibliotheken
import tensorflow as tf
import numpy as np
import matplotlib
matplotlib.use('Agg')  # nicht-interaktives Backend
import matplotlib.pyplot as plt
import pickle
import random
import math
import warnings

# Einladen des selbst erstellten Codes:
from Evaluate_Nets import Evaluate_Nets
from Data_Handling import coordinate_combine_data_for_batch, add_length_weighting
from Helper_Functions import combine_dics, calculate_mean, are_numbers_identical, retry_file_op, pickle_dump_with_retry
from py_plot import myfct_formate_plot


# Prüfung des Keras-Verhaltens bei Sample-Gewichten (wird beim Start benötigt)
def assert_keras_sample_weight_behavior():
    """
    Prüft, ob Keras `sample_weight` weiterhin nach dem Schema `Loss = sum(w_i * loss_i) / N` anwendet, wie es die
    selbst implementierten gewichteten Metriken voraussetzen.

    Parameter:
    - (keine).

    Rückgabe:
    - None: Wirft RuntimeError, wenn das Verhalten nicht mehr passt.
    """

    # Einfacher Fall mit zwei Samples: per-sample MSE [0, 1]
    y_true = tf.constant([[0.0], [1.0]], dtype=tf.float32)
    y_pred = tf.constant([[0.0], [0.0]], dtype=tf.float32)
    w      = tf.constant([1.0, 3.0], dtype=tf.float32)

    # Erwartet: (1*0 + 3*1) / 2 = 1.5
    expected = 3.0 / 2.0

    loss_obj = tf.keras.losses.MeanSquaredError(
        reduction=tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE
    )
    result = loss_obj(y_true, y_pred, sample_weight=w).numpy()

    if not np.isclose(result, expected):
        raise RuntimeError(
            f"Keras sample_weight-Verhalten hat sich geändert oder entspricht nicht der Annahme "
            f"'sum(w * loss) / N'. Erwartet: {expected}, erhalten: {result}. "
            "Bitte Evaluate_Nets und Train_Nets prüfen."
        )


# Keras: Loss = sum(w_i * loss_i) / Anzahl Instanzen (Gewichte unverändert)


# Trainingsschleifen für Regression und Klassifikation

def Train_Loop_Batch(model, trainFeatures, trainLabels, trainWeighting, checkFeatures, checkLabels, checkWeighting,
                     batchSize, trainEpochs, earlyStoppingYesNo, earlyStoppingEpochs, featureType, dataTask, informationText,
                     pathPlotLoss, pathCheckpoint, verbose, activateDocu):
    """
    Trainings-Schleife für Punkte (MLP) oder Sliding Windows gleicher Länge (CNN, LSTM).

    Parameter:
    - model (keras.Model): Zu trainierendes Modell.
    - trainFeatures, trainLabels (numpy.ndarray): Trainingsdaten.
    - trainWeighting (numpy.ndarray | None): Sample-Gewichte oder None.
    - checkFeatures, checkLabels (numpy.ndarray): Validierungsdaten für Early Stopping/Doku.
    - checkWeighting (numpy.ndarray | None): Validierungsgewichte oder None.
    - batchSize (int): Größe der Mini-Batches.
    - trainEpochs (int): Maximale Epochenzahl.
    - earlyStoppingYesNo (bool), earlyStoppingEpochs (int): Early-Stopping-Konfiguration.
    - featureType (str), dataTask (str): Datencharakteristik.
    - informationText (str): Beschreibungstext für Plots/Dokumentationsausgaben.
    - pathPlotLoss, pathCheckpoint (str): Speicherpfade.
    - verbose, activateDocu (bool): Steuerung der Ausgaben/Plots.

    Rückgabe:
    - tuple: (model, ownHistory, finalTrainEpochs).
    """

    # Speicherpfad Modell Early Stopping
    if earlyStoppingYesNo == True: # Early Stopping aktiviert
        checkpointFilepath = pathCheckpoint + '.weights.h5'

    if dataTask == "Regression":
        # Regression: Gewicht je Punkt durch die Länge der Zeitreihe teilen

        # Einarbeitung Längenanpassungsgewichte
        trainWeighting = add_length_weighting(features=trainFeatures, weighting=trainWeighting)
        checkWeighting = add_length_weighting(features=checkFeatures, weighting=checkWeighting)

    # Daten für model.fit zusammenfassen
    trainFeaturesCombined, trainLabelsCombined, trainWeightsCombined \
        = coordinate_combine_data_for_batch(features=trainFeatures, labels=trainLabels, weights=trainWeighting,
                                            featureType=featureType, dataTask=dataTask, verbose=verbose)
    checkFeaturesCombined, checkLabelsCombined, checkWeightsCombined \
        = coordinate_combine_data_for_batch(features=checkFeatures, labels=checkLabels, weights=checkWeighting,
                                            featureType=featureType, dataTask=dataTask, verbose=verbose)

    # Bestimme gewichteten Anfangs-Val-Loss des untrainierten Modells

    docu = {"activateDocu": False}

    startError = Evaluate_Nets(model=model, features=checkFeatures, labels=checkLabels, weights=checkWeighting, featureType=featureType,
                               dataTask=dataTask, alsoReturnMetrics=True, batchSize=batchSize, docu=docu)

    startError = {f'val_{k}': v for k, v in startError.items()}  # Anhängen von "val" vorne an die Dict-Keys

    if verbose == True:
        print("Start-Val-Fehler des untrainierten Modells=" + str(startError["val_loss"]))


    if earlyStoppingYesNo == True:  # Early Stopping

        # Early Stopping initialisieren
        earlyStopping = CustomEarlyStopping(monitor='val_loss', patience=earlyStoppingEpochs,
                                             restore_best_weights=False,
                                             initial_val_loss=startError["val_loss"])

        # Eigene Early-Stopping- und Checkpoint-Klassen (Startwert = Validierungsfehler vor dem Training)

        checkpoint = CustomModelCheckpoint(filepath=checkpointFilepath, save_weights_only=True, monitor="val_loss",
                                           mode="min", save_best_only=True,
                                           initial_value_threshold=startError["val_loss"],
                                           verbose=verbose)  # Speichern des besten Modells

        # Trainieren (Gewichte None = ungewichtet)
        history = model.fit(trainFeaturesCombined, trainLabelsCombined, sample_weight=trainWeightsCombined, epochs=trainEpochs,
                            batch_size=batchSize, validation_data=(checkFeaturesCombined, checkLabelsCombined, checkWeightsCombined),
                            verbose=verbose, callbacks=[earlyStopping, checkpoint], shuffle=True)

        # Verläufe von Losses und Metriken auslesen
        ownHistory = history.history  # Verlauf bis zum Abbruch

        # Ergänzen der Werte bei Epoche 0 d. h. untrainiertes Modell
        for key in ownHistory:
            if "val" in key:  # D.h. Validierungsfehler
                ownHistory[key] = [startError[key], *ownHistory[key]]  # Validierungsfehler bei Epoche 0 (untrainiertes Modell)
            else:  # D.h. Trainingsfehler
                ownHistory[key] = [float('NaN'), *ownHistory[key]]  # kein Trainingsfehler bei Epoche 0

        if any(np.isnan(v) for v in ownHistory["val_loss"]):
            warnings.warn("WARNUNG Train_Loop_Batch: NaN-Werte in val_loss-History detektiert (Divergenz im Training). Betroffene Epochen: "
                          + str([i for i, v in enumerate(ownHistory["val_loss"]) if np.isnan(v)]))

        finalEpochs = np.nanargmin(ownHistory["val_loss"])  # NaN wird ignoriert

        # Bestes Modell laden (mit kleinstem Val-Loss)
        model.load_weights(checkpointFilepath)  # bestes Modell laden

        # Loss des geladenen Modells muss dem minimalen Loss entsprechen
        checkLoss = Evaluate_Nets(model=model, features=checkFeatures, labels=checkLabels, weights=checkWeighting,
                                  featureType=featureType, dataTask=dataTask, batchSize=batchSize, docu=docu)

        if verbose == True:
            print("Epoche mit bestem Loss: " + str(finalEpochs))
            print("Loss des geladenen Modells auf die Val-Daten: " + str(checkLoss))
            print("Minimaler Loss - muss gleich sein wie oben: " + str(ownHistory["val_loss"][finalEpochs]))

        if not (are_numbers_identical(checkLoss, ownHistory["val_loss"][finalEpochs], 5) and
                are_numbers_identical(checkLoss, np.nanmin(ownHistory["val_loss"]), 5)):
            raise Exception("Fehler in Early Stopping: Loss des ausgewählten Modells und minimaler Loss stimmen nicht überein!")

    else:  # ohne Early Stopping: feste Epochenzahl

        history = model.fit(trainFeaturesCombined, trainLabelsCombined, sample_weight=trainWeightsCombined, epochs=trainEpochs,
                            batch_size=batchSize, validation_data=(checkFeaturesCombined, checkLabelsCombined, checkWeightsCombined),
                            verbose=verbose, shuffle=True)

        # Verläufe von Losses und Metriken auslesen
        ownHistory = history.history

        # Ergänzen der Werte bei Epoche 0 d. h. untrainiertes Modell
        for key in ownHistory:
            if "val" in key:  # D.h. Validierungsfehler
                ownHistory[key] = [startError[key], *ownHistory[key]]  # Validierungsfehler bei Epoche 0 (untrainiertes Modell)
            else:  # D.h. Trainingsfehler
                ownHistory[key] = [float('NaN'), *ownHistory[key]]  # kein Trainingsfehler bei Epoche 0

        finalEpochs = trainEpochs

    # Plots über den Trainingsverlauf
    if activateDocu == True:
        if earlyStoppingYesNo == True:
            plot_train_history(ownHistory, informationText, pathPlotLoss, finalEpochs, np.nanmin(ownHistory["val_loss"]), saveDataTrue=True)
        else:
            plot_train_history(ownHistory, informationText, pathPlotLoss, saveDataTrue=True)

    # History beim besten Loss abschneiden (nur bei Early Stopping)
    if earlyStoppingYesNo == True:
        for key in ownHistory:
            ownHistory[key] = ownHistory[key][:finalEpochs + 1]  # +1 wegen Epoche 0

        # Prüfen, ob die History korrekt gekürzt ist
        if not are_numbers_identical(checkLoss, ownHistory['val_loss'][-1], 5):
            raise Exception("Fehler in Early Stopping: Beim Abschneiden der Loss Liste ist etwas schief gelaufen!")
        if verbose == True:
            print("Letzter Loss in History - muss gleich sein wie oben: " + str(ownHistory['val_loss'][-1]))

    if earlyStoppingYesNo == True:
        # Checkpoint-Datei löschen
        os.remove(checkpointFilepath)

    # Rückgabe: Netz, History und Anzahl trainierter Epochen
    return model, ownHistory, finalEpochs


# Hilfsfunktionen

def plot_train_history(ownHistory, informationText, path, usedTrainedEpochs=None, minValLoss=None, saveDataTrue=False):
    """
    Plottet die im Training aufgezeichneten Loss- und Metrik-Verläufe.

    Parameter:
    - ownHistory (dict): Loss-/Metrik-Verläufe pro Epoche.
    - informationText (str): Beschreibungstext für den Titel.
    - path (str): Speicherpfad-Präfix der Plotdatei.
    - usedTrainedEpochs (int | None): Anzahl der tatsächlich trainierten Epochen (für Markierung).
    - minValLoss (float | None): Minimaler Validierungsloss (für Markierung).
    - saveDataTrue (bool): Wenn True, werden zusätzlich die History-Daten als .pkl abgelegt.

    Rückgabe:
    - None.
    """

    # Plotten der Loss-Werte

    # NaN-Epochen aus der History ermitteln
    nan_epochs = set()
    for key in ownHistory:
        if isinstance(ownHistory[key], (list, tuple, np.ndarray)):
            for i, v in enumerate(ownHistory[key]):
                if isinstance(v, float) and math.isnan(v):
                    nan_epochs.add(i)
    nan_epochs = sorted(nan_epochs)

    plt.figure(figsize=(10, 10))

    for key in ownHistory: # Alle Keys d.h. alle Loss/Metriken

        # Checken ob "loss" in Key vorkommt
        if "loss" in key: # Wenn vorkommt -> Plotte in erstem Subplot
            plt.subplot(2, 1, 1)
        else:  # sonst Metrik im zweiten Subplot
            plt.subplot(2, 1, 2)

        if isinstance(ownHistory[key], (list, tuple, np.ndarray)):
            epochs = len(ownHistory[key])
        else:
           epochs = 1 
        plt.plot(range(0,epochs), ownHistory[key], label=key, linestyle='-', marker='o', markersize=5)

    # NaN-Epochen als rotes Band einzeichnen
    if nan_epochs:
        for subplot_idx in [1, 2]:
            plt.subplot(2, 1, subplot_idx)
            for ep in nan_epochs:
                plt.axvspan(ep - 0.5, ep + 0.5, color='red', alpha=0.2,
                            label='NaN-Epoche' if ep == nan_epochs[0] else None)

    # Rote Linie bei der gewählten Epoche
    if usedTrainedEpochs != None:
        if minValLoss != None:
            label="sel_epoch_with_minValLoss=" + str(round(minValLoss, 2))
        else:
            label="sel_epoch"
        plt.subplot(2, 1, 1)
        plt.axvline(x=usedTrainedEpochs, label=label, color=(0.5, 0.5, 0.5))
        plt.subplot(2, 1, 2)
        plt.axvline(x=usedTrainedEpochs, label=label, color=(0.5, 0.5, 0.5))

    # Legende
    plt.subplot(2, 1, 1)
    myfct_formate_plot(title='Loss Over Epochs - ' + informationText, xAchsis='Epochs', yAchsis='Loss', positionLegend="upper left")
    plt.subplot(2, 1, 2)
    myfct_formate_plot(title='Metric Over Epochs - ' + informationText, xAchsis='Epochs', yAchsis='Metric', positionLegend="upper left")
    plt.tight_layout()

    if saveDataTrue == True:
        # Plot speichern
        if os.path.exists(path + '.pdf'):  # nichts überschreiben
            raise Exception(f"Datei {path}.pdf existiert bereits!")
        retry_file_op(plt.savefig, path + '.pdf')
        plt.close('all')

        # Daten zum Plot speichern
        pickle_dump_with_retry([ownHistory, informationText, path, usedTrainedEpochs, minValLoss], path + "_Data.pkl")

        # Speichere Informationen in informationText
        with retry_file_op(open, path + "_Info.txt", "x") as f:
            f.write(informationText)


# Eigenes Early Stopping (angepasste Keras-Funktion)

# https://github.com/keras-team/keras/blob/v3.3.3/keras/src/callbacks/early_stopping.py#L10


from keras.src import ops
from keras.src.api_export import keras_export
from keras.src.callbacks.callback import Callback
from keras.src.trainers import compile_utils
from keras.src.utils import io_utils

# Anpassung von EarlyStopping aus Keras 3.3.3 (Copyright The Keras Authors).
# Apache-Lizenz 2.0, siehe LICENSE_Apache-2.0.txt und THIRD_PARTY_NOTICES.md
@keras_export("keras.callbacks.EarlyStopping")
class CustomEarlyStopping(Callback):
    """
    Angepasste Variante des Keras-EarlyStopping-Callbacks für die Standard-Trainings-Schleifen (Train_Loop_Batch).

    Konstruktor-Parameter (Auszug der wichtigsten):
    - monitor (str): Zu überwachende Metrik (Standard: "val_loss").
    - min_delta (float): Mindestverbesserung.
    - patience (int): Gedulds-Epochenanzahl.
    - restore_best_weights (bool): Bestes Modell nach Stopp wiederherstellen.
    - initial_val_loss (float): Initialer Vergleichs-Loss (Keras-Erweiterung).
    """

    """Stop training when a monitored metric has stopped improving.

    Assuming the goal of a training is to minimize the loss. With this, the
    metric to be monitored would be `'loss'`, and mode would be `'min'`. A
    `model.fit()` training loop will check at end of every epoch whether
    the loss is no longer decreasing, considering the `min_delta` and
    `patience` if applicable. Once it's found no longer decreasing,
    `model.stop_training` is marked True and the training terminates.

    The quantity to be monitored needs to be available in `logs` dict.
    To make it so, pass the loss or metrics at `model.compile()`.

    Args:
        monitor: Quantity to be monitored. Defaults to `"val_loss"`.
        min_delta: Minimum change in the monitored quantity to qualify as an
            improvement, i.e. an absolute change of less than min_delta, will
            count as no improvement. Defaults to `0`.
        patience: Number of epochs with no improvement after which training will
            be stopped. Defaults to `0`.
        verbose: Verbosity mode, 0 or 1. Mode 0 is silent, and mode 1 displays
            messages when the callback takes an action. Defaults to `0`.
        mode: One of `{"auto", "min", "max"}`. In `min` mode, training will stop
            when the quantity monitored has stopped decreasing; in `"max"` mode
            it will stop when the quantity monitored has stopped increasing; in
            `"auto"` mode, the direction is automatically inferred from the name
            of the monitored quantity. Defaults to `"auto"`.
        baseline: Baseline value for the monitored quantity. If not `None`,
            training will stop if the model doesn't show improvement over the
            baseline. Defaults to `None`.
        restore_best_weights: Whether to restore model weights from the epoch
            with the best value of the monitored quantity. If `False`, the model
            weights obtained at the last step of training are used. An epoch
            will be restored regardless of the performance relative to the
            `baseline`. If no epoch improves on `baseline`, training will run
            for `patience` epochs and restore weights from the best epoch in
            that set. Defaults to `False`.
        start_from_epoch: Number of epochs to wait before starting to monitor
            improvement. This allows for a warm-up period in which no
            improvement is expected and thus training will not be stopped.
            Defaults to `0`.

    Example:

    >>> callback = keras.callbacks.EarlyStopping(monitor='loss',
    ...                                               patience=3)
    >>> # This callback will stop the training when there is no improvement in
    >>> # the loss for three consecutive epochs.
    >>> model = keras.models.Sequential([keras.layers.Dense(10)])
    >>> model.compile(keras.optimizers.SGD(), loss='mse')
    >>> history = model.fit(np.arange(100).reshape(5, 20), np.zeros(5),
    ...                     epochs=10, batch_size=1, callbacks=[callback],
    ...                     verbose=0)
    >>> len(history.history['loss'])  # Only 4 epochs are run.
    4
    """

    def __init__(
        self,
        monitor="val_loss",
        min_delta=0,
        patience=0,
        verbose=0,
        mode="auto",
        baseline=None,
        restore_best_weights=False,
        start_from_epoch=0,

        initial_val_loss=None, # HINZUGEFÜGT

    ):
        super().__init__()

        self.monitor = monitor
        self.patience = patience
        self.verbose = verbose
        self.baseline = baseline
        self.min_delta = abs(min_delta)
        self.wait = 0
        self.stopped_epoch = 0
        self.restore_best_weights = restore_best_weights
        self.best_weights = None
        self.start_from_epoch = start_from_epoch

        self.initial_val_loss = initial_val_loss # HINZUGEFÜGT
        self.best = initial_val_loss if (initial_val_loss is not None and not math.isnan(initial_val_loss)) else float('inf')
        # HINZUGEFÜGT: Anfangsloss nur übernehmen, wenn plausibel (keine Divergenz), sonst Inf
        if initial_val_loss is not None and math.isnan(initial_val_loss):
            warnings.warn("WARNUNG CustomEarlyStopping: initial_val_loss ist NaN. Verwende inf als Startwert.")

        if mode not in ["auto", "min", "max"]:
            warnings.warn(
                f"EarlyStopping mode {mode} is unknown, fallback to auto mode.",
                stacklevel=2,
            )
            mode = "auto"
        self.mode = mode
        self.monitor_op = None


    def _set_monitor_op(self):
        if self.mode == "min":
            self.monitor_op = ops.less
        elif self.mode == "max":
            self.monitor_op = ops.greater
        else:
            metric_name = self.monitor.removeprefix("val_")
            if metric_name == "loss":
                self.monitor_op = ops.less
            if hasattr(self.model, "metrics"):
                all_metrics = []
                for m in self.model.metrics:
                    if isinstance(
                        m,
                        (
                            compile_utils.CompileMetrics,
                            compile_utils.MetricsList,
                        ),
                    ):
                        all_metrics.extend(m.metrics)
                for m in all_metrics:
                    if m.name == metric_name:
                        if hasattr(m, "_direction"):
                            if m._direction == "up":
                                self.monitor_op = ops.greater
                            else:
                                self.monitor_op = ops.less
        if self.monitor_op is None:
            raise ValueError(
                f"EarlyStopping callback received monitor={self.monitor} "
                "but Keras isn't able to automatically determine whether "
                "that metric should be maximized or minimized. "
                "Pass `mode='max'` in order to do early stopping based "
                "on the highest metric value, or pass `mode='min'` "
                "in order to use the lowest value."
            )
        if self.monitor_op == ops.less:
            self.min_delta *= -1


    def on_train_begin(self, logs=None):
        # Allow instances to be re-used
        self.wait = 0
        self.stopped_epoch = 0
        self.best_weights = None
        self.best_epoch = 0

    def on_epoch_end(self, epoch, logs=None):
        if self.monitor_op is None:
            # Delay setup until the model's metrics are all built
            self._set_monitor_op()

        current = self.get_monitor_value(logs)
        if current is None or epoch < self.start_from_epoch:
            # If no monitor value exists or still in initial warm-up stage.
            return
        if self.restore_best_weights and self.best_weights is None:
            # If best weights were never set,
            # then the current weights are the best.
            self.best_weights = self.model.get_weights()
            self.best_epoch = epoch

        self.wait += 1
        if self._is_improvement(current, self.best):
            self.best = current
            self.best_epoch = epoch
            if self.restore_best_weights:
                self.best_weights = self.model.get_weights()
            # Only restart wait if we beat both the baseline and our previous
            # best.
            if self.baseline is None or self._is_improvement(
                current, self.baseline
            ):
                self.wait = 0
            return

        if self.wait >= self.patience and epoch >= 0: # ANGEPASST/HINZUGEFÜGT
            # Patience has been exceeded: stop training
            self.stopped_epoch = epoch
            self.model.stop_training = True

    def on_train_end(self, logs=None):
        if self.stopped_epoch > 0 and self.verbose > 0:
            io_utils.print_msg(
                f"Epoch {self.stopped_epoch + 1}: early stopping"
            )
        if self.restore_best_weights and self.best_weights is not None:
            if self.verbose > 0:
                io_utils.print_msg(
                    "Restoring model weights from "
                    "the end of the best epoch: "
                    f"{self.best_epoch + 1}."
                )
            self.model.set_weights(self.best_weights)

    def get_monitor_value(self, logs):
        logs = logs or {}
        monitor_value = logs.get(self.monitor)
        if monitor_value is None:
            warnings.warn(
                (
                    f"Early stopping conditioned on metric `{self.monitor}` "
                    "which is not available. "
                    f"Available metrics are: {','.join(list(logs.keys()))}"
                ),
                stacklevel=2,
            )
        return monitor_value

    def _is_improvement(self, monitor_value, reference_value):
        return self.monitor_op(monitor_value - self.min_delta, reference_value)

# Eigener ModelCheckpoint (angepasste Keras-Funktion)

# https://github.com/keras-team/keras/blob/v3.3.3/keras/src/callbacks/model_checkpoint.py#L14

import os
import re

from keras.src import backend
from keras.src.api_export import keras_export
from keras.src.callbacks.callback import Callback
from keras.src.utils import file_utils


# Anpassung von ModelCheckpoint aus Keras 3.3.3 (Copyright The Keras Authors).
# Apache-Lizenz 2.0, siehe LICENSE_Apache-2.0.txt und THIRD_PARTY_NOTICES.md
@keras_export("keras.callbacks.ModelCheckpoint")
class CustomModelCheckpoint(Callback):
    """
    Angepasste Variante des Keras-ModelCheckpoint-Callbacks.

    Konstruktor-Parameter (Auszug der wichtigsten):
    - filepath (str): Speicherpfad für die Checkpoint-Datei (endet auf ".keras" oder
      ".weights.h5").
    - monitor (str): Zu überwachende Metrik.
    - save_best_only (bool): Nur das bisher beste Modell speichern.
    - save_weights_only (bool): Nur Gewichte, nicht das komplette Modell speichern.
    - save_freq (str | int): "epoch" oder Batch-Intervall.
    - initial_value_threshold (float | None): Initialer Schwellenwert für den Best-Loss-
      Vergleich (Keras-Erweiterung).
    """

    """Callback to save the Keras model or model weights at some frequency.

    `ModelCheckpoint` callback is used in conjunction with training using
    `model.fit()` to save a model or weights (in a checkpoint file) at some
    interval, so the model or weights can be loaded later to continue the
    training from the state saved.

    A few options this callback provides include:

    - Whether to only keep the model that has achieved the "best performance" so
      far, or whether to save the model at the end of every epoch regardless of
      performance.
    - Definition of "best"; which quantity to monitor and whether it should be
      maximized or minimized.
    - The frequency it should save at. Currently, the callback supports saving
      at the end of every epoch, or after a fixed number of training batches.
    - Whether only weights are saved, or the whole model is saved.

    Example:

    ```python
    model.compile(loss=..., optimizer=...,
                  metrics=['accuracy'])

    EPOCHS = 10
    checkpointFilepath = '/tmp/ckpt/checkpoint.model.keras'
    model_checkpoint_callback = keras.callbacks.ModelCheckpoint(
        filepath=checkpointFilepath,
        monitor='val_accuracy',
        mode='max',
        save_best_only=True)

    # Model is saved at the end of every epoch, if it's the best seen so far.
    model.fit(epochs=EPOCHS, callbacks=[model_checkpoint_callback])

    # The model (that are considered the best) can be loaded as -
    keras.models.load_model(checkpointFilepath)

    # Alternatively, one could checkpoint just the model weights as -
    checkpointFilepath = '/tmp/ckpt/checkpoint.weights.h5'
    model_checkpoint_callback = keras.callbacks.ModelCheckpoint(
        filepath=checkpointFilepath,
        save_weights_only=True,
        monitor='val_accuracy',
        mode='max',
        save_best_only=True)

    # Model weights are saved at the end of every epoch, if it's the best seen
    # so far.
    model.fit(epochs=EPOCHS, callbacks=[model_checkpoint_callback])

    # The model weights (that are considered the best) can be loaded as -
    model.load_weights(checkpointFilepath)
    ```

    Args:
        filepath: string or `PathLike`, path to save the model file.
            `filepath` can contain named formatting options,
            which will be filled the value of `epoch` and keys in `logs`
            (passed in `on_epoch_end`).
            The `filepath` name needs to end with `".weights.h5"` when
            `save_weights_only=True` or should end with `".keras"` when
            checkpoint saving the whole model (default).
            For example:
            if `filepath` is `"{epoch:02d}-{val_loss:.2f}.keras"`, then the
            model checkpoints will be saved with the epoch number and the
            validation loss in the filename. The directory of the filepath
            should not be reused by any other callbacks to avoid conflicts.
        monitor: The metric name to monitor. Typically the metrics are set by
            the `Model.compile` method. Note:
            * Prefix the name with `"val_"` to monitor validation metrics.
            * Use `"loss"` or `"val_loss"` to monitor the model's total loss.
            * If you specify metrics as strings, like `"accuracy"`, pass the
                same string (with or without the `"val_"` prefix).
            * If you pass `metrics.Metric` objects, `monitor` should be set to
                `metric.name`
            * If you're not sure about the metric names you can check the
                contents of the `history.history` dictionary returned by
                `history = model.fit()`
            * Multi-output models set additional prefixes on the metric names.
        verbose: Verbosity mode, 0 or 1. Mode 0 is silent, and mode 1
            displays messages when the callback takes an action.
        save_best_only: if `save_best_only=True`, it only saves when the model
            is considered the "best" and the latest best model according to the
            quantity monitored will not be overwritten. If `filepath` doesn't
            contain formatting options like `{epoch}` then `filepath` will be
            overwritten by each new better model.
        mode: one of {`"auto"`, `"min"`, `"max"`}. If `save_best_only=True`, the
            decision to overwrite the current save file is made based on either
            the maximization or the minimization of the monitored quantity.
            For `val_acc`, this should be `"max"`, for `val_loss` this should be
            `"min"`, etc. In `"auto"` mode, the mode is set to `"max"` if the
            quantities monitored are `"acc"` or start with `"fmeasure"` and are
            set to `"min"` for the rest of the quantities.
        save_weights_only: if `True`, then only the model's weights will be
            saved (`model.save_weights(filepath)`), else the full model is
            saved (`model.save(filepath)`).
        save_freq: `"epoch"` or integer. When using `"epoch"`, the callback
            saves the model after each epoch. When using integer, the callback
            saves the model at end of this many batches. If the `Model` is
            compiled with `steps_per_execution=N`, then the saving criteria will
            be checked every Nth batch. Note that if the saving isn't aligned to
            epochs, the monitored metric may potentially be less reliable (it
            could reflect as little as 1 batch, since the metrics get reset
            every epoch). Defaults to `"epoch"`.
        initial_value_threshold: Floating point initial "best" value of the
            metric to be monitored. Only applies if `save_best_value=True`. Only
            overwrites the model weights already saved if the performance of
            current model is better than this value.
    """

    def __init__(
        self,
        filepath,
        monitor="val_loss",
        verbose=0,
        save_best_only=False,
        save_weights_only=False,
        mode="auto",
        save_freq="epoch",
        initial_value_threshold=None,
    ):
        super().__init__()
        self.monitor = monitor
        self.verbose = verbose
        self.filepath = file_utils.path_to_string(filepath)
        self.save_best_only = save_best_only
        self.save_weights_only = save_weights_only
        self.save_freq = save_freq
        self._batches_seen_since_last_saving = 0
        self._last_batch_seen = 0
        self.best = initial_value_threshold if (initial_value_threshold is not None and not math.isnan(initial_value_threshold)) else np.Inf
        # HINZUGEFÜGT: Anfangsloss nur übernehmen, wenn plausibel (keine Divergenz), sonst Inf
        if initial_value_threshold is not None and math.isnan(initial_value_threshold):
            warnings.warn("WARNUNG CustomModelCheckpoint: initial_value_threshold ist NaN. Verwende Inf als Startwert.")

        if mode not in ["auto", "min", "max"]:
            warnings.warn(
                f"ModelCheckpoint mode '{mode}' is unknown, "
                "fallback to auto mode.",
                stacklevel=2,
            )
            mode = "auto"

        if mode == "min":
            self.monitor_op = np.less
            if self.best is None:
                self.best = np.Inf
        elif mode == "max":
            self.monitor_op = np.greater
            if self.best is None:
                self.best = -np.Inf
        else:
            if "acc" in self.monitor or self.monitor.startswith("fmeasure"):
                self.monitor_op = np.greater
                if self.best is None:
                    self.best = -np.Inf
            else:
                self.monitor_op = np.less
                if self.best is None:
                    self.best = np.Inf

        if self.save_freq != "epoch" and not isinstance(self.save_freq, int):
            raise ValueError(
                f"Unrecognized save_freq: {self.save_freq}. "
                "Expected save_freq are 'epoch' or integer values"
            )

        if save_weights_only:
            if not self.filepath.endswith(".weights.h5"):
                raise ValueError(
                    "When using `save_weights_only=True` in `ModelCheckpoint`"
                    ", the filepath provided must end in `.weights.h5` "
                    "(Keras weights format). Received: "
                    f"filepath={self.filepath}"
                )
        else:
            if not self.filepath.endswith(".keras"):
                raise ValueError(
                    "The filepath provided must end in `.keras` "
                    "(Keras model format). Received: "
                    f"filepath={self.filepath}"
                )


    def on_train_batch_end(self, batch, logs=None):
        if self._should_save_on_batch(batch):
            self._save_model(epoch=self._current_epoch, batch=batch, logs=logs)

    def on_epoch_begin(self, epoch, logs=None):  # vor jeder Epoche
        self._current_epoch = epoch

        if epoch == 0:  # HINZUGEFÜGT: Gewichte des untrainierten Modells speichern
            filepath = self._get_file_path(epoch=epoch-1, batch=None, logs=logs)  # HINZUGEFÜGT
            retry_file_op(self.model.save_weights, filepath, overwrite=True)  # HINZUGEFÜGT

    def on_epoch_end(self, epoch, logs=None):  # am Ende jeder Epoche
        if self.save_freq == "epoch":
            self._save_model(epoch=epoch, batch=None, logs=logs)

    def _should_save_on_batch(self, batch):
        """Handles batch-level saving logic, supports steps_per_execution."""
        if self.save_freq == "epoch":
            return False
        if batch <= self._last_batch_seen:  # New epoch.
            add_batches = batch + 1  # batches are zero-indexed.
        else:
            add_batches = batch - self._last_batch_seen
        self._batches_seen_since_last_saving += add_batches
        self._last_batch_seen = batch

        if self._batches_seen_since_last_saving >= self.save_freq:
            self._batches_seen_since_last_saving = 0
            return True
        return False

    def _save_model(self, epoch, batch, logs):
        """Saves the model.

        Args:
            epoch: the epoch this iteration is in.
            batch: the batch this iteration is in. `None` if the `save_freq`
                is set to `"epoch"`.
            logs: the `logs` dict passed in to `on_batch_end` or `on_epoch_end`.
        """
        logs = logs or {}

        filepath = self._get_file_path(epoch, batch, logs)
        # Create host directory if it doesn't exist.
        dirname = os.path.dirname(filepath)
        if dirname and not file_utils.exists(dirname):
            file_utils.makedirs(dirname)

        try:
            if self.save_best_only:
                current = logs.get(self.monitor)
                if current is None:
                    warnings.warn(
                        f"Can save best model only with {self.monitor} "
                        "available, skipping.",
                        stacklevel=2,
                    )
                elif (
                    isinstance(current, np.ndarray)
                    or backend.is_tensor(current)
                ) and len(current.shape) > 0:
                    warnings.warn(
                        "Can save best model only when `monitor` is "
                        f"a scalar value. Received: {current}. "
                        "Falling back to `save_best_only=False`."
                    )
                    retry_file_op(self.model.save, filepath, overwrite=True)
                else:
                    if self.monitor_op(current, self.best):
                        if self.verbose > 0:
                            io_utils.print_msg(
                                f"\nEpoch {epoch + 1}: {self.monitor} "
                                "improved "
                                f"from {self.best:.5f} to {current:.5f}, "
                                f"saving model to {filepath}"
                            )
                        self.best = current
                        if self.save_weights_only:
                            retry_file_op(self.model.save_weights, filepath, overwrite=True)
                        else:
                            retry_file_op(self.model.save, filepath, overwrite=True)
                    else:
                        if self.verbose > 0:
                            io_utils.print_msg(
                                f"\nEpoch {epoch + 1}: "
                                f"{self.monitor} did not improve "
                                f"from {self.best:.5f}"
                            )
            else:
                if self.verbose > 0:
                    io_utils.print_msg(
                        f"\nEpoch {epoch + 1}: saving model to {filepath}"
                    )
                if self.save_weights_only:
                    retry_file_op(self.model.save_weights, filepath, overwrite=True)
                else:
                    retry_file_op(self.model.save, filepath, overwrite=True)
        except IsADirectoryError:  # h5py 3.x
            raise IOError(
                "Please specify a non-directory filepath for "
                "ModelCheckpoint. Filepath used is an existing "
                f"directory: {filepath}"
            )
        except IOError as e:  # h5py 2.x
            # `e.errno` appears to be `None` so checking the content of
            # `e.args[0]`.
            if "is a directory" in str(e.args[0]).lower():
                raise IOError(
                    "Please specify a non-directory filepath for "
                    "ModelCheckpoint. Filepath used is an existing "
                    f"directory: f{filepath}"
                )
            # Re-throw the error for any other causes.
            raise e

    def _get_file_path(self, epoch, batch, logs):
        """Returns the file path for checkpoint."""

        try:
            # `filepath` may contain placeholders such as
            # `{epoch:02d}`,`{batch:02d}` and `{mape:.2f}`. A mismatch between
            # logged metrics and the path's placeholders can cause formatting to
            # fail.
            if batch is None or "batch" in logs:
                file_path = self.filepath.format(epoch=epoch + 1, **logs)
            else:
                file_path = self.filepath.format(
                    epoch=epoch + 1, batch=batch + 1, **logs
                )
        except KeyError as e:
            raise KeyError(
                f'Failed to format this callback filepath: "{self.filepath}". '
                f"Reason: {e}"
            )
        return file_path

    def _checkpoint_exists(self, filepath):
        """Returns whether the checkpoint `filepath` refers to exists."""
        return file_utils.exists(filepath)

    def _get_most_recently_modified_file_matching_pattern(self, pattern):
        """Returns the most recently modified filepath matching pattern.

        In the rare case where there are more than one pattern-matching file
        having the same modified time that is most recent among all, return the
        filepath that is largest (by `>` operator, lexicographically using the
        numeric equivalents). This provides a tie-breaker when multiple files
        are most recent. Note that a larger `filepath` can sometimes indicate a
        later time of modification (for instance, when epoch/batch is used as
        formatting option), but not necessarily (when accuracy or loss is used).
        The tie-breaker is put in the logic as best effort to return the most
        recent, and to avoid undeterministic result.

        Modified time of a file is obtained with `os.path.getmtime()`.

        This utility function is best demonstrated via an example:

        ```python
        file_pattern = 'batch{batch:02d}epoch{epoch:02d}.keras'
        test_dir = self.get_temp_dir()
        path_pattern = os.path.join(test_dir, file_pattern)
        file_paths = [
            os.path.join(test_dir, file_name) for file_name in
            ['batch03epoch02.keras',
             'batch02epoch02.keras', 'batch01epoch01.keras']
        ]
        for file_path in file_paths:
            # Write something to each of the files
            ...
        self.assertEqual(
            _get_most_recently_modified_file_matching_pattern(path_pattern),
            file_paths[-1])
        ```

        Args:
            pattern: The file pattern that may optionally contain python
                placeholder such as `{epoch:02d}`.

        Returns:
            The most recently modified file's full filepath matching `pattern`.
            If `pattern` does not contain any placeholder, this returns the
            filepath that exactly matches `pattern`. Returns `None` if no match
            is found.
        """
        dir_name = os.path.dirname(pattern)
        base_name = os.path.basename(pattern)
        base_name_regex = "^" + re.sub(r"{.*}", r".*", base_name) + "$"

        latest_mod_time = 0
        file_path_with_latest_mod_time = None
        n_file_with_latest_mod_time = 0
        file_path_with_largest_file_name = None

        if file_utils.exists(dir_name):
            for file_name in os.listdir(dir_name):
                # Only consider if `file_name` matches the pattern.
                if re.match(base_name_regex, file_name):
                    file_path = os.path.join(dir_name, file_name)
                    mod_time = os.path.getmtime(file_path)
                    if (
                        file_path_with_largest_file_name is None
                        or file_path > file_path_with_largest_file_name
                    ):
                        file_path_with_largest_file_name = file_path
                    if mod_time > latest_mod_time:
                        latest_mod_time = mod_time
                        file_path_with_latest_mod_time = file_path
                        # In the case a file with later modified time is found,
                        # reset the counter for the number of files with latest
                        # modified time.
                        n_file_with_latest_mod_time = 1
                    elif mod_time == latest_mod_time:
                        # In the case a file has modified time tied with the
                        # most recent, increment the counter for the number of
                        # files with latest modified time by 1.
                        n_file_with_latest_mod_time += 1

        if n_file_with_latest_mod_time == 1:
            # Return the sole file that has most recent modified time.
            return file_path_with_latest_mod_time
        else:
            # If there are more than one file having latest modified time,
            # return the file path with the largest file name.
            return file_path_with_largest_file_name

