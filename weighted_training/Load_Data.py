"""
Autor: Marcel Braig
Version: 5.0
Datum: 14.12.2026
Funktionen zum Einlesen der Datensätze (Filter, Lager) aus Pickle-Dateien
und zum Plotten der eingelesenen Daten.
"""

# Bibliotheken einladen

# Standard Bibliotheken
import os
import pickle
import numpy as np
import pandas as pd
import itertools
import warnings
from pathlib import Path
from collections import Counter

# Eigene Bibliotheken
import sys
from py_plot import myfct_plot_grouped_timeseries, myfct_plot_grouped_datapoints, myfct_plot_grouped_timeseries_in_subplots
from Helper_Functions import pickle_load_with_retry


def Load_Filter(dataset, selectedDomainNames, howManySeriesPerDomain, featureIntegrationDomainLabels, directory, selectedData):
    """
    Lädt die Filter-Datensätze (HSE-Filterprüfstand) aus einer Pickle-Datei und stellt sie als Dictionary bereit.

    Parameter:
    - dataset (str): Name der Pickle-Datei mit den Filterdaten (ohne Endung), z. B. "Filter".
    - selectedDomainNames (list[str]): Liste der gewünschten Domänen (Blendentypen), die geladen werden
      sollen.
    - howManySeriesPerDomain (int): Maximale Anzahl an Zeitreihen pro Domäne, die übernommen wird.
    - featureIntegrationDomainLabels (bool): Wenn False, wird das Feature "Orifice" (Domänenlabel) aus den
      Features entfernt.
    - directory (str): Zielordner für die generierten Datenplots.
    - selectedData (str): Name des aktuellen Datensatzes (z. B. "Filter") für Speicherpfade und Beschriftung.

    Rückgabe:
    - database (dict): Dictionary mit den geladenen Daten ("signalPy", "signalNamesPy", "labelPy", "namePy",
      "domainPy", "data").
    """

    # Daten aus dem Ordner Data laden
    dirname = os.path.dirname(__file__) # Absoluter Pfad des aktuellen Skripts
    filePathAbsolut = os.path.join(dirname, 'Data/Filter/' + dataset + ".pkl")

    signalPy, labelPy, namePy, parameterPy, signalNamesPy = pickle_load_with_retry(filePathAbsolut)

    # Entfernen der Domänenlabels (Blendentyp, Spalte ganz hinten) aus Features
    if featureIntegrationDomainLabels == False:
        featureSelection = ~(signalNamesPy == "Orifice")
        signalNamesPy = signalNamesPy[ ~(signalNamesPy == "Orifice") ]
        for x in range(signalPy.shape[0]): 
            signalPy[x] = signalPy[x][:, featureSelection]

    # Daten gesammelt

    # Alle Einträge in Gleitkommazahlen umwandeln
    for numIt in range(labelPy.shape[0]):
        signalPy[numIt] = signalPy[numIt].astype(float)
        labelPy[numIt] = labelPy[numIt].astype(float)

    # Domänen auswählen
    indices = []
    for curDomain in selectedDomainNames:
        curIndices = [i for i, string in enumerate(parameterPy[:,0]) if string in curDomain]
        indices = indices + curIndices[0:howManySeriesPerDomain]
    indices.sort()

    if len(indices) != len(labelPy):
        warnings.warn("Achtung, es werden nicht alle Messungen in der Datei genutzt! Das macht an" +
                      " sich erstmal nichts aus. Allerdings sobald Ähnlichkeitsgewichte genutzt werden, führt es zu" +
                      " Unstimmigkeiten, da zur Berechnung der Ähnlichkeitsdistanzmatrizen alle Elemente in der Datei"
                      " genutzt wurden!")


    database = {
                "signalPy": np.take(signalPy, indices), # Features
                "signalNamesPy": signalNamesPy, # Namen der Features
                "labelPy": np.take(labelPy, indices), # RUL-Label
                "namePy": np.take(namePy, indices), # Namen der Messungen
                "domainPy": np.take(parameterPy[:,0], indices), # Parameter der Systemtypen
                "data": selectedData,  # Name der genutzten Daten
                }


    # Zeit und Differenzdruck (nicht normiert) plotten
    timeTemp = []
    signalTemp = []
    for i in range( len(database["signalPy"]) ): # Herauspicken der Zeit und Differenzdruckwerte
        timeTemp.append( database["signalPy"][i][:,signalNamesPy == "Time"] )
        signalTemp.append( database["signalPy"][i][:,signalNamesPy == "mean_Differential_Pressure"] )

    myfct_plot_grouped_timeseries(x=timeTemp, y=signalTemp, group=database["domainPy"], title="Filter loading data",
                                  xAchsis="Time in s", yAchsis="Differential pressure in Pa", positionLegend="lower right",
                                  figsize=(10,5), safePath=os.path.join(Path().resolve(), directory + "/plottedData_"+ database["data"]),
                                  saveDataTrue=True)

    # Plotten aller Features
    for numSignal in database["signalNamesPy"]:
        if numSignal != "Time":
            timeTemp = []
            signalTemp = []
            for i in range( len(database["signalPy"]) ): # Herauspicken der Zeit und ... Werte
                timeTemp.append( database["signalPy"][i][:,signalNamesPy == "Time"] )
                signalTemp.append( database["signalPy"][i][:,signalNamesPy == numSignal] )

            myfct_plot_grouped_timeseries(x=timeTemp, y=signalTemp, group=database["domainPy"], title="Filter loading data",
                                          xAchsis="Time in s", yAchsis=numSignal, positionLegend="lower right", figsize=(10,5),
                                          safePath=os.path.join(Path().resolve(), directory + "/plottedData_"+ database["data"] + "_" + numSignal),
                                          saveDataTrue=True)

    # Plotten der Labels, d. h. RUL Werte
    timeTemp = []
    for i in range( len(database["signalPy"]) ): # Herauspicken der Zeit und ... Werte
        timeTemp.append( database["signalPy"][i][:,signalNamesPy == "Time"] )
    signalTemp =  database["labelPy"].tolist()
    # Zusammen über alle Domänen
    myfct_plot_grouped_timeseries(x=timeTemp, y=signalTemp, group=database["domainPy"], title="Filter loading data",
                                  xAchsis="Time in s", yAchsis="RUL", positionLegend="lower right", figsize=(10,5),
                                  safePath=os.path.join(Path().resolve(), directory + "/plottedData_"+ database["data"] + "_" + "RUL"),
                                  saveDataTrue=True)
    # Einzeln für jede Domäne
    for curDomain in np.unique( database["domainPy"] ):

        curIndices = database["domainPy"] == curDomain
        curIndices = np.where(curIndices)[0]

        curTimeTemp = [timeTemp[i] for i in curIndices]
        curSignalTemp = [signalTemp[i] for i in curIndices]
        curGroup = [database["domainPy"][i] for i in curIndices]

        myfct_plot_grouped_timeseries(x=curTimeTemp, y=curSignalTemp, group=curGroup,
                                      title="Filter loading data, domain: " + curDomain,
                                      xAchsis="Time in s", yAchsis="RUL", positionLegend="lower right", figsize=(10, 5),
                                      safePath=os.path.join(Path().resolve(), directory + "/plottedData_" + database[
                                          "data"] + "_" + "RUL_domain-" + curDomain),
                                      saveDataTrue=True)

    return database


def Load_Bearing(dataset, selectedSpeedNames, selectedForceNames, howManyMeasuresPerOperForReal,
                featureIntegrationDomainLabels, featureType, directory, selectedData):
    """
    Lädt die Lager-Datensätze (HSE-Wälzlagerprüfstände) aus einer Pickle-Datei.

    Parameter:
    - dataset (str): Name der Pickle-Datei mit den Lagerdaten (ohne Endung).
    - selectedSpeedNames (list[str]): Liste der zu nutzenden Drehzahlstufen.
    - selectedForceNames (list[str]): Liste der zu nutzenden Kraftstufen (in mm-Schreibweise zur Auswahl,
      in den Features wird das Kraftlevel ab 1 verwendet).
    - howManyMeasuresPerOperForReal (int): Anzahl der Realdaten-Messungen pro Lager-/Betriebskombination.
    - featureIntegrationDomainLabels (bool): Wenn False, werden Domänen-Identifikations-Features
      ("NU204", "STO20") entfernt.
    - featureType (str): "Points" oder "TimeSeries".
    - directory (str): Zielordner für die generierten Datenplots.
    - selectedData (str): Name des aktuellen Datensatzes für Speicherpfade und Beschriftung.

    Rückgabe:
    - database (dict): Dictionary mit den geladenen Daten und zusätzlichem Eintrag "operationSettingsPy"
      (Drehzahl_Kraftlevel-Kombination je Messung).
    """

    # Daten aus dem Ordner Data laden
    dirname = os.path.dirname(__file__)
    filePathAbsolut = os.path.join(dirname, "Data/Bearing/" + dataset + ".pkl")

    signalPy, labelPy, namePy, parameterPy, signalNamesPy = pickle_load_with_retry(filePathAbsolut)

    # Parameter als Strings
    parameterPy = parameterPy.astype(str) # Wandeln der Datentypen in Strings

    # Entfernen der Domänenlabels (Lagertyp, vier letzte Spalten) aus Features
    if featureIntegrationDomainLabels == False:
        featureSelection = ~np.logical_or(["NU204" in e for e in signalNamesPy], ["STO20" in e for e in signalNamesPy])
            # Features mit "NU204" bzw. "STO20" kennzeichnen die Lager-Prüfstand-Kombination
        if featureType == "Points":
                signalPy = signalPy[:, featureSelection]
        elif featureType == "TimeSeries":
            for x in range(signalPy.shape[0]): 
                signalPy[x] = signalPy[x][:, featureSelection]
        signalNamesPy = signalNamesPy[featureSelection]

    # Daten gesammelt

    # Alle Einträge in Gleitkommazahlen umwandeln
    for numIt in range(labelPy.shape[0]):
        signalPy[numIt] = signalPy[numIt].astype(float)


    bearingTypes = sorted( set(parameterPy[:,0]) ) # Lagertypen
    faultTypes = sorted( set(str(item) for item in labelPy) ) # Schadenstypen

    # Für jede mögliche Kombination ...
    combinations = list(itertools.product(bearingTypes, selectedSpeedNames, selectedForceNames, faultTypes)) # jede Kombination

    indices = []
    for com in combinations: # Picke für jede Kombination heraus
        # Alle Indizes der aktuellen Kombination (Auswahl über die mm-Angabe, Feature = Kraftlevel ab 1)
        curIdx = [ i for i, string in enumerate(np.concatenate((parameterPy, labelPy.reshape(-1, 1)), axis=1))
                   if ( string[0] == com[0] and string[1] == com[1] and string[3] == com[2] and string[4] == com[3] ) ]

        # Wähle die vorgegebene Anzahl an Daten aus
        howManyMeasuresPerOper = howManyMeasuresPerOperForReal
        if len(curIdx) < howManyMeasuresPerOper:
            warnings.warn("ACHTUNG: Bei der Kombination: " + ",".join(com) + " ist die vorgegebene Anzahl an auszuwählenden" +
                           "Elementen (" + str(howManyMeasuresPerOper) + ") größer als die Anzahl existierender Elemente (" +
                           str(len(curIdx)) +"). Wähle daher nur so viele wie verfügbar. Bitte prüfen, ob das ok ist!")
        if len(curIdx) > howManyMeasuresPerOper:
            warnings.warn("ACHTUNG: Bei der Kombination: " + ",".join(com) + " existieren mehr Elemente in den Daten (" +
                          str(len(curIdx)) + ") als auszuwählen sind (" + str(howManyMeasuresPerOper) + "). Das macht an" +
                          " sich erstmal nichts aus. Allerdings sobald Ähnlichkeitsgewichte genutzt werden, führt es zu" +
                          " Unstimmigkeiten, da zur Berechnung der Ähnlichkeitsdistanzmatrizen alle Elemente in der Datei"
                          " genutzt wurden!")

        indices = indices + curIdx[:howManyMeasuresPerOper]  # die ersten howManyMeasuresPerOper Indizes

    # Prüfe, ob Indexe mehrmals vorkommen (darf nicht sein)
    counter = Counter(indices)
    for number, count in counter.items():
        if count > 1:
            raise Exception(f"Number {number} occurs {count} times.")

    # Auswahl
    database = {
                "signalPy": np.take(signalPy, indices, axis=0), # Features
                "signalNamesPy": signalNamesPy, # Namen der Features
                "labelPy": np.take(labelPy, indices), # RUL-Label
                "namePy": np.take(namePy, indices), # Namen der Messungen
                "domainPy": np.take(parameterPy[:,0], indices), # Parameter der Systemtypen
                "data": selectedData, # Name genutzte Daten (Filter, Bearing, ...)
                }
    # Betriebsbedingungen (Drehzahl_Kraftlevel) je Messung für die Datenaufteilung
    database["operationSettingsPy"] = np.array( [a + "_" + b for a, b in zip(parameterPy[:,1], parameterPy[:,2])] )
    database["operationSettingsPy"] = np.take(database["operationSettingsPy"], indices)


    # Wenn Punktdaten
    if featureType == "Points":
        # Umwandlung von Schadenstypen in Zahlen
        y = {}
        y["names"]=database["labelPy"]
        transferCategorical = pd.Categorical(y["names"])
        y["index"] = transferCategorical.codes
        y["categories"] = transferCategorical.categories
        # Umwandeln von Lagertypen in kleine Zahlen (für Versatz bei Plot)
        dy = {}
        dy["names"]=database["domainPy"]
        transferCategorical = pd.Categorical(dy["names"])
        dy["index"] = (transferCategorical.codes + 1) / 10
        dy["categories"] = transferCategorical.categories
        # Addieren für y-Achse
        plotY = y["index"] + dy["index"]

        # Plotten aller Features
        for numSignal in database["signalNamesPy"]:
            myfct_plot_grouped_datapoints(x=database["signalPy"][:,signalNamesPy == numSignal], y=plotY, group=database["domainPy"],
                                          title="Bearing data", xAchsis=numSignal, yAchsis="Schadenstyp"+str(y["categories"].to_numpy()),
                                          positionLegend="lower right", figsize=(10,5),
                                          safePath=os.path.join(Path().resolve(), directory + "/plottedData_"+ database["data"] + "_" + numSignal),
                                          saveDataTrue=True)

    # Wenn Zeitreihen
    elif featureType == "TimeSeries":
        # Längen der Datensätze (zur Wahl der Hyperparameter)
        lengthes = []
        for i in range (database["signalPy"].size):
            lengthes.append( database["signalPy"][i].shape[0] )
        print("Minimale Länge: ", min(lengthes))
        print("Maximale Länge: ", max(lengthes))

        # Plotten aller Features
        for numSignal in database["signalNamesPy"]: # Für alle Features ...
            if numSignal != "ZeitVibration_s": # ... außer Zeit
                for domainType in np.unique( database["domainPy"] ): # Für alle Domänen
                    curDomain = database["domainPy"]  == domainType
                    curDomain = np.where(curDomain)[0]
                    timeTemp = []
                    signalTemp = []
                    for i in curDomain: # Herauspicken der Zeit und ... Werte
                        timeTemp.append( database["signalPy"][i][:,signalNamesPy == "ZeitVibration_s"] )
                        signalTemp.append( database["signalPy"][i][:,signalNamesPy == numSignal] )

                    myfct_plot_grouped_timeseries_in_subplots(x=timeTemp, y=signalTemp, group=database["labelPy"][curDomain],
                                                              subTitle="Bearing data", mainTitle=domainType, xAchsis="Time in s",
                                                              yAchsis=numSignal, positionLegend="lower right", figsize=(10,5),
                                                              safePath=os.path.join(Path().resolve(), directory + "/plottedData_"+
                                                                                    database["data"] + "_" + numSignal + "_" + domainType),
                                                              saveDataTrue=True)

    return database

