"""
Autoren: Marcel Braig
Version: 3.0
Datum: 14.12.2026
Verschiedenste Plot-Funktionen
"""

import seaborn as sns
import numpy as np
import matplotlib
matplotlib.use('Agg')  # nicht-interaktives Backend
import matplotlib.pyplot as plt
import pandas as pd
from collections import Counter
import pickle
import os

def myfct_plot_grouped_timeseries(x, y, group, title=None, xAchsis=None, yAchsis=None, positionLegend=None,
                                  figsize = (5, 5), safePath=None, saveDataTrue=False):

    # Plottet Zeitreihen, wobei zusammengehörige Zeitreihen in derselben Farbe dargestellt werden und nur einmal in der Legende auftauchen

    # Input:
    # - x: Liste bestehend aus float-Arrays mit den x-Werten der Zeitreihen
    # - y: Liste bestehend aus float-Arrays mit den y-Werten der Zeitreihen
    # - group: Array of object mit Gruppenzugehörigkeit der Zeitreihen (z. B. Strings). Die Zeitreihen mit denselben Einträgen gehören zusammen
    # - title, xAchsis, yAchsis: Beschriftungen Titel und Achsen
    # - positionLegend: Position der Legende (z. B. "upper left")
    # - figsize: Fenstergröße
    # - safePath: Pfad, unter dem der Plot gespeichert werden soll

    # Farbpalette
    sns.palplot(sns.color_palette("Set2", 20))
    # Unique Kategorien in group
    groupLabels = np.unique(group)
    # Liste der RGB-Tripletts
    rgbValues = sns.color_palette("Set2", len(groupLabels))
    # Map label to RGB
    colorMap = dict(zip(groupLabels, rgbValues))
    group = pd.Series(group)
    c=group.map(colorMap) # Farbwerte

    # Plotten
    plt.figure(figsize = figsize)
    legendPlotted = []
    for i in range(len(group)):
        if group[i] not in legendPlotted:
            plt.plot( x[i], y[i], color=c[i], label=group[i] ) 
            legendPlotted.append(group[i])
        else:
            plt.plot( x[i], y[i], color=c[i]) 

    myfct_formate_plot(title=title, xAchsis=xAchsis, yAchsis=yAchsis, positionLegend=positionLegend)

    # Legende alphabetisch sortieren
    handles, labels = plt.gca().get_legend_handles_labels() # Handles und Labels erhalten
    sortedWithIndex = sorted((name, index) for index, name in enumerate(legendPlotted))  # Legende alphabetisch
    sortedIndex = [x[1] for x in sortedWithIndex]    
    plt.legend([handles[idx] for idx in sortedIndex],[labels[idx] for idx in sortedIndex]) # Legende zum Plot hinzufügen

    # Speichern Plot
    if safePath != None:
        if os.path.exists(safePath + '.pdf'):  # nichts überschreiben
            raise Exception(f"Datei {safePath}.pdf existiert bereits!")
        plt.savefig(safePath + '.pdf', bbox_inches='tight')
        plt.close("all")

    # Speichern - Daten die dem Plot zu Grunde liegen
    if safePath != None and saveDataTrue:
        file = open(safePath + "_Data.pkl", "xb")  # x: nicht überschreiben
        pickle.dump([x, y, group, title, xAchsis, yAchsis, positionLegend, figsize, safePath], 
                    file) # Speichern
        file.close() # Datei wieder schließen

    # Anzeigen
    plt.show()


def myfct_plot_grouped_timeseries_in_subplots(x, y, group, subTitle=None, mainTitle=None, xAchsis=None, yAchsis=None,
                                              positionLegend=None, figsize = (5, 5), safePath=None, saveDataTrue=False):

    # Plottet Zeitreihen gruppenweise in derselben Farbe, je Gruppe ein Subplot

    # Input:
    # - x: Liste bestehend aus float-Arrays mit den x-Werten der Zeitreihen
    # - y: Liste bestehend aus float-Arrays mit den y-Werten der Zeitreihen
    # - group: Array of object mit Gruppenzugehörigkeit der Zeitreihen (z.B. Strings). Die Zeitreihen mit denselben Einträgen gehören zusammen
    # - title, xAchsis, yAchsis: Beschriftungen Titel und Achsen
    # - positionLegend: Position der Legende (z.B. "upper left")
    # - figsize: Fenstergröße
    # - safePath: Pfad unter dem der Plot gespeichert werden soll

    # Farbpalette
    sns.palplot(sns.color_palette("Set2", 20))
    # Unique Kategorien in group
    groupLabels = np.unique(group)
    # Liste der RGB-Tripletts
    rgbValues = sns.color_palette("Set2", len(groupLabels))
    # Map label to RGB
    colorMap = dict(zip(groupLabels, rgbValues))
    group = pd.Series(group)
    c=group.map(colorMap) # Farbwerte

    # Plotten
    plt.figure(figsize = figsize)

    legendPlotted = []
    for i in range(len(group)): # Für alle Zeitreihen
        if group[i] not in legendPlotted:
            plt.subplot(1, len(groupLabels), 1+np.where(groupLabels==group[i])[0][0])
            plt.plot( x[i], y[i], color=c[i], label=group[i] ) 
            legendPlotted.append(group[i])
        else:
            plt.subplot(1, len(groupLabels), 1+np.where(groupLabels==group[i])[0][0])
            plt.plot( x[i], y[i], color=c[i]) 

    # Bestimme y-Achsen Skalierung
    yAxLimits = []
    for i in range(len(groupLabels)): # Für alle Gruppenlabels (d.h. subplots)
        plt.subplot(1, len(groupLabels), i+1)
        ax = plt.gca()
        yAxLimits.append(ax.get_ylim())

    # Gleiche y-Achsen Skalierung
    yAxStart = min( [item[0] for item in yAxLimits] )
    yAxEnd = max( [item[1] for item in yAxLimits] )
    yAxLimits = tuple((yAxStart, yAxEnd))
    for i in range(len(groupLabels)): # Für alle Gruppenlabels (d.h. subplots)
        plt.subplot(1, len(groupLabels), i+1)
        ax = plt.gca()
        ax.set_ylim(yAxLimits)

        myfct_formate_plot(title=subTitle, xAchsis=xAchsis, positionLegend=positionLegend)

    plt.subplot(1, len(groupLabels), 1)
    myfct_formate_plot(title=subTitle, xAchsis=xAchsis, yAchsis=yAchsis, positionLegend=positionLegend)
    plt.suptitle(mainTitle, fontsize=16)


    # Speichern Plot
    if safePath != None:
        if os.path.exists(safePath + '.pdf'):  # nichts überschreiben
            raise Exception(f"Datei {safePath}.pdf existiert bereits!")
        plt.savefig(safePath + '.pdf', bbox_inches='tight')
        plt.close("all")

    # Speichern - Daten die dem Plot zu Grunde liegen
    if safePath != None and saveDataTrue:
        file = open(safePath + "_Data.pkl", "xb")  # x: nicht überschreiben
        pickle.dump([x, y, group, subTitle, mainTitle, xAchsis, yAchsis, positionLegend, figsize, safePath], 
                    file) # Speichern
        file.close() # Datei wieder schließen

    # Anzeigen
    plt.show()


def myfct_plot_grouped_datapoints(x, y, group, title=None, xAchsis=None, yAchsis=None, positionLegend=None,
                                  figsize = (5, 5), safePath=None, saveDataTrue=False):

    # Plottet Datenpunkte, wobei zusammengehörige Datenpunkte in derselben Farbe dargestellt werden und nur einmal in der Legende auftauchen

    # Input:
    # - x: float-Array mit den x-Werten der Datenpunkte
    # - y: float-Array mit den y-Werten der Datenpunkte
    # - group: Array of object mit Gruppenzugehörigkeit der Datenpunkte (z.B. Strings). Die Datenpunkte mit denselben Einträgen gehören zusammen
    # - title, xAchsis, yAchsis: Beschriftungen Titel und Achsen
    # - positionLegend: Position der Legende (z.B. "upper left")
    # - figsize: Fenstergröße
    # - safePath: Pfad unter dem der Plot gespeichert werden soll

    # Farbpalette
    sns.palplot(sns.color_palette("Set2", 20))
    # Unique Kategorien in group
    groupLabels = np.unique(group)
    # Liste der RGB-Tripletts
    rgbValues = sns.color_palette("Set2", len(groupLabels))
    # Map label to RGB
    colorMap = dict(zip(groupLabels, rgbValues))
    group = pd.Series(group)
    c=group.map(colorMap) # Farbwerte

    # Plotten
    plt.figure(figsize = figsize)
    legendPlotted = []
    for i in range(len(group)):
        if group[i] not in legendPlotted:
            plt.plot( x[i], y[i], color=c[i], label=group[i], marker='o' ) 
            legendPlotted.append(group[i])
        else:
            plt.plot( x[i], y[i], color=c[i], marker='o') 

    myfct_formate_plot(title=title, xAchsis=xAchsis, yAchsis=yAchsis, positionLegend=positionLegend)

    # Legende alphabetisch sortieren
    handles, labels = plt.gca().get_legend_handles_labels() # Handles und Labels erhalten
    sortedWithIndex = sorted((name, index) for index, name in enumerate(legendPlotted))  # Legende alphabetisch
    sortedIndex = [x[1] for x in sortedWithIndex]    
    plt.legend([handles[idx] for idx in sortedIndex],[labels[idx] for idx in sortedIndex]) # Legende zum Plot hinzufügen

    # Speichern Plot
    if safePath != None:
        if os.path.exists(safePath + '.pdf'):  # nichts überschreiben
            raise Exception(f"Datei {safePath}.pdf existiert bereits!")
        plt.savefig(safePath + '.pdf', bbox_inches='tight')
        plt.close('all')

    # Speichern - Daten die dem Plot zu Grunde liegen
    if safePath != None and saveDataTrue:
        file = open(safePath + "_Data.pkl", "xb")  # x: nicht überschreiben
        pickle.dump([x, y, group, title, xAchsis, yAchsis, positionLegend, figsize, safePath], 
                    file) # Speichern
        file.close() # Datei wieder schließen

    # Anzeigen
    plt.show()


def myfct_plot_and_save(x, y, legend, title=None, xAchsis=None, yAchsis=None, positionLegend=None,
                        figsize = (5, 5), safePath=None, saveDataTrue=False):

    # Plottet Daten und speichert Daten zusätzlich ab (wenn saveDataTrue=True)

    # Input:
    # - x: Liste bestehend aus float-Arrays mit den x-Werten der Zeitreihen
    # - y: Liste bestehend aus float-Arrays mit den y-Werten der Zeitreihen
    # - legend: Array of object mit Benennung der einzelnen Zeitreihen
    # - title, xAchsis, yAchsis: Beschriftungen Titel und Achsen
    # - positionLegend: Position der Legende (z.B. "upper left")
    # - figsize: Fenstergröße
    # - safePath: Pfad unter dem der Plot gespeichert werden soll
    # - saveDataTrue: Wenn True, werden die Daten zusätzlich zum Plott mit abgespeichert

    # Anzahl übergebener Zeitreihen
    if isinstance(x, list) and isinstance(x[0], np.ndarray):
        numberData = len(x)
    else:
        numberData = 1

    colors = plt.cm.jet(np.linspace(0,1,numberData))

    # Plotten
    plt.figure(figsize = figsize)
    for i in range(numberData):
            plt.plot( x[i], y[i], label=legend[i], color=colors[i])

    # Formatieren
    myfct_formate_plot(title=title, xAchsis=xAchsis, yAchsis=yAchsis, positionLegend=positionLegend)

    # Speichern - Plott
    if safePath != None:
        if os.path.exists(safePath + '.pdf'):  # nichts überschreiben
            raise Exception(f"Datei {safePath}.pdf existiert bereits!")
        plt.savefig(safePath + '.pdf', bbox_inches='tight')
        plt.close("all")

    # Speichern - Daten die dem Plot zu Grunde liegen
    if safePath != None and saveDataTrue:
        file = open(safePath + "_Data.pkl", "xb")  # x: nicht überschreiben
        pickle.dump([x, y, legend, title, xAchsis, yAchsis, positionLegend, figsize, safePath], 
                    file) # Speichern
        file.close() # Datei wieder schließen


    # Anzeigen
    plt.show()


def myfct_formate_plot(title=None, xAchsis=None, yAchsis=None, positionLegend=None, positionXAchsis='center'):

    # Hilfsfunktion zur Anpassung der Formatierung des Plots

    # Schriftart
    style = 'Times New Roman'
    size = 14
    plt.rcParams['font.family'] = 'serif'
    plt.rcParams['font.serif'] = style
    plt.rcParams['font.size'] = size  # Set the global font size

    plt.rcParams['xtick.labelsize'] = size  # Set the font size for x-axis tick labels
    plt.rcParams['ytick.labelsize'] = size  # Set the font size for y-axis tick labels

    # Formatieren
    plt.title(title, fontname=style, fontsize=size)
    plt.xlabel(xAchsis, loc=positionXAchsis, fontname=style, fontsize=size)
    plt.ylabel(yAchsis, fontname=style, fontsize=size)
    # Legend nur anzeigen, wenn Labels vorhanden sind
    handles, labels = plt.gca().get_legend_handles_labels()
    if labels:
        plt.legend(loc=positionLegend)

    plt.grid(linestyle='--')


def plot_histo(data, titlePlot): 

    # Plotten des Histogramms der Häufigkeit, mit der die Gruppen in data vorkommen

    # Input:
    # - data: Array mit Gruppennamen
    # - titlePlot: Titel


    plt.figure(figsize=(16, 8))
    letterCounts = Counter(data)
    df = pd.DataFrame.from_dict(letterCounts, orient='index')
    df.sort_index(inplace=True)
    df.plot(kind='bar', legend=False)
    plt.title(titlePlot)
    plt.xticks(rotation=70, ha='right') # Beschriftungen rotieren und rechts ausrichten
    plt.tight_layout() # Layout anpassen

