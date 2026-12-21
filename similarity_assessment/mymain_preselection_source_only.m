% Autor: Marcel Braig
% Datum: 14.12.2026
% Vorauswahl der Ähnlichkeitsmaße (Step 1) je Target-Domäne nur mit Source-Daten, auf Basis der gespeicherten
% Distanzen eines Step-1-Laufs (Lagerdaten: ca. 25 GB Arbeitsspeicher). Einstellungen unten anpassen und ausführen.

clc, clear

% +++ Einstellungen +++ % WÄHLEN
dataSource = "filterFeature";                       % "filterFeature" oder "bearingFeature"
resultDir  = fullfile('.', 'Results', dataSource); % Ergebnisordner des Step-1-Laufs
outDir     = fullfile('.', 'Results', 'PreselectionSourceOnly', dataSource); % Ausgabeordner

addpath(fileparts(mfilename('fullpath'))); % Funktionen dieses Ordners

tic
result = myfct_preselection_source_only(resultDir, dataSource, outDir);
fprintf('Fertig nach %.2f h. Ergebnisse in %s\n', toc/3600, outDir);
