% Autor: Marcel Braig
% Datum: 14.12.2026
% Distanzmatrizen je Target-Domäne über die gemeinsame Lebensdauer jedes Paars mit den in Step 2 gewählten
% Parametern (truncate = false: Reproduktion des Originallaufs). Einstellungen unten anpassen und ausführen.

clc, clear

% +++ Einstellungen +++ % WÄHLEN
dataSource = "filterFeature";                                        % Dateipräfix
resultDir  = fullfile('.', 'Results', dataSource); % Ergebnisordner des Hauptskript-Laufs
truncate   = true;                                                   % true: gemeinsame Lebensdauer, false: Reproduktion
outDir     = fullfile('.', 'Results', 'DistancesCommonLifetime', dataSource + "_truncate" + string(truncate)); % Ausgabeordner

addpath(genpath(fullfile(fileparts(mfilename('fullpath')), 'Libraries')));
addpath(fileparts(mfilename('fullpath')));

tic
result = myfct_distances_common_lifetime(resultDir, dataSource, outDir, truncate);
fprintf('Fertig nach %.2f h. Ergebnisse in %s\n', toc/3600, outDir);
