% Autor: Marcel Braig
% Datum: 14.12.2026
% Hauptskript: Vorauswahl der Ähnlichkeitsmaße (Step 1), Parameterwahl je Target-Domäne (Step 2)
% und Distanzmatrizen für das gewichtete Training

clc, clear, close all

tic

rng(2); % reproduzierbare Zufallsaufteilung

% Libraries zum Suchpfad hinzufügen
addpath(genpath(fullfile(fileparts(mfilename('fullpath')), 'Libraries')));

%% Einstellungen

% +++ Zu nutzende Ähnlichkeitsmessgrößen +++ % WÄHLEN
selSimMeasures = ["manhattan"; "euclidean"; "chebyshev"; "minNorm"; "mahalanobis"; "sts"; "dft"; 
    "dissim"; "perCorrCoeff"; "speCorrCoeff"; "dissimIndexCrossCorr"; "hausdorff"; "dtw"; "edit"; 
    "lcs"; "mjc"; "discFrechet"; "nearNeig"; "swale"; "spade"; "amss"];

% Einteilung der Ähnlichkeitsmessgrößen in Kategorien
simMeasuresCategory.lock = ["manhattan"; "euclidean"; "chebyshev"; "minNorm"; "mahalanobis"; "sts"; 
    "dft"; "dissim"; "perCorrCoeff"; "speCorrCoeff"; "dissimIndexCrossCorr"]; 
simMeasuresCategory.elastic = ["dtw"; "discFrechet"; "amss"; "lcs"; "edit"; "swale"; "mjc"]; 
simMeasuresCategory.pattern = ["spade"]; 
simMeasuresCategory.nonsequential = ["hausdorff"; "nearNeig"]; 

% Was soll gemacht werden?

% Distanzmatrizen je Target-Domäne, Bewertung über die 1-NN-Domänenklassifikation:
% - "SellBestMeasWithAllDomains": Vorauswahl der Maße mit allen Zeitreihen (Step 1), Parameter je Target-Domäne
%   nur mit den Source-Daten (Step 2), Vorgehen im Paper
% - "SellBestMeasWithSourceDomains": Vorauswahl und Parameter je Target-Domäne nur mit den Source-Daten

whatToDo = "SimDistMat_SellBestMeasWithAllDomains_DomainClassification" % WÄHLEN

% Bewertung über Domänenklassifikation (keine Prognose-Bewertung)
actPrognosis = 0;
similarityMatrixAct = 1; % Bestimmung der Ähnlichkeitsdistanzmatrizen
numberRepetition = [];
numberCrossVallPots = 1;
if contains(whatToDo, "SellBestMeasWithAllDomains") % Vorauswahl mit allen Domänen
    sellBestMeasWithAllDomains = 1;
elseif contains(whatToDo, "SellBestMeasWithSourceDomains") % Vorauswahl je Target-Domäne nur mit Source-Daten
    sellBestMeasWithAllDomains = 0;
else
    error("Falsche Auswahl!")
end

% Datensatz: "filterFeature" (Filter) oder "bearingFeature" (Lager)
dataSource = "bearingFeature" % Features Lager


% +++ Sonstige Einstellungen +++

actParFor = 1; % parfor nutzen (1/0)

resampleInSeries = "min"; % Resampling innerhalb einer Messreihe auf die kleinste Rate

usePython = 0;

evaluationType = "SysLabels_correct"; % Bewertung über Domänenlabels

doPlotAll = false; % jede Zeitreihe zusätzlich einzeln plotten (true/false)

downsampling.activate = 0; % kein Downsampling (Merkmale wie im TL-Code)

% +++ Speicherpfad +++

savePath = fullfile('.', 'Results', dataSource);

if isfolder(savePath) % vorhandene Ergebnisse nicht überschreiben
    error('Ergebnisordner %s existiert bereits. Bitte umbenennen oder verschieben.', savePath);
end
mkdir(savePath); % Ordner erstellen

savePath = fullfile(savePath, dataSource); % Anhängen der Dateianfangsbenennung


%% Daten laden

if strcmp(dataSource, "filterFeature") % vorverarbeitete Filterdaten (wie im TL-Code)

    sig = myfct_load_filter_features();

    lengthening.LenghteningMode = "lengVal"; % Verlängerung bis zur längsten Messreihe ...
    failureValue = 600; % ... mit der Ausfallschwelle
    lengthening.LenghteningValue = failureValue;

elseif strcmp(dataSource, "bearingFeature") % vorverarbeitete Lagerdaten (wie im TL-Code)

    selectedRotationSpeed = [500, 1000]; % Auswahl der zu betrachtenden Drehzahl
    selectedForce = [4, 5]; % Auswahl der zu betrachtenden Kraft

    sigOption = 2; % Domänen: 1 = Lagertyp + Prüfstand + Betriebsbedingung, 2 = Lagertyp + Prüfstand

    lengthening = []; % keine Verlängerung

    sig = myfct_load_bearing_features(selectedRotationSpeed, selectedForce, sigOption);

end

%% Plotte Daten mit denen gearbeitet wird

% Alle Verläufe
myfct_plot_signal_classes( [ sig{:,1}, sig{:,3} ], "Genutzte Ausgangsdaten" ); % Plotten
savefig(savePath + "_Ausgangsdaten"); % Speichern Plot

if similarityMatrixAct == 1
    domainNames = unique(sig{:,3}); % Namen der Domänen
    numberDomains = numel(domainNames); % Anzahl Namen der Domänen
else
    domainNames = [];
end

% Text-Datei mit Name und Domäne
T = table(string(sig.name), string(sig.type), ...
          'VariableNames', {'name','type'});
writetable(T, savePath + 'Datenuebersicht_Name_Domaene.txt', 'Delimiter', '\t');

% Jeder Verlauf einzeln

doPlot = doPlotAll; % Einzelplots je Zeitreihe nur, wenn oben aktiviert
if doPlot
    for numPlot = 1 : height(sig)
        labels.x = "Time";
        labels.y = "Value";
        titleString = string( [sig(numPlot,:).name{1}, '_', sig(numPlot,:).type{1}] );
        myFig = figure;
        myfct_plot_time_signal(sig(numPlot,:).final{1}.time, sig(numPlot,:).final{1}.value, ...
            labels, titleString);
        savefig(myFig, savePath + "_Ausgangsdaten_" + replace(titleString, ".", "_")); % Speichern Plot
        close(myFig);
    end
end


%% Datenvorverarbeitung
% Vorverarbeitung: Startzeiten, Downsampling, Samplingraten, Verlängerung

normalizeSig = 0; % Normierung später nur mit den Trainingsdaten
[sig, ~, checkTable]  = myfct_preprocess_timeseries(sig, downsampling, lengthening, resampleInSeries, normalizeSig, savePath);


%% Parameter SimMeasures
parameter = myfct_load_similarity_measures_parameter(dataSource, selSimMeasures); % Lade Parameter 

% Parameterkombinationen je Maß (eine Zeile je Kombination)
names = fieldnames(parameter); % Namen SimMeasures die Parameter haben
for i=1:numel(names)
    parameterComb.(names{i}) = myfct_combine_parameter(parameter.(names{i})); % Tabelle: je Spalte ein Parameter, je Zeile eine Kombination
end
if ~exist("parameterComb", "var")
    parameterComb =  struct([]);
end


%% Iterationszahl festlegen für similarityMatrixAct == 1
if similarityMatrixAct == 1
    if sellBestMeasWithAllDomains == 1
        numberRepetition = 1; % alle Daten zur Auswahl der Maße
    else
        numberRepetition = numberDomains; % je Target-Domäne
    end
end

%% Parameteroptimierung auf Trainingsdaten und zusätzlich Evaluation mit den gefundenen besten Parametern auf Testdaten
allDomains = sellBestMeasWithAllDomains;
simMeasuresNames = selSimMeasures;
[evaluationTrain, evaluationTest, absolIdxTest] = myfct_similarity_measurement_loop(sig, parameter, parameterComb, ...
    numberRepetition, similarityMatrixAct, numberCrossVallPots, allDomains, domainNames, ...
    simMeasuresNames, actParFor, usePython, actPrognosis, evaluationType);

%% Für similarityMatrixAct == 1 -> Wähle zu betrachtende SimMeas für jede Kategorie aus, basierend auf Trainingsdaten
if similarityMatrixAct == 1

    evaluationTrain.namesBestMeasurePerCategory = cell(1,numel(evaluationTrain.evaluationScoreMean));
    namesCategories = fieldnames(simMeasuresCategory);
    for i = 1:numel(evaluationTrain.evaluationScoreMean) % je Target-Domäne

        for j = 1:numel(namesCategories) % je Kategorie

            % Wähle Messgrößen aus
            curMeasInCategory = string(simMeasuresCategory.(namesCategories{j}));
            existingMeasures = string(evaluationTrain.evaluationScoreMean{i}.Properties.VariableNames);
            isInCategory = ismember(existingMeasures, curMeasInCategory);
            selectedTable = evaluationTrain.evaluationScoreMean{i}(:, isInCategory);
            selectedCell = table2cell(selectedTable);


            % Bestes Maß je Kategorie (bei Gleichstand mehrere)
            if strcmp(evaluationType, "SysLabels_correct") || strcmp(evaluationType, "SysLabels_deviation") % max am besten
                [bestValuePerMeas, ~] = cellfun(@max, selectedCell);
                [bestValueAll, ~] = max(bestValuePerMeas);
            elseif strcmp(evaluationType, "EoL") % min am besten
                [bestValuePerMeas, ~] = cellfun(@min, selectedCell);
                [bestValueAll, ~] = min(bestValuePerMeas);
            else
                error("Falsche Evaluationsauswahl");
            end

            bestMeas = selectedTable( :, bestValueAll == bestValuePerMeas );
            evaluationTrain.namesBestMeasurePerCategory{i}.(namesCategories{j}) ...
                = bestMeas.Properties.VariableNames; % Namen der besten SimMeas je Kategorie

            if width(bestMeas) > 1
                warning("Mehr als eine beste SimMeas für die Kategorie " + namesCategories{j} + ...
                    " - wähle alle besten SimMeas: " + strjoin(bestMeas.Properties.VariableNames, ','));
            elseif width(bestMeas) == 0
                warning("Keine SimMeas für die Kategorie " + namesCategories{j} + " betrachtet");
            end

        end

        % Namen der besten SimMeas über alle Kategorien in einem Cell Array zusammenfassen
        evaluationTrain.namesBestMeasureAllCategory{i} = {};
        for f = 1:numel(namesCategories)
            evaluationTrain.namesBestMeasureAllCategory{i} = ...
                [evaluationTrain.namesBestMeasureAllCategory{i}, ...
                evaluationTrain.namesBestMeasurePerCategory{i}.(namesCategories{f}){:}]; % Aneinanderhängen aller Kategorien
        end

    end

end

%% Für similarityMatrixAct == 1 && sellBestMeasWithAllDomains == 0
if similarityMatrixAct == 1 && sellBestMeasWithAllDomains == 0

    selSimMats = cell(1, numel(evaluationTest.similarityMatrixTargetType)); % Für jede Target Domäne
    for curTargetIdx = 1:numel(evaluationTest.similarityMatrixTargetType)
        % Für aktuelle Target Domäne: beste SimMeas und aktuelle Ähnlichkeitsdistanzmatrix
        curBestMeas = evaluationTrain.namesBestMeasureAllCategory{curTargetIdx};
        curSimMats = evaluationTest.similarityMatrix{1, curTargetIdx}.values;
        % Herauspicken nur der besten SimMeas
        curSimMatsCell = table2cell(curSimMats);
        newVals = cellfun(@(c) rmfield(c, setdiff(fieldnames(c), curBestMeas)), ...
            curSimMatsCell, 'UniformOutput', false);
        newTable = cell2table(newVals, ...
            'RowNames', curSimMats.Properties.RowNames, ...
            'VariableNames', curSimMats.Properties.VariableNames);
        selSimMats{1, curTargetIdx} = newTable;
    end
    selSimMats = cell2table(selSimMats, "VariableNames", evaluationTest.similarityMatrixTargetType);

end


%% Für similarityMatrixAct == 1 && sellBestMeasWithAllDomains == 1 -> Für jede Target Domäne Parameteroptimierung 
if similarityMatrixAct == 1 && sellBestMeasWithAllDomains == 1
    % Bei Auswahl mit allen Daten: gewählte Maße je Target-Domäne mit den Source-Daten parametrieren

    %% Parameteroptimierung auf Trainingsdaten und zusätzlich Evaluation mit den gefundenen besten Parametern auf Testdaten
    % jetzt sind Trainingsdaten nach Target Domäne unterteilt
    numberRepetition = numberDomains;
    allDomains = 0;
    simMeasuresNames = evaluationTrain.namesBestMeasureAllCategory{1};
    [evaluationTrain_part2, evaluationTest_part2, absolIdxTest_part2] = myfct_similarity_measurement_loop(sig, parameter, parameterComb, ...
        numberRepetition, similarityMatrixAct, numberCrossVallPots, allDomains, domainNames, ...
        simMeasuresNames, actParFor, usePython, actPrognosis, evaluationType);

    selSimMats = evaluationTest_part2.similarityMatrix;
    selSimMats = cellfun(@(s) s.values, selSimMats, 'UniformOutput', false);
    selSimMats = cell2table(selSimMats, "VariableNames", evaluationTest_part2.similarityMatrixTargetType);

end


if similarityMatrixAct == 1 % Distanzmatrizen je Target-Domäne und Maß aufteilen

    % Aufteilen in Matrizen je Target-Domäne und Maß (Map statt struct wegen Punkten in den Namen)
    allSimMats = containers.Map('KeyType','char','ValueType','any');

    for numTarget = 1:numel(selSimMats) % Für jede Target Domäne

        curTarget = selSimMats.Properties.VariableNames{numTarget};
        curSimMeasNames = fieldnames( selSimMats{1,numTarget}{1}{1,1}{:} );

        for numSimMeas = 1:numel(curSimMeasNames) % Für jede beste SimMeas 

            % Auswahl der aktuellen Target Domäne
            curSimMats = selSimMats{1,numTarget}{1};
            curSimMatsCell = table2cell(curSimMats);

            % Herauspicken der aktuellen SimMeas
            curSimMeas = curSimMeasNames{numSimMeas}; % Herauspicken Name aktueller SimMeasure
            curTable = cellfun(@(c) rmfield(c, setdiff(fieldnames(c), curSimMeas)), ...
                curSimMatsCell, 'UniformOutput', false); % Herauspicken Werte der SimMeasure
            curTable = cellfun(@(s) struct2cell(s), curTable, 'UniformOutput', false); % Umformen in einfache Table
            curTable = cellfun(@(c) c{1}, curTable);
            curTable = array2table(curTable, ...
                'RowNames', curSimMats.Properties.RowNames, ...
                'VariableNames', curSimMats.Properties.VariableNames);

            % Alle Distanzmatrizen zusammentragen
            simCategorie = findCategoryKey(simMeasuresCategory, curSimMeas); % Kategorie zu der die SimMeas gehört
            key = "Domain-" + curTarget + "_SimMeas-" + simCategorie + " " + curSimMeas;

            allSimMats(char(key)) = curTable;

        end
    end

end


%% Speichern

% Löschen aller überflüssigen Variablen
clear ans f1 count i j names noNum diffStrings numericPara temp number bestMeas bestValueAll bestValuePerMeas ...
    curMeasInCategory curSimMats curSimMatsCell curSimMeas curSimMeasNames curTable curTarget existingMeasures ...
    f key numSimMeas numTarget selectedCell selectedTable simMeasuresNames isInCategory
runTime = toc / 60 / 60; % in h

% Speichern der Daten
avoidVariable = 'evaluationTrain'; % evaluationTrain separat im v7.3-Format speichern
save(savePath +"_dataAll", '-regexp', ['^(?!', avoidVariable,'$).']) % übrige Variablen speichern (ohne evaluationTrain)
save(savePath +"_dataAll_evaluationTrain", "-v7.3", avoidVariable); % evaluationTrain im v7.3-Format

% Separates speichern der Ähnlichkeitsmatrizen in vereinfachter Form für Python Transfer
if similarityMatrixAct == 1

    allKeys = allSimMats.keys;

    for idx = 1:numel(allKeys) % je Distanzmatrix (Target-Domäne und Maß)
        key = allKeys{idx};

        % Messbezeichnung und Domäne herauspicken
        namesDomains = [sig.name, sig.type];
        simMat = allSimMats(key);
        % Reihenfolge mit der Distanzmatrix abgleichen
        cols = simMat.Properties.VariableNames';
        cols = cellfun(@(s) erase(s, '..._zu_'), cols, 'UniformOutput', false);
        rows = simMat.Properties.RowNames;
        rows = cellfun(@(s) erase(s, 'Aehnlichkeit_von_'), rows, 'UniformOutput', false);
        if ~isequal(cols, rows) || ~isequal(sig.name, cols)
            error("Zeilen und Spaltenreihenfolge in der Ähnlichkeitsdistanzmatrix stimmen nicht überein!")
        end

        % Zugehörige Target Domäne
        addInform = erase(key, "Domain-");
        addInform = split(addInform, '_SimMeas-');
        target = addInform{1};

        % Zugehörige Distanzmatrix
        simMeas = addInform{2};

        % Ähnlichkeitsdistanzmatrix
        simMat = table2array(simMat);

        % Speichern
        save(savePath + "_simMatrixForPyTransfer_" + key + ".mat", "namesDomains", "target", "simMeas", "simMat");

    end

end

runTime = toc / 60 / 60; % in h
disp("Fertig --- Laufzeit:" + runTime + "h.");


function key = findCategoryKey(simMeasuresCategory, query)

    fields = fieldnames(simMeasuresCategory);
    key = [];

    for i = 1:numel(fields)
        value = simMeasuresCategory.(fields{i});

        % Normalize to string array
        if isstring(value) || ischar(value)
            value = string(value);
        end

        % Check if query appears in this field
        if any(value == query)
            key = fields{i};
            return
        end
    end

    error('String "%s" not found in any field of simMeasuresCategory.', query);
end
