% Autor: Marcel Braig
% Datum: 14.12.2026

function result = myfct_preselection_source_only(resultDir, dataSource, outDir)
% Wiederholt die Vorauswahl der Ähnlichkeitsmaße (Step 1) für jede Target-Domäne nur mit den Zeitreihen
% der Source-Domänen, auf Basis der gespeicherten Distanzen des Step-1-Laufs.
%
% Input:
% - resultDir  = Ergebnisordner des Step-1-Laufs (wird nur gelesen)
% - dataSource = "filterFeature" oder "bearingFeature"
% - outDir     = Ausgabeordner (CSV-Dateien)
%
% Output:
% - result = Tabelle (Target, Kategorie, gewählte Maße, beste Accuracy), zusätzlich als CSV

if ~isfolder(outDir), mkdir(outDir); end
measNormalized = ["sts", "dissim", "hausdorff", "nearNeig", "spade", "amss"]; % nutzen normierte Signale

% Daten laden
fprintf('Lade sig und simMeasuresCategory ...\n');
D = load(fullfile(resultDir, dataSource + "_dataAll.mat"), 'sig', 'simMeasuresCategory');
sig = D.sig; simMeasuresCategory = D.simMeasuresCategory; clear D
fprintf('Lade evaluationTrain (Step 1, alle Distanzen) ...\n');
E = load(fullfile(resultDir, dataSource + "_dataAll_evaluationTrain.mat"), 'evaluationTrain');
E = E.evaluationTrain;
SM = E.similarityMatrix{1};
vals = SM.values;

% Reihenfolge prüfen (Distanzmatrix muss zu sig passen)
names = string(erase(vals.Properties.RowNames, 'Aehnlichkeit_von_'));
if ~isequal(names, string(sig.name))
    error('Reihenfolge der Distanzmatrix stimmt nicht mit sig überein');
end
types = cellstr(string(sig.type));
domains = unique(types);
catNames = fieldnames(simMeasuresCategory);
refScore = E.evaluationScoreMean{1}; % Original-Step-1 (alle Reihen)
measNames = string(refScore.Properties.VariableNames);
normAll = myfct_normalize_signals(sig.final, "normPara01", []); % wie im Step-1-Lauf (alle Reihen)

rows = {};
normRows = {};
for d = 0:numel(domains)
    if d == 0
        label = "ALLE (Original Step 1)";
        score = refScore;
    else
        label = string(domains{d});
        idxS = ~strcmp(types, domains{d}); % nur Source-Reihen
        sub = struct('values', vals(idxS, idxS), 'parameterCombs', SM.parameterCombs);
        [~, mostIdx] = myfct_determine_most_similar_series(sub, sum(idxS), cellstr(names(idxS)));
        [~, score] = myfct_evaluate_similarity_measures(types(idxS), [], mostIdx, "SysLabels_correct");

        % Normierungsprüfung
        normSrc = myfct_normalize_signals(sig.final(idxS), "normPara01", []);
        same = isequal(normAll.minValue, normSrc.minValue) && isequal(normAll.maxValue, normSrc.maxValue);
        normRows(end+1, :) = {label, same, mat2str(normAll.minValue, 6), mat2str(normSrc.minValue, 6), ...
            mat2str(normAll.maxValue, 6), mat2str(normSrc.maxValue, 6)}; %#ok<AGROW>
    end

    % bester Wert je Maß über alle Parameterkombinationen
    best = zeros(1, numel(measNames));
    for m = 1:numel(measNames)
        x = score.(measNames(m)); if iscell(x), x = x{1}; end
        best(m) = max(x);
    end
    % bestes Maß je Kategorie (bei Gleichstand alle, wie im Hauptskript)
    for c = 1:numel(catNames)
        inCat = ismember(measNames, string(simMeasuresCategory.(catNames{c})));
        catBest = max(best(inCat));
        sel = measNames(inCat & best == catBest);
        rows(end+1, :) = {label, string(catNames{c}), strjoin(sel, ','), catBest, ...
            any(ismember(sel, measNormalized))}; %#ok<AGROW>
    end
    writetable(array2table(best, 'VariableNames', cellstr(measNames)), ...
        fullfile(outDir, "K1_" + dataSource + "_accuracy_" + matlab.lang.makeValidName(label) + ".csv"));
end

result = cell2table(rows, 'VariableNames', {'Target', 'Kategorie', 'GewaehlteMasse', 'BesteAccuracy', ...
    'EnthaeltNormiertesMass'});
normTab = cell2table(normRows, 'VariableNames', {'Target', 'NormierungIdentisch', 'MinAlle', 'MinSource', ...
    'MaxAlle', 'MaxSource'});
disp(result); disp(normTab);
writetable(result, fullfile(outDir, "K1_" + dataSource + "_Auswahl_sourceOnly.csv"));
writetable(normTab, fullfile(outDir, "K1_" + dataSource + "_Normierungspruefung.csv"));
end
