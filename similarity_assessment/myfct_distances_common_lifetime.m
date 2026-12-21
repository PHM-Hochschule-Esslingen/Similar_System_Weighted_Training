% Autor: Marcel Braig
% Datum: 14.12.2026
% Distanzmatrizen je Target-Domäne mit den in Step 2 gewählten Parametern neu berechnen,
% wahlweise über die gemeinsame Lebensdauer jedes Paars oder wie im Originallauf

function result = myfct_distances_common_lifetime(resultDir, dataSource, outDir, truncate, opts)
% Input:
% - resultDir = Ergebnisordner eines Laufs von mymain_TimeSeriesSimilarityFunctions_v40.m mit
%   "SimDistMat_SellBestMeasWithAllDomains_*" (wird nur gelesen; benötigt <dataSource>_dataAll.mat)
% - dataSource = "filterFeature" oder "bearingFeature" (Dateipräfix)
% - outDir = Ausgabeordner (darf noch nicht existieren)
% - truncate = true: jedes Paar wird auf die gemeinsame Lebensdauer gekürzt, d.h. beide Reihen nur
%              bis zum letzten Messpunkt der kürzeren Reihe vor der Verlängerung (after_resamp_acc_series)
%              false: Berechnung über die verlängerten Reihen wie im Originallauf (Reproduktionstest)
% - opts (optional, Struct):
%   - targetIdx = zu rechnende Target Domänen (Index in similarityMatrixTargetType; Standard: alle)
%   - seriesIdx = zu rechnende Zeilen/Spalten der Matrix (Standard: alle)
%   - seriesPerDomain = k: Stichprobe aus den ersten k Reihen jeder Domäne (ersetzt seriesIdx)
%   - measures  = zu rechnende Maße (Standard: alle Maße der Originalmatrix)
%   - parallel  = true: parfor über die Zeilen (Parallel Computing Toolbox), Standard false
%   Bei Teilmengen (Test) werden keine Dateien für Python geschrieben.
%
% Output (zusätzlich in outDir gespeichert):
% - result.simMats{t}.(measure) = Distanzmatrix [n x n] (Zeile = von, Spalte = zu; Reihenfolge wie sig;
%   nicht gerechnete Einträge NaN)
% - result.maxAbsDiffToOriginal / maxRelDiffToOriginal (Tabelle Target x Maß): max. Abweichung zur
%   Originalmatrix (evaluationTest_part2.similarityMatrix) über die gerechneten Einträge;
%   bei truncate = false ist das die Reproduktionsprüfung
% - bei vollständiger Rechnung je Target und Maß eine Datei <dataSource>_simMatrixForPyTransfer_<key>.mat
%   im Format des Hauptskripts (namesDomains, target, simMeas, simMat), damit matToPy.py sie umwandeln kann

if nargin < 5, opts = struct(); end
if isfolder(outDir)
    error('Ausgabeordner %s existiert bereits. Bitte umbenennen oder verschieben.', outDir);
end

% Laden
f = fullfile(resultDir, dataSource + "_dataAll.mat");
S = load(f, 'sig', 'evaluationTest_part2', 'simMeasuresCategory');
parameterSel = cellfun(@(s) s.parameterCombs, S.evaluationTest_part2.similarityMatrix, 'UniformOutput', false); % gewählte Parameter je Target
sig = S.sig;
targets = string(S.evaluationTest_part2.similarityMatrixTargetType);
n = height(sig);

% Optionen
targetIdx = getOpt(opts, 'targetIdx', 1:numel(targets));
seriesIdx = getOpt(opts, 'seriesIdx', 1:n);
if isfield(opts, 'seriesPerDomain') % Stichprobe: die ersten k Reihen je Domäne
    types = string(sig.type);
    seriesIdx = [];
    for d = unique(types, 'stable')'
        idxD = find(types == d);
        seriesIdx = [seriesIdx; idxD(1:min(opts.seriesPerDomain, numel(idxD)))]; %#ok<AGROW>
    end
    seriesIdx = seriesIdx';
end
parallel  = getOpt(opts, 'parallel', false);
isFull = isequal(sort(targetIdx(:))', 1:numel(targets)) && isequal(sort(seriesIdx(:))', 1:n) && ~isfield(opts, 'measures');

% Prüfungen für die Kürzung
nOrig = [];
if truncate
    nOrig = cellfun(@height, sig.after_resamp_acc_series);
    for i = 1:n
        a = sig.after_resamp_acc_series{i};
        b = sig.final{i};
        if ~isequal(a{:,:}, b{1:height(a),:})
            error("Reihe %s: after_resamp_acc_series ist nicht der Anfang von final.", sig.name{i});
        end
        if ~isequal(sig.final{i}.time, sig.final{1}.time)
            error("Reihe %s: kein gemeinsames Zeitraster.", sig.name{i});
        end
    end
end

mkdir(outDir);
result = struct('targets', targets(targetIdx), 'truncate', truncate, 'names', {sig.name}, 'types', {sig.type}, ...
    'seriesIdx', seriesIdx, 'isFull', isFull);
result.simMats = cell(1, numel(targetIdx));
namesDomains = [sig.name, sig.type]; %#ok<NASGU>
final = sig.final;

for k = 1:numel(targetIdx)
    t = targetIdx(k);

    % Originalmatrizen je Maß (volles oder kompaktes Format)
    sm = S.evaluationTest_part2.similarityMatrix{t};
    if isfield(sm, 'values')
        rowNames = string(sm.values.Properties.RowNames);
        origMats = struct();
        for m = string(fieldnames(sm.values{1,1}{1}))'
            origMats.(m) = cellfun(@(c) c.(m), table2cell(sm.values));
        end
    else
        rowNames = string(sm.rowNames);
        origMats = sm.valuesNumeric;
    end
    measNames = getOpt(opts, 'measures', string(fieldnames(origMats))');
    measNames = string(measNames(:))';
    if ~isequal(regexprep(rowNames(:), "_+$", ""), regexprep("Aehnlichkeit_von_" + string(sig.name(:)), "_+$", ""))
        error("Reihenfolge der Originalmatrix stimmt nicht mit sig überein.");
    end

    % Normierung wie im Originallauf: Parameter aus den Source Reihen
    sourceIdx = string(sig.type) ~= targets(t);
    normPara = myfct_normalize_signals(final(sourceIdx), "normPara01", []);
    sigNorm = myfct_normalize_signals(final, "norm", normPara);
    sigNorm = sigNorm.sigNormalized;
    paraT = parameterSel{t};
    fprintf("Target %s (%d/%d), Maße: %s\n", targets(t), k, numel(targetIdx), strjoin(measNames, ", "));

    % Paarweise Distanzen (Zeilen unabhängig -> parfor möglich)
    rows = cell(numel(seriesIdx), 1);
    nM = numel(measNames);
    if parallel
        parfor r = 1:numel(seriesIdx)
            rows{r} = calcRow(seriesIdx(r), seriesIdx, final, sigNorm, nOrig, truncate, paraT, measNames, n, nM);
        end
    else
        for r = 1:numel(seriesIdx)
            rows{r} = calcRow(seriesIdx(r), seriesIdx, final, sigNorm, nOrig, truncate, paraT, measNames, n, nM);
            fprintf("   Reihe %d von %d\n", r, numel(seriesIdx));
        end
    end
    D = struct();
    for m = 1:nM
        D.(measNames(m)) = NaN(n, n);
        for r = 1:numel(seriesIdx)
            D.(measNames(m))(seriesIdx(r), seriesIdx) = rows{r}(m, :);
        end
    end

    % Vergleich mit dem Original und ggf. Speichern
    for m = measNames
        orig = origMats.(m);
        d = D.(m)(seriesIdx, seriesIdx);
        o = orig(seriesIdx, seriesIdx);
        result.maxAbsDiffToOriginal(k).(m) = max(abs(d(:) - o(:)));
        result.maxRelDiffToOriginal(k).(m) = max(abs(d(:) - o(:)) ./ max(abs(o(:)), eps));

        if isFull
            category = findCategory(S.simMeasuresCategory, m);
            key = "Domain-" + targets(t) + "_SimMeas-" + category + " " + m;
            target = char(targets(t)); %#ok<NASGU>
            simMeas = char(category + " " + m); %#ok<NASGU>
            simMat = D.(m); %#ok<NASGU>
            save(fullfile(outDir, dataSource + "_simMatrixForPyTransfer_" + key + ".mat"), ...
                "namesDomains", "target", "simMeas", "simMat");
        end
    end
    result.simMats{k} = D;
end

rowNames = cellstr(targets(targetIdx));
result.maxAbsDiffToOriginal = struct2table(result.maxAbsDiffToOriginal(:), 'RowNames', rowNames);
result.maxRelDiffToOriginal = struct2table(result.maxRelDiffToOriginal(:), 'RowNames', rowNames);
disp("Max. Abweichung zur Originalmatrix (absolut):"); disp(result.maxAbsDiffToOriginal);
disp("Max. Abweichung zur Originalmatrix (relativ):"); disp(result.maxRelDiffToOriginal);
writetable(result.maxAbsDiffToOriginal, fullfile(outDir, "maxAbsDiffToOriginal.csv"), 'WriteRowNames', true);
writetable(result.maxRelDiffToOriginal, fullfile(outDir, "maxRelDiffToOriginal.csv"), 'WriteRowNames', true);
save(fullfile(outDir, dataSource + "_distances_common_lifetime.mat"), "result");

end


function vals = calcRow(i, cols, final, sigNorm, nOrig, truncate, paraT, measNames, n, nM)
% Distanzen von Reihe i zu den Reihen cols für alle Maße (Zeile m = Maß)
vals = NaN(nM, numel(cols));
for c = 1:numel(cols)
    j = cols(c);
    if truncate
        L = min(nOrig(i), nOrig(j)); % gemeinsame Lebensdauer (Anzahl Punkte)
        sig1 = struct('sl', final{i}(1:L,:));
        sig2 = struct('sl', final{j}(1:L,:));
        sig1n = struct('sl', sigNorm{i}(1:L,:));
        sig2n = struct('sl', sigNorm{j}(1:L,:));
        others = cellfun(@(A) A(1:L,:), final(setdiff(1:n, [i, j])), 'UniformOutput', false);
    else % wie im Originallauf: vollständige Reihen
        sig1 = struct('sl', final{i});
        sig2 = struct('sl', final{j});
        sig1n = struct('sl', sigNorm{i});
        sig2n = struct('sl', sigNorm{j});
        others = final(setdiff(1:n, [i, j]));
    end
    simMeasures = myfct_time_series_similarity_functions(sig1, sig2, others, sig1n, sig2n, ...
        paraT, 0, measNames, 0);
    for m = 1:nM
        vals(m, c) = simMeasures.(measNames(m));
    end
end
end


function v = getOpt(opts, name, default)
if isfield(opts, name), v = opts.(name); else, v = default; end
end


function key = findCategory(simMeasuresCategory, query)
% Kategorie zu einem Maß
fields = fieldnames(simMeasuresCategory);
for k = 1:numel(fields)
    if any(string(simMeasuresCategory.(fields{k})) == query)
        key = string(fields{k});
        return
    end
end
error('Maß "%s" in keiner Kategorie gefunden.', query);
end
