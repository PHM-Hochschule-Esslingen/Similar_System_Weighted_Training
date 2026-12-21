% Autor: Marcel Braig
% Datum: 14.12.2026
% Berechnet eine Zeile der Distanzmatrix (Aufruf in for oder parfor)

function [similarityMatrixRow, timeTableRow] = myfct_helperCallInParFor(sig, sig_normalized, row, rows, namesMeasureSeries, parameterComb, plotOpt, simMeasuresNames, usePython, refIdx)
% refIdx = Referenzreihen (Zeilen von sig) für die Kovarianz der Mahalanobis-Distanz (Standard: alle Zeilen)
if nargin < 10 || isempty(refIdx), refIdx = 1:rows; end

similarityMatrixRow = cell2table(cell(1, rows), 'VariableNames', namesMeasureSeries, 'RowNames', [sig{row,2}]);
timeTableRow = table();
for col=1:rows

    % Indexe des Signals 1 (Row)
    sig1 = struct();
    sig1_normalized = struct();
    sig1.sl = sig.final{row};
    sig1_normalized.sl = sig_normalized.final{row};

    % Indexe des Signals 2 (Col)
    sig2 = struct();
    sig2_normalized = struct();
    sig2.sl = sig.final{col};
    sig2_normalized.sl = sig_normalized.final{col};

    allOtherSigs_sl= sig.final(setdiff(refIdx,[col, row])); % übrige Referenzreihen

    % Ähnlichkeitsmessung
    [simMeasures, simMeasuresNeededTime] = myfct_time_series_similarity_functions( sig1, sig2, allOtherSigs_sl, sig1_normalized, sig2_normalized, parameterComb, plotOpt, simMeasuresNames, usePython);
    similarityMatrixRow{1,col} = {simMeasures};
    timeTableRow(col,:) =  simMeasuresNeededTime;

end
disp("       Signal " + num2str(row) + " von " + num2str(rows) );

end