% Autor: Marcel Braig
% Datum: 14.12.2026
% Berechnet Matrix in der die Ähnlichkeitswerte stehen

function [similarityMatrix, sig, sig_normalized, namesMeasureSeries, domainsMeasureSeries, timeTable] ...
    = myfct_calc_similarity(sig, sig_normalized, parameterComb, plotOpt, actParFor, simMeasuresNames, usePython, refIdx)
% Optional: refIdx = Referenzreihen (Zeilen von sig) für die Kovarianz der Mahalanobis-Distanz (Standard: alle)

[rows, ~] = size(sig); 
if nargin < 8 || isempty(refIdx), refIdx = 1:rows; end % Referenzreihen Mahalanobis (Standard: alle)

%% Bilde Ähnlichkeitsmatrix
while 1 % doppelte Namen mit angehängtem _ eindeutig machen
    namesMeasureSeries = [sig{1:rows,"name"}]; % Namen Messreihen
    [~, w] = unique( namesMeasureSeries, 'stable' );
    duplicate_indices = setdiff( 1:numel(namesMeasureSeries), w );
    if isempty(duplicate_indices)
        break;
    end
    k = duplicate_indices(1);
    sig{k,"name"} = {[namesMeasureSeries{k} '_']};
    sig_normalized{k,"name"} = {[namesMeasureSeries{k} '_']};
    disp("Nicht eindeutige Benennung der Messreihen!");
end
domainsMeasureSeries = [sig{1:rows,"type"}];
similarityMatrix = cell2table(cell(rows, rows), 'VariableNames', strcat('..._zu_', namesMeasureSeries), ...
    'RowNames', strcat('Aehnlichkeit_von_', namesMeasureSeries));

%% Berechne Ähnlichkeit
% von row zu col
if actParFor == 1
    parfor row=1:rows % Für jede row (jede Zeitreihe)
        [similarityMatrixRow, timeTableRow] = myfct_helperCallInParFor(sig, sig_normalized, row, ...
            rows, namesMeasureSeries, parameterComb, plotOpt, simMeasuresNames, usePython, refIdx); % ... für jede col (Skriptaufruf)
        similarityMatrix(row,:) = similarityMatrixRow;
        timeTable(row,:) = array2table( sum(timeTableRow{:,:},1), "VariableNames",  timeTableRow.Properties.VariableNames );
    end
else
    for row=1:rows % Für jede row (jede Zeitreihe)
        [similarityMatrixRow, timeTableRow] = myfct_helperCallInParFor(sig, sig_normalized, row, ...
            rows, namesMeasureSeries, parameterComb, plotOpt, simMeasuresNames, usePython, refIdx); % ... für jede col (Skriptaufruf)
        similarityMatrix(row,:) = similarityMatrixRow;
        timeTable(row,:) = array2table( sum(timeTableRow{:,:},1), "VariableNames",  timeTableRow.Properties.VariableNames );
    end
end

similarityMatrix = struct('values', similarityMatrix, 'parameterCombs', parameterComb);
timeTable = array2table( sum(timeTable{:,:},1), "VariableNames",  timeTable.Properties.VariableNames );

end
