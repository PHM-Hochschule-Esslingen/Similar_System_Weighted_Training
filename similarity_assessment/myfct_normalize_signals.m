% Autor: Marcel Braig
% Datum: 14.12.2026
% Berechnet Normierungsparameter für den Bereich [0, 1] bzw. normiert die Signale

function normalizationResults = myfct_normalize_signals(signals, whatToDo, normPara)

% Input:
% - signals = Signale (Cell-Vektor, je Element eine Zeitreihe als Table)
% - whatToDo = "norm" (normieren) oder "normPara01" (Normierungsparameter für den Bereich 0 bis 1)
% - normPara = Normierungsparameter (für "norm")

% Output:
% - normalizationResults = Normalisierungsparameter oder normalisierte signals

if whatToDo == "normPara01"

    combinedSignals = vertcat(signals{:});
    normalizationResults.maxValue = max( table2array( combinedSignals ) ); % Maximum für Zeitwerte und alle Signalwerte
    normalizationResults.minValue = min( table2array( combinedSignals ) ); % Minimum für Zeitwerte und alle Signalwerte

elseif whatToDo == "norm"

    for i=1:size(signals, 1) % Für alle Zeitreihen
        normalizationResults.sigNormalized{i,1} = array2table( ( table2array(signals{i}) - normPara.minValue ) ./ (normPara.maxValue - normPara.minValue), 'VariableNames', [signals{i}.Properties.VariableNames]);
    end

end

