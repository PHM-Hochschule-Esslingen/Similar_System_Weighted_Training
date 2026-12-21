% Autor: Marcel Braig
% Datum: 14.12.2026
% Bewertet die Ähnlichkeitsmaße anhand der ähnlichsten Messreihen (Domänenlabels oder Lebensdauer)

function [evaluationScore, evaluationScoreMean, evaluationScoreVariance, idxBestPara, evaluationScoreNaNValues, evaluationScoreMedian] ... 
                = myfct_evaluate_similarity_measures(sigType, lifetimes, mostSimilarIdx, evaluationType)
% Input:
% - sigType = Signaltyp (z. B. Blendendurchmesser) für die Evaluation über SysLabels
% - lifetimes = Lebensdauern für die Evaluation über EoL
% - mostSimilarIdx = Indizes der ähnlichsten Messreihen (vertikal Signale, horizontal Maße)
% - evaluationType = "SysLabels_correct", "SysLabels_deviation" oder "EoL"
% Output:
% - evaluationScore = Score je Signal und Maß (SysLabels: Anteil richtiger Typen, EoL: Betrag der Lebensdauerabweichung)
% - evaluationScoreMean = Mittelwert über alle Signale
% - evaluationScoreVariance = Varianz über alle Signale
% - idxBestPara = Index der besten Parameterkombination
% - evaluationScoreNaNValues = Kennzeichnung von NaN-Werten
% - evaluationScoreMedian = Median über alle Signale

%% Berechne "evaluationScore"

if strcmp(evaluationType, "SysLabels_correct") % Option 1: Anteil richtiger Labels

    % Berechne evaluationScore (gibt an, ob richtig liegt)
    evaluationScore = cell(size(mostSimilarIdx));
    for row=1:size(sigType,1) % Für alle Messreihen
        for col=1:size(mostSimilarIdx, 2)
            numParaComb = size(mostSimilarIdx{row, col}{1},1); % Anzahl Parameterkombinationen
            evaluationScore{row,col} = cell(numParaComb,1); % Angabe ob richtiges Label
            for paraComb=1:numParaComb % Für alle Parameterkombinationen
                correct = strcmp( sigType{row}, sigType( mostSimilarIdx{row, col}{1}{paraComb,1}{1}{1} ) ); % Richtige Zuordnung -> 1
                evaluationScore{row,col}{paraComb} = mean(correct); % Mittelwert bei mehreren ähnlichsten Messreihen
            end
            evaluationScore{row,col} = array2table( evaluationScore{row,col}, ...
                "VariableNames", "korrekt", "RowNames", mostSimilarIdx{row, col}{1}.Properties.RowNames);
        end
    end
    evaluationScore = array2table(evaluationScore, ...
        "VariableNames", mostSimilarIdx.Properties.VariableNames, "RowNames", mostSimilarIdx.Properties.RowNames);

elseif strcmp(evaluationType, "SysLabels_deviation") % Option 2: Stärke der Labelabweichung

elseif strcmp(evaluationType, "EoL") % Option 3: Abweichung der Lebensdauer

    % Berechne evaluationScore (gibt an, wie stark die Lebensdauern abweichen)
    evaluationScore = cell(size(mostSimilarIdx));

    for row=1:length(lifetimes) % Für alle Messreihen
        for col=1:size(mostSimilarIdx, 2)
            numParaComb = size(mostSimilarIdx{row, col}{1},1); % Anzahl Parameterkombinationen
            evaluationScore{row,col} = cell(numParaComb,1); % Angabe Lebensdauerunterschied
            for paraComb=1:numParaComb % Für alle Parameterkombinationen
                correct = abs( lifetimes(mostSimilarIdx{row, col}{1}{paraComb,1}{1}{1}) - lifetimes(row) );
                % Betrag des Lebensdauerfehlers
                evaluationScore{row,col}{paraComb} = mean(correct); % Mittelwert bei mehreren ähnlichsten Messreihen
            end
            evaluationScore{row,col}= array2table( evaluationScore{row,col}, ...
                "VariableNames", "absPredEr", "RowNames", mostSimilarIdx{row, col}{1}.Properties.RowNames);
        end
    end
    evaluationScore = array2table(evaluationScore, ...
        "VariableNames", mostSimilarIdx.Properties.VariableNames, "RowNames", mostSimilarIdx.Properties.RowNames);

else
    error("Falscher Evaluationstyp angegeben");
end


%% Mittelwert über alle Signale und Index der besten Parameterkombination

checkIfPara = cellfun(@height, table2cell(mostSimilarIdx)); % Parameterauswahl oder finale Evaluation

if any(checkIfPara > 1, 'all')
    % Parameterauswahl: Score je Maß und Parameterkombination, Index der besten Kombination
    for col=1:size(mostSimilarIdx, 2) % Für alle SimMeasures
        calcMean = cellfun(@table2array, evaluationScore.(col), 'UniformOutput', false);
        calcMean = horzcat( calcMean{:} )';
        evaluationScoreNaNValues = fctCheckIfNaN(calcMean); % Warnung bei NaN-Werten
        evaluationScoreMean{1,col} = mean( cell2mat(calcMean), 1, "omitnan"); % Mittelwert über alle Signale (NaN ausgelassen)
        evaluationScoreVariance{1,col} = var( cell2mat(calcMean), 1, "omitnan"); % Streuung
    end
    % Evaluationsart
    if strcmp(evaluationType, "SysLabels_correct") || strcmp(evaluationType, "SysLabels_deviation") % größerer Wert ist besser
        [valueBestPara, ~] = cellfun(@max, evaluationScoreMean);
        [idxBestPara] = cellfun( @(a,b) find(a==b), evaluationScoreMean, num2cell(valueBestPara), 'UniformOutput', false); % alle maximalen Indizes
    elseif strcmp(evaluationType, "EoL") % kleinere Abweichung ist besser
        [valueBestPara, ~] = cellfun(@min, evaluationScoreMean);
        [idxBestPara] = cellfun( @(a,b) find(a==b), evaluationScoreMean, num2cell(valueBestPara), 'UniformOutput', false); % alle minimalen Indizes
    else
        error("Falsche Evaluationsauswahl");
    end

    moreBestPara = cellfun(@numel, idxBestPara)>1;
    if any( moreBestPara ) % Warnung bei mehreren gleich guten Parameterkombinationen
        warning( "Mehrere Parameterkombinationen sind gleich gut bei:" +  ...
            strjoin( string(evaluationScore.Properties.VariableNames(moreBestPara)) ) )
    end

    evaluationScoreMean = array2table(evaluationScoreMean,"VariableNames", evaluationScore.Properties.VariableNames);
    evaluationScoreVariance = array2table(evaluationScoreVariance,"VariableNames", evaluationScore.Properties.VariableNames);
    idxBestPara = array2table(idxBestPara, "VariableNames", evaluationScore.Properties.VariableNames);

    evaluationScoreMedian = [];

else
    % Finale Evaluation: Score je Maß gemittelt über alle Messreihen
    calcMean = cellfun(@table2array, table2array(evaluationScore), 'UniformOutput', false);
    calcMean = cellfun(@cell2mat, calcMean, 'UniformOutput', false);
    evaluationScoreNaNValues = fctCheckIfNaN(calcMean); % Warnung bei NaN-Werten
    evaluationScoreMean =  array2table( mean( cell2mat(calcMean), 1, "omitnan"), ...
        "VariableNames", evaluationScore.Properties.VariableNames); % Mittelwert über alle Signale (NaN ausgelassen)
    evaluationScoreVariance =  array2table( var( cell2mat(calcMean), 1, "omitnan"), ...
        "VariableNames", evaluationScore.Properties.VariableNames); % Streuung
    evaluationScoreMedian =  array2table( median( cell2mat(calcMean), 1, "omitnan"), ...
        "VariableNames", evaluationScore.Properties.VariableNames); % Median über alle Signale
    idxBestPara = [];

end

end

function evaluationScoreNaNValues = fctCheckIfNaN(calcMean) % Warnung bei NaN-Werten

    evaluationScoreNaNValues = isnan(cell2mat(calcMean));

    if any(evaluationScoreNaNValues)
        [row, col] = find(evaluationScoreNaNValues);
        disp("Warnung: NaN Wert aufgetreten bei evaluationScoreMean Berechnung, in Zeile;Spalte. Wird ignoriert bei der Mittelwertbildung.");
        disp(row);
        disp(col);
    end

end
