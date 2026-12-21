% Autor: Marcel Braig
% Datum: 14.12.2026
% Bestimmt die ähnlichste(n) Messreihe(n) (1-NN, bei Gleichstand alle)

function [mostSimilar, mostSimilarIdx] = myfct_determine_most_similar_series(similarityMatrix, rows, namesMeasureSeries)
% Output:
% - mostSimilar = Ähnlichste Messreihe(n) (für jede SimMeasure Parameterkombination eine Zeile)
% - mostSimilarIdx = Index der ähnlichste(n) Messreihe(n) (für jede SimMeasure Parameterkombination eine Zeile)

% Bestimme für jede Messreihe die ähnlichste Messreihe (für jede SimMeasure)
namesSimilarityMeasure = string(fieldnames(similarityMatrix.values{1,1}{1,1}) ); % Namen SimMeasure
tempTable = cell(rows, size(namesSimilarityMeasure,1));
mostSimilar = cell2table(tempTable, 'VariableNames', namesSimilarityMeasure, 'RowNames', namesMeasureSeries);
mostSimilarIdx = cell2table(tempTable, 'VariableNames', namesSimilarityMeasure, 'RowNames', namesMeasureSeries);

for row=1:rows

    for col=1:size(mostSimilar,2)  % Für jede SimMeasure
        index = []; 

        for otherMeas=1:rows % Für jede andere Messreihe
            index(:, otherMeas) = similarityMatrix.values{row, otherMeas}{1,1}.(namesSimilarityMeasure(col)); % Ähnlichkeitsmesswerte - horizontal 
            if row==otherMeas % Vergleich der Messreihe mit sich selbst
                index(:, otherMeas) = NaN;
            end
        end
        numParaCombs = size(index,1); % Anzahl Parameterkombinationen der SimMeasure

        for par=1:numParaCombs % Für jede Parameterkombination der Messreihe
            [minValue, ~] = min(index(par,:), [], 2);
            if isnan(minValue)
                minIdx{par,1} = [];
            else
                minIdx{par,1} = find(index(par,:) == minValue);
            end
            mostSimilar.(namesSimilarityMeasure(col)){row}{par,:} = namesMeasureSeries(minIdx{par,1}); % Trage Name der ähnlichsten Messreihe ein
            mostSimilarIdx.(namesSimilarityMeasure(col)){row}{par,:} = {[minIdx{par,1}]}; % Trage Index der ähnlichsten Messreihe ein
        end

        mostSimilar{row, col}{1} = array2table(mostSimilar{row, col}{1}, ...
            "RowNames", combvec("PC" + string(1:numParaCombs)), ...
            "VariableNames", "MostSimilar");
        mostSimilarIdx{row, col}{1} = array2table(mostSimilarIdx{row, col}{1}, ...
            "RowNames", combvec("PC" + string(1:numParaCombs)), ...
            "VariableNames", "MostSimilar");

    end
end

end

