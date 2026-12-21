% Autor: Marcel Braig
% Datum: 14.12.2026
% Schleife über die Aufteilungen: Parameterwahl und Evaluation der Ähnlichkeitsmaße

function [evaluationTrain, evaluationTest, absolIdxTest] = myfct_similarity_measurement_loop(sig, parameter, parameterComb, ...
    numberRepetition, similarityMatrixAct, numberCrossVallPots, allDomains, domainNames, ...
    simMeasuresNames, actParFor, usePython, actPrognosis, evaluationType, skipTest)
% Optional: skipTest = true überspringt die Evaluation auf den Testdaten
if nargin < 14, skipTest = false; end

count = 1;

% Schleife über die Wiederholungen bzw. Target-Domänen

% Progress bar
total = numberRepetition * numberCrossVallPots; 
h = waitbar(0, 'Bitte warten...');

for countRepetition=1:numberRepetition 

    if similarityMatrixAct == 0
        % Stratifizierte Aufteilung in Töpfe für die Kreuzvalidierung
        if ismember("stratify", sig.Properties.VariableNames)
            crossVallSplits{countRepetition} = cvpartition( categorical(sig.stratify), ...
                'KFold', numberCrossVallPots, 'Stratify', true); 
        else % Aufteilung stratifiziert nach Domänentyp
            crossVallSplits{countRepetition} = cvpartition( categorical(sig.type), ...
                'KFold', numberCrossVallPots, 'Stratify', true);
        end
    else
        if allDomains == 0
            % Option 1: Training = alle Zeitreihen außer der Target-Domäne
            onesTrain = ~ (string( sig.type )  == domainNames{countRepetition});
            evaluationTrain.similarityMatrixTargetType{count} = domainNames{countRepetition};
            evaluationTest.similarityMatrixTargetType{count} = domainNames{countRepetition};
        else
            % Option 2: alle Zeitreihen für das Training
            onesTrain = boolean( ones(height(sig),1) );
        end
        % Test = alle Zeitreihen
        onesTest = boolean( ones(height(sig),1) );
        absolIdxTest{count} = find(onesTest);
    end

     % Schleife über die Aufteilungen (Kreuzvalidierung)

    for countCrossVall=1:numberCrossVallPots

        disp("Aktueller Durchlauf: " + num2str(count) + " von " + num2str(numberRepetition*numberCrossVallPots) );
        disp("Startzeit: " + toc);

        % Update progress bar 
        waitbar(count/total, h, sprintf("Durchlauf %d von %d\nStartzeit: %.2f h", count, total, toc/60/60));

        if similarityMatrixAct == 0
            onesTrain = crossVallSplits{countRepetition}.training(countCrossVall);
            onesTest= crossVallSplits{countRepetition}.test(countCrossVall);
            absolIdxTest{count} = find(onesTest); % Indexe von sig, wo Test-Daten
        end

        sigTrain = sig(onesTrain,:);
        sigTest = sig(onesTest,:);

        if any(simMeasuresNames == "mahalanobis")
            if max(parameter.mahalanobis.numWantedPoints) > height(sigTrain) || max(parameter.mahalanobis.numWantedPoints) > height(sigTest)
                error("Die Anzahl an Datenpunkte bei der Berechnung der Mahalanobis Distanz ist zu groß gewählt. " + ...
                    "Dadurch ergibt sich eine Singuläre Kovarianzmatrix! Bitte reduzieren!")
            end
        end

        % Normierte Signale
        normPara = myfct_normalize_signals(sigTrain.final, "normPara01", []); % Normierungsparameter nur aus den Trainingsdaten

        sigTrain_normalized = myfct_normalize_signals(sigTrain.final, "norm", normPara);
        sigTrain_normalized = table(sigTrain_normalized.sigNormalized, sigTrain.name, sigTrain.type);
        sigTrain_normalized.Properties.VariableNames = sigTrain.Properties.VariableNames(1:3);

        sigTest_normalized = myfct_normalize_signals(sigTest.final, "norm", normPara);
        sigTest_normalized = table(sigTest_normalized.sigNormalized, sigTest.name, sigTest.type);
        sigTest_normalized.Properties.VariableNames = sigTest.Properties.VariableNames(1:3);           

        [evaluationTest.numRowsTest{count}, ~] = size(sigTest);

        %% Ähnlichkeit Signale berechnen - zur Parameterauswahl
        % In Funktion Wechsel zwischen for/parfor Loop möglich

        disp("Parameterauswahl:");
        [evaluationTrain.similarityMatrix{count}, sigTrain, sigTrain_normalized, ...
            namesMeasureSeriesTrain, domainsMeasureSeriesTrain, evaluationTrain.timeTable{count}] ...
            = myfct_calc_similarity(sigTrain, sigTrain_normalized, parameterComb, 0, actParFor, simMeasuresNames, usePython); % Ähnlichkeit Signale berechnen

        %% Bestimme ähnlichste Messreihe (First Nearest Neighbour 1NN) - zur Parameterauswahl
        % Ähnlichste Messreihe(n) je Parameterkombination

        [evaluationTrain.mostSimilar{count}, evaluationTrain.mostSimilarIdx{count}] ...
            = myfct_determine_most_similar_series(evaluationTrain.similarityMatrix{count}, size(sigTrain,1), namesMeasureSeriesTrain); 

        %% Bewerte Auswahl der SimMeasures - zur Parameterauswahl

        if actPrognosis == 0 % Bewertung über SysLabels
            [evaluationTrain.evaluationScore{count}, evaluationTrain.evaluationScoreMean{count}, ...
                evaluationTrain.evaluationScoreVariance{count}, evaluationTrain.idxBestPara{count}, ...
                evaluationTrain.evaluationScoreNaNValues{count}, ~]  ...
                = myfct_evaluate_similarity_measures(sigTrain.type, [], evaluationTrain.mostSimilarIdx{count}, evaluationType);
        else % Bewertung über die Ausfallzeit
            lifetimes = cellfun(@(A) A.time(end), sigTrain.uncut); % Lebensdauer = letzte Aufnahmezeit
            [evaluationTrain.evaluationScore{count}, evaluationTrain.evaluationScoreMean{count}, ...
                evaluationTrain.evaluationScoreVariance{count}, evaluationTrain.idxBestPara{count}, ...
                evaluationTrain.evaluationScoreNaNValues{count}, ~]  = ...
                myfct_evaluate_similarity_measures([], lifetimes, evaluationTrain.mostSimilarIdx{count}, evaluationType);
        end


        %% Wenn mehrere beste Parameter: Wähle Index der Parameterkombination die im Schnitt am nächsten bei den 
        % Medianwerten der vorgegebenen Werte aller Parameter liegt
        evaluationTrain.idxBestPara_allowMultiple{count} = evaluationTrain.idxBestPara{count};
        if ~isempty(evaluationTrain.idxBestPara{count})
            numBestParaAll = cellfun( @numel, table2cell(evaluationTrain.idxBestPara{count}) ); % Anzahl bester Parameterkombinationen je Maß
            trueMoreBestParaAll = numBestParaAll > 1;
            idxMostBestParaAll = find(trueMoreBestParaAll);
            structNames = evaluationTrain.idxBestPara{count}.Properties.VariableNames; % Namen aller Messgrößen
        else
            idxMostBestParaAll = [];
        end

        for count1 = idxMostBestParaAll % Maße mit mehreren besten Parameterkombinationen

            idxMostBestPara = cell2mat( evaluationTrain.idxBestPara{count}.(count1) );
            mostBestPara = parameterComb.(structNames{count1})(idxMostBestPara,:); % Beste Parameterkombinationen
            mostBestPara = table2cell(mostBestPara);
            numericPara = all(cellfun(@isnumeric, mostBestPara), 1);

            % Für alle Parameter die keine Zahlen sind, prüfe, ob jeweils identische Strings
            diffStrings = 0;
            for noNum = find(~numericPara)
                if numel( unique( string(mostBestPara(:,noNum)) ) ) ~= 1
                    diffStrings = 1;
                end
            end

            % Berechne den Median der besten Parameterwerte
            if diffStrings == 1

                evaluationTrain.idxBestPara{count}.(count1) = {idxMostBestPara(1)}; % erste Kombination übernehmen
                warning("PROBLEM: Keine Auswahl der Parameterkombination mit den kleinsten Parameterwerten möglich. " + ...
                    "Da String Parameter existieren, von denen mind. einer unterschiedliche String Werte. " + ...
                    "Von Strings kann aber kein kleinster Wert angegeben werden. Ersetze die mehreren gefundenen besten " + ...
                    "Parameterkombinationen durch die erste Kombination - händisches Sichten der evaluationTrain.evaluationScoreMean empfohlen");

            else

                medianValues = mostBestPara(1,:);
                medianValues(:, numericPara) = num2cell( median( cell2mat(mostBestPara(:, numericPara)) , 1) ); % Median Werte der Parameter

                for curDim=find(numericPara) % Medianwert je numerischem Parameter (bzw. nächsthöherer Rasterwert)
                    temp = cell2mat(mostBestPara(:, curDim));
                    ind = find( temp >= cell2mat(medianValues(:, curDim)) );
                    medianValues{:, curDim}  = min(temp(ind)); % Finden des Minimums dieser Elemente
                end

                % Beste Kombination, die den Medianwerten am nächsten liegt
                distances = pdist2( cell2mat( medianValues(numericPara) ), cell2mat( mostBestPara(:, numericPara) ), "cityblock" );
                optima = min(distances);
                idxSelParComb = find(optima==distances);

                % Übernehme die Auswahl
                if length(idxSelParComb) == 1
                    evaluationTrain.idxBestPara{count}.(count1) = {idxMostBestPara(idxSelParComb)}; % Mediankombination übernehmen
                    disp("ERFOLGREICH: Ersetze die mehreren gefundenen besten Parameterkombinationen durch die Median-Parameterkombination. " + ...
                        "D.h. die Kombination bei der die Parameter im mittel am nähesten am Median aus den besten Parameterkombinationswerten liegt. " + ...
                        "Nutze City-Block Abstand um Abstände je Dimension zu verrechnen.")
                else
                    evaluationTrain.idxBestPara{count}.(count1) = {idxMostBestPara( idxSelParComb(1) )}; % erste Kombination übernehmen
                    warning("PROBLEM: Es gibt mehrere Parameterkombinationen die am nähesten zu den berechneten Medianwerten liegen, ..."+ ...
                        " wähle einfach die erste Parameterkombination - händisches Sichten der evaluationTrain.evaluationScoreMean empfohlen!")
                end

            end

        end


        % Herauspicken der besten Parameterkombination
        fn = fieldnames(parameterComb);
        keep = ismember(fn, simMeasuresNames);
        selected = struct();
        for k = find(keep)'
            selected.(fn{k}) = parameterComb.(fn{k});
        end
        evaluationTrain.parameterSel{count} = selected;
        measWithParas = fieldnames( evaluationTrain.parameterSel{count} );
        for i=1:numel(measWithParas) % Bei den Messgrößen die Parameter haben ...

            evaluationTrain.parameterSel{count}.(measWithParas{i}) ...
                = evaluationTrain.parameterSel{count}.(measWithParas{i}) ...
                (evaluationTrain.idxBestPara{count}.(measWithParas{i}){:},:); % ... Auswahl der besten Parameterkombination

            evaluationTrain.evaluationScoreMean_bestPara{count}.(measWithParas{i}) ...
                = evaluationTrain.evaluationScoreMean{count}.(measWithParas{i}){:} ...
                (evaluationTrain.idxBestPara{count}.(measWithParas{i}){:});

        end

        %% Ähnlichkeit Signale berechnen - zur Evaluation
        % Distanzen auf den Testdaten (optional überspringen)
        if skipTest
            count = count + 1;
            continue
        end
        disp("Evaluation:");
        % Kovarianz der Mahalanobis-Distanz nur aus den Trainingsreihen
        refIdxTest = find(onesTrain(onesTest)); % Zeilen von sigTest, die Trainingsreihen sind
        [evaluationTest.similarityMatrix{count}, sigTest, sigTest_normalized, evaluationTest.namesMeasureSeries{count}, ...
            evaluationTest.domainsMeasureSeries{count}, evaluationTest.timeTable{count}]  ...
            = myfct_calc_similarity(sigTest, sigTest_normalized, evaluationTrain.parameterSel{count}, 0, actParFor, ...
            simMeasuresNames, usePython, refIdxTest); % Ähnlichkeit Signale berechnen

        %% Bestimme ähnlichste Messreihe (First Nearest Neighbour 1NN) - zur Evaluation

        [evaluationTest.mostSimilar{count}, evaluationTest.mostSimilarIdx{count}] ...
            = myfct_determine_most_similar_series(evaluationTest.similarityMatrix{count}, ...
            evaluationTest.numRowsTest{count}, evaluationTest.namesMeasureSeries{count});

        %% Bewerte Auswahl der SimMeasures - zur Evaluation

        if actPrognosis == 0 % Bewertung über SysLabels
            [evaluationTest.evaluationScore{count}, evaluationTest.evaluationScoreMean{count}, evaluationTest.evaluationScoreVariance{count}, ~, ...
                evaluationTest.evaluationScoreNaNValues{count}, evaluationTest.evaluationScoreMedian{count}] ...
                = myfct_evaluate_similarity_measures(sigTest.type, [], evaluationTest.mostSimilarIdx{count}, evaluationType);
        else % Bewertung über die Ausfallzeit
            lifetimes = cellfun(@(A) A.time(end), sigTest.uncut); % Lebensdauer = letzte Aufnahmezeit
            [evaluationTest.evaluationScore{count}, evaluationTest.evaluationScoreMean{count}, evaluationTest.evaluationScoreVariance{count}, ~, ...
                evaluationTest.evaluationScoreNaNValues{count}, evaluationTest.evaluationScoreMedian{count}] ... 
                = myfct_evaluate_similarity_measures([], lifetimes, evaluationTest.mostSimilarIdx{count}, evaluationType);
        end

        count = count +1;

    end % Ende Schleife Aufteilungen

end % Ende Schleife Wiederholungen

close(h)

% Performance auf Trainings- und Testdaten je nach Modus

if similarityMatrixAct == 0 % EvaluateSimMeas: Performance auf den Testdaten, gemittelt über alle Iterationen
    % Mittelwert über alle Durchläufe
    evaluationTest.evaluationScoreFinalMean = array2table( mean(table2array(cat(1,evaluationTest.evaluationScoreMean{:})), 1), ...
        "VariableNames", evaluationTest.evaluationScoreMean{1}.Properties.VariableNames); % Mittelwerte über alle Durchläufe
    evaluationTest.evaluationScoreFinalVariance = array2table( mean(table2array(cat(1,evaluationTest.evaluationScoreVariance{:})), 1), ...
        "VariableNames", evaluationTest.evaluationScoreVariance{1}.Properties.VariableNames); % Varianzen über alle Durchläufe
    evaluationTest.evaluationScoreFinalMedian = array2table( mean(table2array(cat(1,evaluationTest.evaluationScoreMedian{:})), 1), ...
        "VariableNames", evaluationTest.evaluationScoreMedian{1}.Properties.VariableNames); % Median über alle Signale 
end

end