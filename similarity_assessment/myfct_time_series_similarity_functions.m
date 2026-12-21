% Autor: Marcel Braig
% Datum: 14.12.2026
% Berechnet die gewählten Ähnlichkeitsmaße für zwei Messreihen sig1 und sig2

function [simMeasures, simMeasuresNeededTime] = myfct_time_series_similarity_functions(sig1, sig2, ...
    allOtherSigs_sl, sig1_normalized, sig2_normalized, parameterComb, plotOpt, simMeasuresNames, usePython)
% Input:
% - sig1 = Signal 1
%           - sig1.after_downsampling: verschiedene Abtastraten und Längen möglich (table aus "time", "value")
%           - sig1.after_resamp_in_series: verschiedene Abtastraten zwischen den Messreihen und Längen möglich
%           - sig1.after_resamp_acc_series: identische Abtastraten, unterschiedliche Längen möglich
%           - sig1.sl: angepasstes Signal mit identischer Abtastrate (s) und Länge (l)
% - sig2 = Signal 2 (analog)
% - allOtherSigs_sl = alle restlichen angepassten Signale in Cell (für die Mahalanobis-Distanz)
% - sig1_normalized, sig2_normalized = auf [0, 1] normierte Signale (wenn die Zeit als weitere Dimension dient)
% - parameterComb = Parameterkombinationen der Maße
% - plotOpt = Plotten ja (1) / nein (0)
% - simMeasuresNames = Namen der zu berechnenden Maße
% Output:
% - simMeasures = Struktur mit den Ähnlichkeitsmaßen
% - simMeasuresNeededTime = Rechenzeit je Maß (Table mit einer Zeile)


simMeasuresNeededTime = table();

%% Minkowski Distance

if any(simMeasuresNames == "manhattan")
    % City-Block Distance / Manhattan Distance - Minkowski distance with exponent 1
    tic
    simMeasures.manhattan= pdist2(sig1.sl.value(:)', sig2.sl.value(:)', 'minkowski', 1);
    simMeasuresNeededTime.manhattan = toc;
end

if any(simMeasuresNames == "euclidean")
    % Euclidean Distance - Minkowski distance with exponent 2
    tic
    simMeasures.euclidean = pdist2(sig1.sl.value(:)', sig2.sl.value(:)', 'minkowski', 2);
    simMeasuresNeededTime.euclidean = toc;
end

if any(simMeasuresNames == "chebyshev")
    % Chebyshev Distance - Minkowski distance with exponent -> inf, Maximum Norm Distance
    tic
    simMeasures.chebyshev = pdist2(sig1.sl.value(:)', sig2.sl.value(:)', 'chebychev');
    simMeasuresNeededTime.chebyshev = toc;
end

if any(simMeasuresNames == "minNorm")
    % Minimum Norm Distance - Minkowski distance with exponent -> -inf
    tic
    simMeasures.minNorm = min(abs(sig1.sl.value - sig2.sl.value));
    simMeasuresNeededTime.minNorm = toc;

end


if any(simMeasuresNames == "mahalanobis")
    %% Mahalanobis Distance
    tic
    allOtherValues = cellfun(@(A) A.value, allOtherSigs_sl, 'UniformOutput', false);

    for i=1:size(parameterComb.mahalanobis, 1) % Für jede Parameterkombination
        simMeasures.mahalanobis(i) = calcMahalanobis(sig1.sl.value, sig2.sl.value, allOtherValues, parameterComb.mahalanobis.numWantedPoints(i));
    end
    simMeasuresNeededTime.mahalanobis = toc;
end

if any(simMeasuresNames == "sts")
    %% Short Time Series Distance (STS)
    tic
    if ~all( diff(sig1_normalized.sl.time) == diff(sig2_normalized.sl.time) )
        error("Beide Zeitreihen müssen dieselbe Samplingrate haben bei STS");
    end
    slope1 = diff(sig1_normalized.sl.value) ./ diff(sig1_normalized.sl.time);
    slope2 = diff(sig2_normalized.sl.value) ./ diff(sig2_normalized.sl.time);

    for i=1:size(parameterComb.sts, 1) % Für jede Parameterkombination
        simMeasures.sts(i) = pdist2(slope1(:)',slope2(:)', parameterComb.sts.distanceMeas(i));
    end
    simMeasuresNeededTime.sts = toc;
end

if any(simMeasuresNames == "dft")
    %% Discrete Fourier Transform (DFT)
    tic
    sampleFreq1 = 1/diff(sig1.sl.time(1:2));
    sampleFreq2 = 1/diff(sig2.sl.time(1:2));

    if plotOpt==1
        [~, freq1] = myfct_fft_and_powerspec(sig1.sl.value, sig1.sl.time, sampleFreq1, 1, 0, 1); % Plott
        [~, freq2] = myfct_fft_and_powerspec(sig2.sl.value, sig2.sl.time, sampleFreq2, 1, 0, 1);
    else
        [~, freq1] = myfct_fft_and_powerspec(sig1.sl.value, sig1.sl.time, sampleFreq1, 1, 0, 0);
        [~, freq2] = myfct_fft_and_powerspec(sig2.sl.value, sig2.sl.time, sampleFreq2, 1, 0, 0);
    end

    for i=1:size(parameterComb.dft, 1) % Für jede Parameterkombination
        if parameterComb.dft.numFreq(i) > size(freq1,1) || parameterComb.dft.numFreq(i) > size(freq2,1)
            warning(['Bei der Berechnung der DFT stehen nicht genug Frequenzanteile ', ... 
                ['in freq1 oder freq2 zur Verfügung da Signale zu wenige Zeitpunkte enthält, ...' ...
                '(benötigt: %d, vorhanden: %d). '], ... 
                'Setze Distanz auf Inf, da Parameterkombination nicht möglich!'], ... 
                parameterComb.dft.numFreq(i), min(size(freq1,1),size(freq2,1)) );
            simMeasures.dft(i) = inf;
        else
            simMeasures.dft(i) = pdist2(freq1{1:parameterComb.dft.numFreq(i),2}(:)',freq2{1:parameterComb.dft.numFreq(i),2}(:)', parameterComb.dft.distanceMeas(i));
        end
    end
    simMeasuresNeededTime.dft = toc;
end

if any(simMeasuresNames == "dissim")
    %% DISSIM
    tic
    simMeasures.dissim = calcDissim(sig1_normalized.sl, sig2_normalized.sl);
    simMeasuresNeededTime.dissim = toc;
end

if any(simMeasuresNames == "perCorrCoeff")
    %% Pearsons Correlation Coefficient
    tic
    simMeasures.perCorrCoeff = corr(sig1.sl.value, sig2.sl.value, 'Type','Pearson');
    simMeasures.perCorrCoeff = - simMeasures.perCorrCoeff; % Ähnlichste Messreihe hat kleinsten Wert
    simMeasuresNeededTime.perCorrCoeff = toc;
end

if any(simMeasuresNames == "speCorrCoeff")
    %% Spearman Correlation Coefficient
    tic
    simMeasures.speCorrCoeff = corr(sig1.sl.value, sig2.sl.value,'Type','Spearman');
    simMeasures.speCorrCoeff = - simMeasures.speCorrCoeff; % Ähnlichste Messreihe hat kleinsten Wert
    simMeasuresNeededTime.speCorrCoeff = toc;
end

if any(simMeasuresNames == "dissimIndexCrossCorr")
    %% Dissimilarity Index Based on the Cross-Correlation Function
    tic
    if plotOpt==1
        simMeasures.dissimIndexCrossCorr = calcDissSimCross(sig1.sl.value, sig2.sl.value, 1); % Für Plott
    else
        simMeasures.dissimIndexCrossCorr = calcDissSimCross(sig1.sl.value, sig2.sl.value, 0);
    end
    simMeasuresNeededTime.dissimIndexCrossCorr = toc;
end

if any(simMeasuresNames == "hausdorff")
    %% Hausdorff Distance
    % Beliebige Dimension (dim1, dim2, dim3, ...)
    tic
    sig1Arr = [sig1_normalized.sl.time, sig1_normalized.sl.value];
    sig2Arr = [sig2_normalized.sl.time, sig2_normalized.sl.value];

    for i=1:size(parameterComb.hausdorff, 1) % Für jede Parameterkombination
        if plotOpt==1
            [simMeasures.hausdorff(i), ~] = calcHausdorffDist(sig1Arr, sig2Arr, parameterComb.hausdorff.distanceMeas(i), 0, 1); % Für Plott
        else
            [simMeasures.hausdorff(i), ~] = calcHausdorffDist(sig1Arr, sig2Arr, parameterComb.hausdorff.distanceMeas(i), 1, 0);
        end

    end
    simMeasuresNeededTime.hausdorff = toc;
end

if any(simMeasuresNames == "dtw")
    %% Dynamic Time Warping (DTW)
    tic
    for i=1:size(parameterComb.dtw, 1) % Für jede Parameterkombination
        [simMeasures.dtw(i), IX,IY] = dtw(sig1.sl.value, sig2.sl.value, parameterComb.dtw.distMeas(i));
        if plotOpt==1
            dtw(sig1.sl.value, sig2.sl.value, parameterComb.dtw.distMeas(i)); % Für Plot
            plot(IX, IY, 'o-', [IX(1) IX(end)], [IY(1) IY(end)]);
        end
    end
    simMeasuresNeededTime.dtw = toc;
end

if any(simMeasuresNames == "edit")
    %% Edit Distance
    tic
    for i=1:size(parameterComb.edit, 1) % Für jede Parameterkombination
        simMeasures.edit(i) = edr(sig1.sl.value, sig2.sl.value, parameterComb.edit.tol(i), parameterComb.edit.distMeas(i));
        if plotOpt==1
            edr(sig1.sl.value, sig2.sl.value, parameterComb.edit.tol(i), parameterComb.edit.distMeas(i)); % Für Plot
        end
    end
    simMeasuresNeededTime.edit = toc;
end

if any(simMeasuresNames == "lcs")
    %% Longest Common Subsequence (LCSS)
    % Jede Anzahl an Variablen zulässig (dim1, dim2, dim3, ...)
    tic
    for i=1:size(parameterComb.lcs, 1) % Für jede Parameterkombination
        if plotOpt==1
            simMeasures.lcs(i) = calcLCS(sig1.sl.value, sig2.sl.value, parameterComb.lcs.eps(i) , Inf, parameterComb.lcs.normalizeLength(i), 1); % Für Plot
        else
            simMeasures.lcs(i) = calcLCS(sig1.sl.value, sig2.sl.value, parameterComb.lcs.eps(i) , Inf, parameterComb.lcs.normalizeLength(i), 0);
        end
        simMeasures.lcs(i) = - simMeasures.lcs(i); % Ähnlichste Messreihe hat kleinsten Wert

    end
    simMeasuresNeededTime.lcs = toc;
end

if any(simMeasuresNames == "mjc")
    %% Minimum Jump Cost dissimilarity (MJC) (Symmetrische Version)
    tic
    for i=1:size(parameterComb.mjc, 1) % Für jede Parameterkombination

        if plotOpt==1
            simMeasures.mjc(i) = calcMJC(sig1.sl.value, sig2.sl.value, parameterComb.mjc.betaVal(i), 1); % Für Plott
        else
            simMeasures.mjc(i) = calcMJC(sig1.sl.value, sig2.sl.value, parameterComb.mjc.betaVal(i), 0);
        end


    end
    simMeasuresNeededTime.mjc = toc;
end

if any(simMeasuresNames == "discFrechet")
    %% Discrete Frechet Distance
    % Jede Anzahl an Variablen zulässig (dim1, dim2, dim3, ...)
    tic
    for i=1:size(parameterComb.discFrechet, 1) % Für jede Parameterkombination
        if plotOpt==1
            [simMeasures.discFrechet(i), cSqSine] = calcDiscreteFrechetDist(sig1.sl.value, sig2.sl.value, parameterComb.discFrechet.distMeas(i), 1); % Für Plott
        else
            [simMeasures.discFrechet(i), cSqSine] = calcDiscreteFrechetDist(sig1.sl.value, sig2.sl.value, parameterComb.discFrechet.distMeas(i), 0);
        end
    end
    simMeasuresNeededTime.discFrechet = toc;
end


if any(simMeasuresNames == "nearNeig")
    %% Nearest Neighbour Distance
    tic
    for i=1:size(parameterComb.nearNeig, 1) % Für jede Parameterkombination
        if plotOpt==1
            simMeasures.nearNeig(i) = calcNearestNeighbourDistance(sig1_normalized.sl, sig2_normalized.sl, parameterComb.nearNeig.distMeas(i), 1); % Plot
        else
            simMeasures.nearNeig(i) = calcNearestNeighbourDistance(sig1_normalized.sl, sig2_normalized.sl, parameterComb.nearNeig.distMeas(i), 0);
        end
    end
    simMeasuresNeededTime.nearNeig = toc;
end

if any(simMeasuresNames == "swale")
    %% Sequence Weighted Alignment (SWALE)
    tic
    for i=1:size(parameterComb.swale, 1) % Für jede Parameterkombination
        % Implementierung nach der Originalveröffentlichung
        simMeasures.swale(i) = calcSequenceWeightedAlignment1(sig1.sl.value, sig2.sl.value, parameterComb.swale.p_sel(i), parameterComb.swale.r_sel(i), parameterComb.swale.epsilon(i), parameterComb.swale.normalizeLength(i));
        simMeasures.swale(i) = - simMeasures.swale(i);  % Ähnlichste Messreihe hat kleinsten Wert
    end
    simMeasuresNeededTime.swale = toc;
end

if any(simMeasuresNames == "spade")
    %% Spatial Assembly Distance (SpADe)
    tic
    for i=1:size(parameterComb.spade, 1) % Für jede Parameterkombination
        windSize = min( size(sig1_normalized.sl,1), size(sig2_normalized.sl,1) ) / parameterComb.spade.numValForwindSize(i) * ( sig1_normalized.sl.time(2) - sig1_normalized.sl.time(1) ); % Fensterbreite
        if windSize < 2*(sig1_normalized.sl.time(2) - sig1_normalized.sl.time(1))
            % Mindestens zwei Punkte je Fenster
            windSize = 2*(sig1_normalized.sl.time(2) - sig1_normalized.sl.time(1));
            warning("Die gewünschte Anzahl an übrig bleibenden Messwerten:" + num2str(parameterComb.spade.numValForwindSize(i)) + "bei Fensterung kann nicht erreicht werden, da Messreihen dafür zu wenig Punkte haben. Es wird die höchste mögliche Anzahl an übrig bleibenden Messwerten gewählt.");
        end
        stepSize = windSize;          % Fenstervorschub

        if ismember("W", parameterComb.spade.Properties.VariableNames) % ein W-Wert für W1 bis W4
            W1 = parameterComb.spade.W(i);
            W2 = parameterComb.spade.W(i);
            W3 = parameterComb.spade.W(i);
            W4 = parameterComb.spade.W(i);
        else
            W1 = parameterComb.spade.W1(i);
            W2 = parameterComb.spade.W2(i);
            W3 = parameterComb.spade.W3(i);
            W4 = parameterComb.spade.W4(i);
        end

        if plotOpt==1
            simMeasures.spade(i) = calcSpatialAssemblyDistance(sig1_normalized.sl, sig2_normalized.sl, windSize, stepSize, parameterComb.spade.w_amp(i), parameterComb.spade.w_shp(i), parameterComb.spade.epsilon(i), W1, W2, W3, W4, 1); % Für Plot
        else
            simMeasures.spade(i) = calcSpatialAssemblyDistance(sig1_normalized.sl, sig2_normalized.sl, windSize, stepSize, parameterComb.spade.w_amp(i), parameterComb.spade.w_shp(i), parameterComb.spade.epsilon(i), W1, W2, W3, W4, 0);
        end
    end
    simMeasuresNeededTime.spade = toc;
end

if any(simMeasuresNames == "amss")
    %% Angular Metric for Shape Similarity (AMSS)
    tic
    for i=1:size(parameterComb.amss, 1) % Für jede Parameterkombination

        % Glättung mit Moving-Average-Filter
        b = (1/parameterComb.amss.windowSize(i))*ones(1,parameterComb.amss.windowSize(i));
        a = 1;
        sig1Smoothed = sig1_normalized.sl;
        sig2Smoothed = sig2_normalized.sl;
        sig1Smoothed.value= filter(b, a, sig1_normalized.sl.value);
        sig2Smoothed.value = filter(b, a, sig2_normalized.sl.value);

        if plotOpt==1
            figure;
            plot(sig1_normalized.sl.time, sig1_normalized.sl.value, sig1Smoothed.time, sig1Smoothed.value)
            hold on;
            plot(sig2_normalized.sl.time, sig2_normalized.sl.value, sig2Smoothed.time, sig2Smoothed.value)
            hold off;
            legend('Sig1','Filtered Sig1', 'Sig2','Filtered Sig2')
        end

        % Berechne AMSS
        if plotOpt==1
            simMeasures.amss(i) = calcAngularMetricForShapeSimilarity(sig1Smoothed, sig2Smoothed, 1);% für Plott
        else
            simMeasures.amss(i) = calcAngularMetricForShapeSimilarity(sig1Smoothed, sig2Smoothed, 0);
        end
        simMeasures.amss(i) = - simMeasures.amss(i); % Ähnlichste Messreihe hat kleinsten Wert

    end
    simMeasuresNeededTime.amss = toc;
end


end