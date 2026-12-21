% Autor: Marcel Braig
% Datum: 14.12.2026

function features = myfct_calculate_statistic_features(refSignal, signal, featureNames)
% Berechnet statistische Features auf einem Signal
% Input:
% - refSignal: "x-Achse" auf dem das "signal" aufgetragen wird (klassisch die Zeit)
% - signal: Signal, auf dem die Features berechnet werden sollen
% - featureNames: Welche Features berechnet werden sollen
% Output:
% - features: Berechnete Features

% Table in Array
refSignalArr = table2array(refSignal);
signalArr = table2array(signal);

%% Klassische Features

if ismember("raw", featureNames) %Basissignal
    eval("features.raw_" + signal.Properties.VariableNames + "= signalArr(end);");
end

if ismember("slope", featureNames) %Steigung
    p = polyfit(refSignalArr, signalArr, 1);
    eval("features.slope_" + signal.Properties.VariableNames + "= p(1);");
end

if ismember("slope_var2", featureNames) % Steigung zwischen erstem und letztem Punkt
    eval("features.slope_" + signal.Properties.VariableNames + "= (signalArr(end) - signalArr(1)) / (refSignalArr(end) - refSignalArr(1));");
end

if ismember("mean", featureNames) %Mittelwert
eval("features.mean_" + signal.Properties.VariableNames + "= mean(signalArr);");
end

if ismember("maximum", featureNames) %Maximum
eval("features.maximum_" + signal.Properties.VariableNames + "= max(signalArr);");
end

if ismember("minimum", featureNames) %Minimum
eval("features.minimum_" + signal.Properties.VariableNames + "= min(signalArr);");
end

if ismember("pe2pe", featureNames) %Peak to peak
eval("features.pe2pe_" + signal.Properties.VariableNames + "= max(signalArr) - min(signalArr);");
end

if ismember("absMean", featureNames) %Absoluter Mittelwert
eval("features.absMean_" + signal.Properties.VariableNames + "= mean(abs(signalArr));");
end

if ismember("skewness", featureNames) %Schiefe
eval("features.skewness_" + signal.Properties.VariableNames + "= skewness(signalArr);");
end

if ismember("kurtosis", featureNames) %Kurtosis (Wölbung)
eval("features.kurtosis_" + signal.Properties.VariableNames + "= kurtosis(signalArr);");
end

if ismember("deviation", featureNames) %Standardabweichung
eval("features.deviation_" + signal.Properties.VariableNames + "= std(signalArr);");
end

if ismember("variance", featureNames) %Varianz
eval("features.variance_" + signal.Properties.VariableNames + "= var(signalArr);");
end

if ismember("peak", featureNames) %Peak Value
    eval("features.peak_" + signal.Properties.VariableNames + "= max(abs(signalArr));");
end

if ismember("rms", featureNames) %RMS
    eval("features.RMS_" + signal.Properties.VariableNames + "= rms(signalArr);");
end

if ismember("crestFactor", featureNames) %Crest Factor
eval("features.crestFactor_" + signal.Properties.VariableNames + "= peak2rms(signalArr);");
end

if ismember("clearFactor", featureNames) %Clearance Factor
    eval("features.clearFactor_" + signal.Properties.VariableNames + "= max(abs(signalArr))/(mean(sqrt(abs(signalArr)))^2);");
end

if ismember("impFactor", featureNames) %Impulse Factor
    eval("features.impFactor_" + signal.Properties.VariableNames + "= max(abs(signalArr))/mean(abs(signalArr));");
end

if ismember("shapeFactor", featureNames) %Shape Factor
    eval("features.shapeFactor_" + signal.Properties.VariableNames + "= rms(signalArr)/mean(abs(signalArr));");
end

if ismember("sinad", featureNames) %SINAD (Signal to Noise and Distortion Ratio)
    eval("features.SINAD_" + signal.Properties.VariableNames + "= sinad(signalArr);");
end

if ismember("snr", featureNames) %SNR (Signal-to-Noise Ratio)
    eval("features.SNR_" + signal.Properties.VariableNames + "= snr(signalArr);");
end

if ismember("thd", featureNames) %THD (Total Harmonic Distortion)
    eval("features.THD_" + signal.Properties.VariableNames + "= thd(signalArr);");
end

% Quelle der meisten Größen: https://de.mathworks.com/help/predmaint/ug/signal-features.html


features = struct2table(features);

end