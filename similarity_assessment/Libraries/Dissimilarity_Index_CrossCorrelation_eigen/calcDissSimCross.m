% Autor: Marcel Braig
% Datum: 14.12.2026
% Berechnet Dissimilarity Index based on the Cross-Correlation Function 

function dissCross = calcDissSimCross(sig1, sig2, plotTrue)
% Input:
% - sig1 = Signal 1
% - sig2 = Signal 2
% - plotTrue = 1-> plotten
% Output:
% - dissCross = Dissimilarity Index based on the Cross-Correlation Function 

[similarity, lag] = xcorr(sig1, sig2); % Berechne Cross-Correlation
similarityNorm = similarity/sqrt(sum(abs(sig1).^2)*sum(abs(sig2).^2)); % Normalization wird beschrieben in: http://gaidi.ca/weblog/normalizing-a-cross-correlation-in-matlab
similarityNormSquared = similarityNorm.^2;
dissCross = exp( - sqrt( (1- round(similarityNormSquared(lag==0),10) ) / sum(similarityNormSquared) ) );
dissCross = - dissCross; % Ähnlichste Messreihe hat kleinsten Wert

if plotTrue==1
    figure
    plot(lag, similarityNormSquared);
    xlabel("Zeitliche Verschienung der Signale");
    ylabel("Ähnlichkeit (je nach Verschiebung)");
end

end
