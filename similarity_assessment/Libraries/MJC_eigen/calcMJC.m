% Autor: Marcel Braig
% Datum: 14.12.2026
% Berechnet die symmetrische Minimum Jump Cost Dissimilarity durch Aufruf der Funktion asym_mjc

function sym_mjc = calcMJC(sig1, sig2, betaVal, plotTrue)
%Input:
% - sig1: Vektor mit Signalwerten
% - sig2: Vektor mit Signalwerten
% - betaVal: Parameter, der steuert, wie aufwändig ein Zeitschritt ist
% - plotTrue: Plotten der Jumps (0=nein, 1=ja)
%Output:
% - sym_mjc: symmetrische Jump Cost Dissimilarity

[d12, jumps.start1to2] = asym_mjc(sig1, sig2, betaVal, plotTrue);

[d21, jumps.start2to1] = asym_mjc(sig2, sig1, betaVal, plotTrue);

if plotTrue==1
    % Plott
    figure
    subplot(2,1,1)
    plot(1:1:length(sig1), sig1, 1:1:length(sig2), sig2)
    legend("sig1", "sig2")
    title("1 to 2")
    for i=1:numel(jumps.start1to2)
        myfct_draw_arrow(jumps.start1to2{1,i}.start, jumps.start1to2{1,i}.head)
    end
    subplot(2,1,2)
    plot(1:1:length(sig1), sig1, 1:1:length(sig2), sig2)
    legend("sig1", "sig2")
    title("2 to 1")
    for i=1:numel(jumps.start2to1)
        myfct_draw_arrow(jumps.start2to1{1,i}.start, jumps.start2to1{1,i}.head)
    end
end

% Symmetrische Messgröße
sym_mjc = min(d12, d21);

end