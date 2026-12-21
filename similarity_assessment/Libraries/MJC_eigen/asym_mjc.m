% Autor: Marcel Braig
% Datum: 14.12.2026
% Berechnet die asymmetrische Minimum Jump Cost Dissimilarity durch Aufruf der Funktion cmin

function [d12, jumps] = asym_mjc(sig1, sig2, betaVal, plotTrue)


% Standardabweichung je Messreihe
stdValue1 = std(sig1);
stdValue2 = std(sig2);
stdValue = (stdValue1 + stdValue2) / 2;

if length(stdValue) > 1
    stdValue = sqrt( sum( stdValue.^2 ) );
end

phi = ( betaVal * 4 * stdValue ) / min(size(sig1,1), size(sig2,1)); % Kosten für einen Zeitschritt

% Berechne die asymmetrische MJC
t1 = 1;
t2 = 1;
d12 = 0; % Anfangskosten
n=1;
while t1<=size(sig1, 1) && t2<=size(sig2, 1) 
    [cminValue, t1, t2] = cmin(sig1, t1, sig2, t2, phi); % Sprung von 1 nach 2
    d12 = d12 + cminValue;
    jumps{n}.start = [t1-1, sig1(t1-1)]; % für Plott
    jumps{n}.head = [t2-1, sig2(t2-1)]; % für Plott
    n = n + 1;
    if t1>size(sig1, 1) || t2>size(sig2, 1) % Wenn nach Sprung von 1 nach 2 Ende erreicht
        break
    end
    [cminValue, t2, t1] = cmin(sig2, t2, sig1, t1, phi); % Rücksprung von 2 nach 1
    d12 = d12 + cminValue;
    jumps{n}.start = [t2-1, sig2(t2-1)]; % für Plott
    jumps{n}.head = [t1-1, sig1(t1-1)]; % für Plott
    n = n + 1;
end

end