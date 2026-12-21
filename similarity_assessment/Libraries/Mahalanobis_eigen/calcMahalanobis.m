% Autor: Marcel Braig
% Datum: 14.12.2026
% Berechnet die Mahalanobis Distanz

function maha = calcMahalanobis(sig1, sig2, allOtherSigs_sl, numWantedPoints) 
% Input:
% - sig1 = Signal 1 (angepasst: gleiche Sampling-Rate und Länge)
% - sig2 = Signal 2 (angepasst: gleiche Sampling-Rate und Länge)
% - allOtherSigs_sl = alle übrigen angepassten Signale (Cell)
% - numWantedPoints = Anzahl Datenpunkte nach dem Kürzen (0 = nicht kürzen)
% Output:
% - maha = Mahalanobis-Distanz

% Zusammentragen aller Messreihen (sig1, sig2 und alle anderen) 
for i=1:length(allOtherSigs_sl)
    sigRestValue(:,i) = allOtherSigs_sl{i}; % Alle anderen Messreihen außer sig1 und sig2
end
allMeasures = [sig1, sig2, sigRestValue]'; % Jede Zeile eine Messreihe

% Messreihen kürzen
if numWantedPoints ~= 0
    % Verteilte Intervallgrenzen wählen
    idx = round( linspace(1, size(allMeasures,2), numWantedPoints+1) ); % numWantedPoints Intervalle
    idx(1) = 0; % Schleife unten beginnt bei Index 1
    % Mittelwert je Intervall
    allMeasuresShortened = NaN(size(allMeasures,1), length(idx)-1);
    for i=1:size(allMeasures,1) % Für jede Messreihe
        for j=1:length(idx)-1 % Für jede Stelle in idx
            allMeasuresShortened(i,j) = mean( allMeasures( i, idx(j)+1:idx(j+1) ), 2 ); % Jede Zeile eine gekürzte Messreihe
        end
    end
else
    allMeasuresShortened = allMeasures;
end

% Berechne Mahalanobis Distanz

if all(sig1 == sig2)
    covMatrix = cov( [allMeasuresShortened(1,:); allMeasuresShortened(3:end,:)] );
else
    covMatrix = cov(allMeasuresShortened);
end

% Pseudoinverse, falls die Kovarianzmatrix singulär ist
maha = sqrt( (allMeasuresShortened(1,:) - allMeasuresShortened(2,:))* pinv(covMatrix) * (allMeasuresShortened(1,:) - allMeasuresShortened(2,:))');


end

