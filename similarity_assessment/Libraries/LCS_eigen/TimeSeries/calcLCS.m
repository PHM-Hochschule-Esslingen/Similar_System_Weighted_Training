% Autor: Marcel Braig
% Datum: 14.12.2026
% Berechnet die Longest Common Subsequence (LCS) für beliebig viele Variablen

function lcs = calcLCS(sig1, sig2, eps, delta, normalizeLength, plotTrue)
% Input
% - sig1: Signal 1 (jede Spalte eine Variable)
% - sig2: Signal 2 (jede Spalte eine Variable)
% - eps: Grenzwert, unterhalb dessen Messwerte als identisch gelten
% - delta: maximaler Indexunterschied, bei dem noch verglichen wird (klassisch delta = Inf, wie in der Originalveröffentlichung)
% - normalizeLength: 1 -> LCS mit der Länge der kürzeren Messreihe normieren (für unverlängerte Messreihen)
% - plotTrue: 1 -> Kostenmatrix, Pfadmatrix und Matching plotten
% Output:
% - lcs: LCS (bei normalizeLength = 1 normiert mit der Länge der kürzeren Messreihe)

% Anzahl Messpunkte
lengthSig1 = size(sig1, 1);
lengthSig2 = size(sig2, 1);

% Kostenmatrix mit zusätzlicher Nullzeile und -spalte
costMat = zeros(lengthSig1+1, lengthSig2+1); % Kostenmatrix (Zahlenwert in Kästchen)
pathMat = NaN(lengthSig1+1, lengthSig2+1); % Pfadmatrix (0 = diagonal, 1 = links, 2 = oben)

% costMat und pathMat iterativ füllen
for i=2:lengthSig1+1
    for j=2:lengthSig2+1 % alle Elemente von sig2
        if ( all( abs( sig1(i-1,:) - sig2(j-1,:) ) < eps ) ) && (abs(i-j) <= delta)
            costMat(i,j) = 1 + costMat(i-1,j-1); % Match
            pathMat(i,j) = 0; % gehe diagonal zurück
        else
            [costMat(i,j), idxMax] = max( [costMat(i,j-1), costMat(i-1,j)] ); % Kein Match
            if idxMax == 1 % gehe links zurück
                pathMat(i,j) = 1;
            elseif idxMax == 2 % gehe oben zurück
                pathMat(i,j) = 2;
            end
        end
    end
end

% Bestimme LCS-Wert
lcs = costMat(end,end); % unnormiert
if normalizeLength == 1
    lcs = lcs / min(lengthSig1 , lengthSig2 ); % normiert mit Länge der kürzeren Messreihe
end

if plotTrue==1

    % Besten Pfad von unten rechts zurückverfolgen (diagonale Schritte = Match)
    bestPathMatches = array2table( NaN(lengthSig1+lengthSig2, 2), 'VariableNames', ["Index sig1", "Index sig2"] );
    i = lengthSig1;
    j = lengthSig2;
    rowTable = 1;
    while i>=1 && j>=1
        if pathMat(i+1,j+1)==0 % matche + gehe diagonal zurück
            bestPathMatches(rowTable,:) = {i, j};
            rowTable = rowTable + 1;
            i = i - 1;
            j = j - 1;
        elseif pathMat(i+1,j+1)==1 % gehe links zurück
            j = j - 1;
        elseif pathMat(i+1,j+1)==2 % gehe oben zurück
            i = i - 1;
        end
    end
    bestPathMatches = rmmissing(bestPathMatches); % Kürze Tablelänge ein (lösche Zeilen mit NaN)

    % Plott
    figure
    subplot(2,3,1:3)
    plot(sig1);
    hold on
    plot(sig2);
    hold off
    legend("sig1", "sig2");
    subplot(2,3,4)
    h = heatmap(costMat);
    h.XDisplayLabels = [0:lengthSig2];
    h.YDisplayLabels = [0:lengthSig1];
    title("Kostenmatrix")
    xlabel("sig2")
    ylabel("sig1")
    subplot(2,3,5)
    h = heatmap(pathMat);
    h.XDisplayLabels = [0:lengthSig2];
    h.YDisplayLabels = [0:lengthSig1];
    title("Pathmatrix: 0-diag, 1-links, 2-hoch")
    xlabel("sig2")
    ylabel("sig1")
    subplot(2,3,6)
    linearIndexes = sub2ind(size(pathMat), bestPathMatches.("Index sig1")+1, bestPathMatches.("Index sig2")+1);
    pathInPathMat= pathMat;
    pathInPathMat(linearIndexes) = NaN;
    h = heatmap(pathInPathMat);
    h.XDisplayLabels = [0:lengthSig2];
    h.YDisplayLabels = [0:lengthSig1];
    title("Path")
    xlabel("sig2")
    ylabel("sig1")

end

end

