% Autor: Marcel Braig
% Datum: 14.12.2026
% Berechnet die Spatial Assembly Distance (SpADe) (selbst implementiert)


function SpADe = calcSpatialAssemblyDistance(sig1, sig2, windSize, stepSize, w_amp, w_shp, epsilon, W1, W2, W3, W4, plotTrue)
% Input:
% - sig1 = Messreihe 1 (Table aus "time" und "signal"), Spalten = Variablen
% - sig2 = Messreihe 2 (Table aus "time" und "signal")
% - weitere Parameter siehe Originalveröffentlichung zu SpADe
% - plotTrue = Plot ja (1) / nein (0)
% Output:
% - SpADe = Spatial Assembly Distance

Q = sig1;   % Zeitreihe 1
D = sig2;   % Zeitreihe 2

% 1. Berechne LocalPatterns
windSize;
stepSize; % Fenstervorschub

% Berechne Mittelwert (theta_amp) und Steigung (theta_shp)


% Local Patterns je Zeitreihe (Fensterbreite in Zeiteinheiten)
localPatternsQ = myfct_moving_window_signalBased(Q, "time", stepSize, windSize, "value", "mid", "int", ["mean", "slope"]);
localPatternsD = myfct_moving_window_signalBased(D, "time", stepSize, windSize, "value", "mid", "int", ["mean", "slope"]);

if plotTrue==1
    figure
    hold on
    plot(Q.time, Q.value)
    plot(localPatternsQ.time, localPatternsQ.slope_value)
    plot(localPatternsQ.time, localPatternsQ.mean_value)
    hold off
    legend("raw", "slope", "mean")
    grid
end

% LocalPatterns
localPatternsQ = table(localPatternsQ.time, localPatternsQ.mean_value, localPatternsQ.slope_value, ones(length(localPatternsQ.time),1), ones(length(localPatternsQ.time),1));
localPatternsQ.Properties.VariableNames = ["theta_pos", "theta_amp", "theta_shp", "theta_tscl", "theta_ascl"];
localPatternsD = table(localPatternsD.time, localPatternsD.mean_value, localPatternsD.slope_value, ones(length(localPatternsD.time),1), ones(length(localPatternsD.time),1));
localPatternsD.Properties.VariableNames = ["theta_pos", "theta_amp", "theta_shp", "theta_tscl", "theta_ascl"];

% 2. Abstände zwischen den Local Patterns von Q und D (jedes mit jedem)
w_amp; % Gewichtung in D1
w_shp; % Gewichtung in D1

% Bilde MeshGrids (Matrix: D ändert sich nach rechts, Q ändert sich nach unten)
[meschLocalPatternsD.theta_amp, meschLocalPatternsQ.theta_amp] = meshgrid(localPatternsD.theta_amp, localPatternsQ.theta_amp);
[meschLocalPatternsD.theta_shp, meschLocalPatternsQ.theta_shp] = meshgrid(localPatternsD.theta_shp, localPatternsQ.theta_shp);

D1 = w_amp * abs(meschLocalPatternsD.theta_amp-meschLocalPatternsQ.theta_amp) + w_shp * abs(meschLocalPatternsD.theta_shp-meschLocalPatternsQ.theta_shp);

% 3. Berechne LocalPatterns Matching Matrix
epsilon;

% Ähnliche LocalPatterns
indxSimLP = D1 <= epsilon;

% Bilde MeshGrids (Matrix: D ändert sich nach rechts, Q ändert sich nach unten)
[meschLocalPatternsD.theta_pos, meschLocalPatternsQ.theta_pos] = meshgrid(localPatternsD.theta_pos, localPatternsQ.theta_pos);
[meschLocalPatternsD.theta_tscl, meschLocalPatternsQ.theta_tscl] = meshgrid(localPatternsD.theta_tscl, localPatternsQ.theta_tscl);
[meschLocalPatternsD.theta_ascl, meschLocalPatternsQ.theta_ascl] = meshgrid(localPatternsD.theta_ascl, localPatternsQ.theta_ascl);

% Picke die LocalPatterns heraus, die die Ähnlichkeitsbedingung erfüllen
p = table(meschLocalPatternsQ.theta_pos(indxSimLP),...
    meschLocalPatternsD.theta_pos(indxSimLP),...
    meschLocalPatternsD.theta_pos(indxSimLP) - meschLocalPatternsQ.theta_pos(indxSimLP),...
    meschLocalPatternsD.theta_amp(indxSimLP) - meschLocalPatternsQ.theta_amp(indxSimLP),...
    meschLocalPatternsD.theta_tscl(indxSimLP) - meschLocalPatternsQ.theta_tscl(indxSimLP),...
    meschLocalPatternsD.theta_ascl(indxSimLP) - meschLocalPatternsQ.theta_ascl(indxSimLP));
p.Properties.VariableNames= ["x", "y", "psi_1", "psi_2", "psi_3", "psi_4"];

if plotTrue==1
    figure
    aH = axes;
    hold on
    for i=1:size(p, 1)
        plot([p.x(i)-windSize/2, p.x(i)+windSize/2], [p.y(i)-windSize/2, p.y(i)+windSize/2])
    end
    legend(string(1:1:length(p.x)))
    plot(0,0,"d")   % Startpunkt
    plot(Q.time(end),D.time(end),"d")   % Endpunkt
    hold off
    xlim([min(Q.time) max(Q.time)])
    ylim([min(D.time) max(D.time)])
    grid
    aH.YDir = "reverse";
    aH.XAxisLocation = "top";
    ylabel("x bzw. Q")
    xlabel("y bzw. D")
end

% 4. Abstände zwischen den LPMs


% Lücke in x d.h. Q (für alle Kombinationen)
EDX = p.x - p.x';
EDX(EDX<=0) = Inf;
EDX = max(EDX - windSize,0);

% Lücke in y d.h. D (für alle Kombinationen)
EDY = p.y -p.y';
EDY(EDY<=0) = Inf;
EDY = max(EDY - windSize,0);

% Abstand
deltaPsi1 = abs(p.psi_1 - p.psi_1');
deltaPsi2 = abs(p.psi_2 - p.psi_2');
deltaPsi3 = abs(p.psi_3 - p.psi_3');
deltaPsi4 = abs(p.psi_4 - p.psi_4');
D2 = EDX + EDY +  W1 * deltaPsi1 +  W2 * deltaPsi2 +  W3 * deltaPsi3 +  W4 * deltaPsi4; % Abstände zwischen den LPMs

% 5. Abstand der LPMs zu Start- und Endpunkt der Matching-Matrix

if 0 > p.y - windSize/2 | D.time(end) < p.y + windSize/2
    error("Es stimmt was nicht bei Abstand bezüglich Endpunkten")
end

% Oben links
D3 = p.x - windSize/2 + p.y - windSize/2;                % Abstand zu oben links (Abstand x + Abstand y)

% Unten rechts
D4 = Q.time(end) - p.x - windSize/2 + D.time(end) - p.y - windSize/2; % Abstand zu unten rechts

% 6. SpADe

% Abstände zwischen LPMs und Anfangs- und Endpunkt
D = [ [inf, inf(1,size(D2,2)+1)]; [D3, D2, inf(size(D2,1),1)]; [Q.time(end) + D.time(end), D4', inf] ];

D_plus1 = D + 1e-20; % Offset, da MATLAB 0 als fehlende Kante wertet

% Baue Graph
D_plus1_inf2zero = D_plus1;
D_plus1_inf2zero(isinf(D_plus1_inf2zero)) = 0;
graphSPADE = digraph(D_plus1_inf2zero', ["s", string(1:1:length(p.x)), "e"]);

if plotTrue==1
    figure
    plotGraph = plot(graphSPADE,'Layout','force', "EdgeLabel",graphSPADE.Edges.Weight); % Optional: Graph plotten lassen
    graphSPADE.Edges % Optional: Graphengewichte ausgeben lassen
end

% Finde kürzesten Weg
[shortPath, lengthSP] = shortestpath(graphSPADE,"s","e");

if plotTrue==1
    highlight(plotGraph,shortPath,'EdgeColor','g');
end

% Minimale Kosten
SpADe = lengthSP - 1e-20 * (numel(shortPath) - 1); % Offset wieder abziehen

end
