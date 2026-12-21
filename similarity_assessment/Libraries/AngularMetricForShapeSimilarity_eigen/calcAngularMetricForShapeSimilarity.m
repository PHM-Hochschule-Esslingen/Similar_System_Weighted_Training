% Autor: Marcel Braig
% Datum: 14.12.2026
% Angular metric for shape similarity (AMSS)


function AMSS = calcAngularMetricForShapeSimilarity(sig1, sig2, plotTrue)
% Input:
% - sig1 = Messreihe 1 (Table aus "time" und "value") d.h. Spalten = Variablen
% - sig2 = Messreihe 2 (Table aus "time" und "value")
% - plotTrue = Plotten ja (1) / nein (0)
% Output:
% - AMSS = Angular Metric for Shape Similarity (AMSS)

% Varianten: 1 = Formel aus der Originalveröffentlichung, 2 = kürzeste Wegesuche mit Matrix, 3 = kürzeste Wegesuche mit Vektor
variant = 3;


Q = sig1;
C = sig2;


% Erstelle Name Strings
deltaNames(1)= "deltaTime";
for i=1:size(Q,2)-1
    deltaNames(i+1) = "deltaValue"+ num2str(i);
end


% Berechne Differenzvektor
Qvec = array2table(diff(table2array(Q)));
Qvec.Properties.VariableNames = deltaNames;
if plotTrue==1
    plot(Q.time(1) + cumsum( table2array(Qvec(:,1)) ), Q.value(1) + cumsum( table2array(Qvec(:,2)) ))
end
Cvec = array2table(diff(table2array(C)));
Cvec.Properties.VariableNames = deltaNames;

% Berechne angepasste Cosine Similarity (für alle Kombinationen)
simCos = NaN(size(Qvec,1), size(Cvec,1));
for curQ=1:size(Qvec,1)
    for curC=1:size(Cvec,1)
        temp = 1 - pdist2(table2array(Qvec(curQ,:)), table2array(Cvec(curC,:)), "cosine"); % cos(theta)
        if acos(temp) >pi/2                     % if theta>pi/2
            simCos(curQ, curC) = 0;
        else
            simCos(curQ, curC) = temp;
        end
    end
end

% Berechne AMSS

if any(variant == 1)
    % Variante 1: Formel aus der Originalveröffentlichung (Gleichung 6)

    comparedIdxes = table(NaN,NaN, NaN, NaN, 'VariableNames', ["idx_q", "idx_c", "factor", "path"]);
    [AMSS_v1, comparedIdxes] = calcAMSS(Qvec, Cvec, size(Qvec,1), size(Cvec,1), simCos, comparedIdxes);

    % Kosten des Pfads nachrechnen
    ind = sub2ind( size(simCos), table2array(comparedIdxes(:,1)), table2array(comparedIdxes(:,2)) );
    costsWays = simCos(ind);
    AMSS_v1_Test = sum( costsWays .* table2array( comparedIdxes(:,3) ) );

    if plotTrue==1
        % Plot zur Kontrolle der verglichenen Vektoren
        plot(Q.time, Q.value, "-o", C.time, C.value, "-d"); % Plotte Punkte
        legend("Q","C");

        for i=1:size(Q,1)-1 % Intevallbenennung Q
            slopeNamesQ(i) = "s"+ num2str(i);
        end
        xValQ = movmean(Q.time, 2);
        xValQ = xValQ(2:end);
        text(xValQ, zeros(size(Q,1)-1,1), slopeNamesQ, "Color", "c"); % Plotte Steigungsnamen

        for i=1:size(C,1)-1 % Intevallbenennung C
            slopeNamesC(i) = "s"+ num2str(i);
        end
        xValC = movmean(C.time, 2);
        xValC = xValC(2:end);
        text(xValC, zeros(size(C,1)-1,1), slopeNamesC, "Color", "r"); % Plotte Steigungsnamen

        yValQ = movmean(Q.value, 2); % Pfeile
        yValQ = yValQ(2:end);
        yValC = movmean(C.value, 2);
        yValC = yValC(2:end);
        hold on
        quiver(  xValQ(comparedIdxes.idx_q), yValQ(comparedIdxes.idx_q), xValC(comparedIdxes.idx_c)-xValQ(comparedIdxes.idx_q)+0.1, yValC(comparedIdxes.idx_c)-yValQ(comparedIdxes.idx_q), 0 ,'LineWidth',3); % Plotte Pfeile
        hold off
    end

end

if any(variant == 2) || any(variant == 3)
    % Variante 2: kürzeste Wegesuche im Graphen

    % Knotenmatrix mit den erreichbaren Nachbarknoten je Knoten
    K = cell(size(simCos));
    for qDirection=1:size(K,1)
        for cDirection = 1:size(K,2)
            K{qDirection,cDirection} = table([qDirection+1; cDirection+1], [qDirection+2; cDirection+1], [qDirection+1; cDirection+2], 'VariableNames', ["orange", "green", "blue"], 'RowNames', ["qDirection", "cDirection"]);
            % Nachbarknoten außerhalb des Gitters entfernen
            if ~all( K{qDirection,cDirection}.orange' <= size(simCos) )
                K{qDirection,cDirection}.orange = [];
            end
            if ~all( K{qDirection,cDirection}.green' <= size(simCos) )
                K{qDirection,cDirection}.green = [];
            end
            if ~all( K{qDirection,cDirection}.blue' <= size(simCos) )
                K{qDirection,cDirection}.blue = [];
            end
        end
    end

    if any(variant == 2)


        % Gewichtsmatrix für Belohnungen beim Übergang Spaltenknoten auf Zeilenknoten
        rewardMat = zeros(numel(K), numel(K));

        for qDirection=1:size(K,1)
            for cDirection = 1:size(K,2)

                indOneSource = sub2ind(size(K),qDirection,cDirection);

                if ismember( "orange", K{qDirection,cDirection}.Properties.VariableNames )
                    indOneTarget = sub2ind(size(K), K{qDirection,cDirection}.orange(1), K{qDirection,cDirection}.orange(2));
                    if rewardMat(indOneTarget, indOneSource) ~= 0
                        error("Überschreibe Wert!")
                    end
                    rewardMat(indOneTarget, indOneSource) = 2 * simCos(K{qDirection,cDirection}.orange(1), K{qDirection,cDirection}.orange(2)); % Belohnung des Zielknotens
                    if rewardMat(indOneTarget, indOneSource) == 0
                        rewardMat(indOneTarget, indOneSource) = 2e-100;
                    end
                end

                if ismember( "green", K{qDirection,cDirection}.Properties.VariableNames )
                    indOneTarget = sub2ind(size(K), K{qDirection,cDirection}.green(1), K{qDirection,cDirection}.green(2));
                    if rewardMat(indOneTarget, indOneSource) ~= 0
                        error("Überschreibe Wert!")
                    end
                    rewardMat(indOneTarget, indOneSource) = 2 * simCos(K{qDirection,cDirection}.orange(1), K{qDirection,cDirection}.orange(2)) +...
                        simCos(K{qDirection,cDirection}.green(1), K{qDirection,cDirection}.green(2)); % Belohnung des Zielknotens
                    if rewardMat(indOneTarget, indOneSource) == 0
                        rewardMat(indOneTarget, indOneSource) = 2e-100;
                    end
                end

                if ismember( "blue", K{qDirection,cDirection}.Properties.VariableNames )
                    indOneTarget = sub2ind(size(K), K{qDirection,cDirection}.blue(1), K{qDirection,cDirection}.blue(2));
                    if rewardMat(indOneTarget, indOneSource) ~= 0
                        error("Überschreibe Wert!")
                    end
                    rewardMat(indOneTarget, indOneSource) = 2 * simCos(K{qDirection,cDirection}.orange(1), K{qDirection,cDirection}.orange(2)) +...
                        simCos(K{qDirection,cDirection}.blue(1), K{qDirection,cDirection}.blue(2)); % Belohnung des Zielknotens
                    if rewardMat(indOneTarget, indOneSource) == 0
                        rewardMat(indOneTarget, indOneSource) = 2e-100;
                    end
                end

            end
        end

        % Startknoten mit der Ähnlichkeit von q1 und c1 ergänzen
        rewardMat = [zeros(1, size(rewardMat,2)); rewardMat];
        if simCos(1,1) == 0
            rewardMat = [ [0; 2e-100; zeros(size(rewardMat,1)-2,1)] , rewardMat];
        else
            rewardMat = [ [0; simCos(1,1); zeros(size(rewardMat,1)-2,1)] , rewardMat];
        end

        % Erzeuge Graph
        [qInd, cInd] = ind2sub(size(K),  1:1:numel(K)); % Namen Knoten
        namePoints = "q" + string(qInd) + "c" + string(cInd);
        namePoints = ["dummy", namePoints];
        graphAMSS_v2 = digraph(rewardMat', namePoints);

        % Finde kürzesten Weg
        graphAMSS_v2.Edges.Weight = -graphAMSS_v2.Edges.Weight; % längster Pfad = kürzester Pfad mit negierten Gewichten

        if isdag(graphAMSS_v2)
            m = "acyclic";
        else
            m = "mixed";      % Bellman–Ford
        end
        [shortPath_v2, lengthSP_v2] = shortestpath(graphAMSS_v2,"dummy", namePoints(end), "Method", m);

        AMSS_v2 = -lengthSP_v2;

        if plotTrue==1
            figure
            p1 = plot(graphAMSS_v2,'Layout','force'); % Optional: Graph plotten lassen
            highlight(p1,shortPath_v2,'EdgeColor','g');
        end

    end

    if any(variant == 3)


        % Kantenliste (Source-Target-Paare) aufbauen

        counter = 1;
        s = NaN(numel(K) * 3, 1);
        t =  NaN(numel(K) * 3, 1);
        weight = NaN(numel(K) * 3, 1);

        for qDirection=1:size(K,1)
            for cDirection = 1:size(K,2)

                indOneSource = sub2ind(size(K),qDirection,cDirection);

                if ismember( "orange", K{qDirection,cDirection}.Properties.VariableNames )
                    indOneTarget = sub2ind(size(K), K{qDirection,cDirection}.orange(1), K{qDirection,cDirection}.orange(2));
                    s(counter) = indOneSource;
                    t(counter) = indOneTarget;
                    weight(counter) = 2 * simCos(K{qDirection,cDirection}.orange(1), K{qDirection,cDirection}.orange(2)); % Belohnung des Zielknotens
                    counter = counter + 1;
                end

                if ismember( "green", K{qDirection,cDirection}.Properties.VariableNames )
                    indOneTarget = sub2ind(size(K), K{qDirection,cDirection}.green(1), K{qDirection,cDirection}.green(2));
                    s(counter) = indOneSource;
                    t(counter) = indOneTarget;
                    weight(counter) = 2 * simCos(K{qDirection,cDirection}.orange(1), K{qDirection,cDirection}.orange(2)) +...
                        simCos(K{qDirection,cDirection}.green(1), K{qDirection,cDirection}.green(2)); % Belohnung des Zielknotens
                    counter = counter + 1;
                end

                if ismember( "blue", K{qDirection,cDirection}.Properties.VariableNames )
                    indOneTarget = sub2ind(size(K), K{qDirection,cDirection}.blue(1), K{qDirection,cDirection}.blue(2));
                    s(counter) = indOneSource;
                    t(counter) = indOneTarget;
                    weight(counter) = 2 * simCos(K{qDirection,cDirection}.orange(1), K{qDirection,cDirection}.orange(2)) +...
                        simCos(K{qDirection,cDirection}.blue(1), K{qDirection,cDirection}.blue(2)); % Belohnung des Zielknotens
                    counter = counter + 1;
                end

            end
        end

        % Startknoten mit der Ähnlichkeit von q1 und c1 ergänzen
        s = s + 1; % Startknoten erhält die Nummer 1
        t = t + 1;
        s(counter) = 1;
        t(counter) = 2;
        weight(counter) = simCos(1,1);

        % Abschneiden der nicht gebrauchten Pre-Allocations
        s(isnan(s)) = [];
        t(isnan(t)) = [];
        weight(isnan(weight)) = [];

        % Erzeuge Graph
        [qInd, cInd] = ind2sub(size(K),  1:1:numel(K)); % Namen Knoten
        namePoints = "q" + string(qInd) + "c" + string(cInd);
        namePoints = ["dummy", namePoints];
        graphAMSS = digraph(s,t,weight, namePoints);

        % Finde kürzesten Weg
        graphAMSS.Edges.Weight = -graphAMSS.Edges.Weight; % längster Pfad = kürzester Pfad mit negierten Gewichten

        if isdag(graphAMSS)
            m = "acyclic";
        else
            m = "mixed";      % Bellman–Ford
        end
        [shortPath, lengthSP] = shortestpath(graphAMSS,"dummy", namePoints(end), "Method", m);

        AMSS = -lengthSP;

        if plotTrue==1
            figure
            p2 = plot(graphAMSS,'Layout','force'); % Optional: Graph plotten lassen
            highlight(p2,shortPath,'EdgeColor','g');
        end

    end

end

end


%% Funktionen

function [retValue, comparedIdxes] = calcAMSS(Qvec,Cvec, leftIdxQvec, leftIdxCvec, simCos, comparedIdxes)

if leftIdxQvec ==1 && leftIdxCvec==1
    retValue = simCos(1,1);
    comparedIdxes= table(1,1,1,"end", 'VariableNames', ["idx_q", "idx_c", "factor", "path"]);
elseif leftIdxQvec<=1 || leftIdxCvec<=1
    retValue = -Inf;
else
    [part1, comparedIdxesTemp1] = calcAMSS( Qvec, Cvec, leftIdxQvec-1, leftIdxCvec-1, simCos, comparedIdxes );
    [part2, comparedIdxesTemp2] = calcAMSS( Qvec, Cvec, leftIdxQvec-2, leftIdxCvec-1, simCos, comparedIdxes );
    [part3, comparedIdxesTemp3]  =calcAMSS( Qvec, Cvec, leftIdxQvec-1, leftIdxCvec-2, simCos, comparedIdxes );

    [retValue, idx] = max([...
        part1 + 2*simCos( leftIdxQvec, leftIdxCvec ), ...
        part2 + 2*simCos( leftIdxQvec-1, leftIdxCvec ) + simCos( leftIdxQvec, leftIdxCvec ),...
        part3 + 2*simCos( leftIdxQvec, leftIdxCvec-1 ) + simCos( leftIdxQvec, leftIdxCvec )...
        ]);

    if idx == 1
        comparedIdxes = comparedIdxesTemp1;
        comparedIdxes{end+1,:} =  [leftIdxQvec, leftIdxCvec, 2, "orange"];
    elseif idx ==2
        comparedIdxes = comparedIdxesTemp2;
        comparedIdxes{end+1,:} =  [leftIdxQvec-1, leftIdxCvec, 2, "green"];
        comparedIdxes{end+1,:} =  [leftIdxQvec, leftIdxCvec, 1, " ' "];
    elseif idx ==3
        comparedIdxes = comparedIdxesTemp3;
        comparedIdxes{end+1,:} =  [leftIdxQvec, leftIdxCvec-1, 2, "blue"];
        comparedIdxes{end+1,:} =  [leftIdxQvec, leftIdxCvec, 1, " ' "'];
    end
end

end