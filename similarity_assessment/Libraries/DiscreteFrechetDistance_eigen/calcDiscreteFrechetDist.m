% Autor: Marcel Braig
% Datum: 14.12.2026
% Anpassung von DiscreteFrechetDist (Zachary Danziger, MATLAB Central File Exchange 31922):
% https://www.mathworks.com/matlabcentral/fileexchange/31922-discrete-frechet-distance
% Copyright (c) 2011, Zachary Danziger. BSD-Lizenz, siehe LICENSE_calcDiscreteFrechetDist.txt

% Implementierter Algorithmus stammt aus:
% T. Eiter and H. Mannila. Computing discrete Frechet distance. Technical
% Report 94/64, Christian Doppler Laboratory, Vienna University of Technology, 1994.

function [discFrech, coupling] = calcDiscreteFrechetDist(sig1,sig2,distance,plotTrue)

% Berechnet die diskrete Frechet-Distanz zwischen den Kurven sig1 und sig2

% Input:
% - sig1, sig2 = Signale (je Spalte eine Variable, je Zeile ein Datenpunkt)
% - distance = Abstandsfunktion zwischen den Punkten von sig1 und sig2
% - plotTrue = Plotten (ja=1, nein=0)
% Output:
% - discFrech = Discrete Frechet Distance
% - coupling = Kopplungsfolge (Indizes von sig1 und sig2, nur bei aktiviertem Plot)

sizeSig1 = size(sig1);
sizeSig2 = size(sig2);

% Prüfe auf gleiche Variablenzahl
if sizeSig1(2)~=sizeSig2(2)
    error('Signale sig1 and sig2 müssen dieselbe Variablenzahl haben')
elseif sizeSig1(1)==0 % d.h. beide Signale haben Länge 0
    discFrech = 0;
    return;
end

% ca mit -1 initialisieren
ca = -1 * ones(sizeSig1(1),sizeSig2(1));

% Definiere Formel für Abstandsfunktion
distanceFct = @(x,y) pdist2(x,y, distance);

% Berechne Discrete Frechet Distanz
discFrech = c(sizeSig1(1),sizeSig2(1));

if plotTrue == 1

    % Bestimme Coupling-Sequence d.h. kürzester Pfad durch Sig1 und Sig2
    coupling = zeros(sizeSig2(1)+sizeSig1(1)+1, 2);
    CApad = [ inf(1,sizeSig2(1)+1); [inf(sizeSig1(1),1), ca] ];
    idx_sig1=sizeSig1(1)+1; % Starte unten rechts
    idx_sig2=sizeSig2(1)+1;
    count=1;
    while idx_sig1~=2 || idx_sig2~=2
        [~, idx] = min([CApad(idx_sig1-1,idx_sig2) CApad(idx_sig1-1,idx_sig2-1) CApad(idx_sig1,idx_sig2-1)]);
        if idx==1 % hoch
            coupling(count,:) = [idx_sig1-1, idx_sig2];
            idx_sig1 = idx_sig1 - 1;
        elseif idx==2 % diag
            coupling(count,:) = [idx_sig1-1, idx_sig2-1];
            idx_sig1 = idx_sig1 - 1;
            idx_sig2 = idx_sig2 - 1;
        elseif idx==3 % links
            coupling(count,:) = [idx_sig1, idx_sig2-1];
            idx_sig2 = idx_sig2 - 1;
        end
        count=count + 1;
    end
    coupling = coupling( any(coupling, 2), : ); % überflüssige Nullen entfernen
    coupling = flipud(coupling);
    coupling = coupling - 1; % Index für Inf-Füllwerte abziehen
    coupling(end+1,:) = [sizeSig1(1), sizeSig2(1)]; % Endindex hinzufügen

    % Plotten

    figure % Ursprüngliche Signale mit Verbindungslinien
    if size(sig1, 2) == 1 % 1-dim Zeitreihe
        plot(sig2(:,1),'o-r','linewidth',3,'markerfacecolor','r')
        hold on
        plot(sig1(:,1),'o-b','linewidth',3,'markerfacecolor','b')
        xlabel("ponts")
        ylabel("value2")
    elseif size(sig1, 2) == 2 % 2-dim Zeitreihe
        plot(sig2(:,1),sig2(:,2),'o-r','linewidth',3,'markerfacecolor','r')
        hold on
        plot(sig1(:,1),sig1(:,2),'o-b','linewidth',3,'markerfacecolor','b')
        xlabel("value1")
        ylabel("value2")
    end
    title(['Discrete Frechet Distance of curves sig1 and sig2: ' num2str(discFrech)])
    legend('sig2','sig1','location','best')
    line([2 discFrech+2],[0.5 0.5],'color','m','linewidth',2, 'HandleVisibility','off')
    text(2,0.4,'dFD length')
    for i=1:length(coupling)
        if size(sig1, 2) == 1 % 1-dim Zeitreihe
            line([coupling(i,1), coupling(i,2)], [sig1(coupling(i,1),1) sig2(coupling(i,2),1)],...
                'color',[0.6 0.6 0.6], 'HandleVisibility','off');
        elseif size(sig1, 2) == 2 % 2-dim Zeitreihe
            line([sig1(coupling(i,1),1) sig2(coupling(i,2),1)],...
                [sig1(coupling(i,1),2) sig2(coupling(i,2),2)],...
                'color',[0.6 0.6 0.6], 'HandleVisibility','off');
        end
    end
    axis equal

    figure % Ursprüngliche Signale und Streching
    subplot(2,1,1);
    p = plot(sig1);
    p.Marker = ".";
    hold on
    p = plot(sig2);
    p.Marker = ".";
    hold off
    title("Original Signals");
    subplot(2,1,2);
    p = plot(sig1(coupling(:,1)));
    p.Marker = ".";
    hold on
    p = plot(sig2(coupling(:,2)));
    p.Marker = ".";
    line([0.5 0.5], [max([sig1(:); sig2(:)])/2 discFrech+max([sig1(:); sig2(:)])/2],'color','m','linewidth',2, 'HandleVisibility','off')
    text(2,max([sig1(:); sig2(:)])/2,'dFD length')
    hold off
    title("Aligned Signals (Frechet Distance: " + num2str(discFrech) +")");

else
    coupling = [];
end

% Rekursive Berechnung der Kopplungsmatrix ca
    function ca_ij = c(i,j)
        if ca(i,j)>-1
            ca_ij = ca(i,j);
        elseif i==1 && j==1
            ca(i,j) = distanceFct(sig1(1,:),sig2(1,:));
            ca_ij = ca(i,j);                                             % (zur Rückgabe)
        elseif i>1 && j==1
            ca(i,j) = max( c(i-1,1), distanceFct(sig1(i,:),sig2(1,:)) );
            ca_ij = ca(i,j);
        elseif i==1 && j>1
            ca(i,j) = max( c(1,j-1), distanceFct(sig1(1,:),sig2(j,:)) );
            ca_ij = ca(i,j);
        elseif i>1 && j>1
            ca(i,j) = max( min([c(i-1,j), c(i-1,j-1), c(i,j-1)]),...
                distanceFct(sig1(i,:),sig2(j,:)) );
            ca_ij = ca(i,j);
        else
            ca(i,j) = inf;
            disp("Info: Else Zweig wurde doch erreicht!!!")
        end
    end     % end function, c

end

