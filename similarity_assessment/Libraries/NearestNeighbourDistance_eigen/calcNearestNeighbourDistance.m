% Autor: Marcel Braig
% Datum: 14.12.2026
% Berechnet die Nearest Neighbour Distance (selbst implementiert)

function nndDistance = calcNearestNeighbourDistance(sig1, sig2, distMeas, plotTrue)
% Input:
% - sig1 = Messreihe 1 (Table aus "time" und "signal") d.h. Spalten = Variablen
% - sig2 = Messreihe 2 (Table aus "time" und "signal") 
% - plotTrue = Plot ja (1) / nein (0)
% - distMeas = Messwert für Abstand
% Output:
% - nndDistance = Nearest Neighbour Distance

sig1 = [sig1.time, sig1.value]; 
sig2 = [sig2.time, sig2.value];

[nndIdx1,nndDistance1] = knnsearch(sig1, sig2, 'K',1, 'Distance', distMeas);
[nndIdx2,nndDistance2] = knnsearch(sig2, sig1, 'K',1, 'Distance', distMeas);
nndDistance1 = sum(nndDistance1) / length(nndDistance1);
nndDistance2 = sum(nndDistance2) / length(nndDistance2);
nndDistance = (nndDistance1 + nndDistance2)/2;

if plotTrue==1
    % Plotten der gefundenen Nearest Neighbours
    figure
    plot(sig1(:,1),sig1(:,2),'o-r','linewidth',3,'markerfacecolor','r');
    hold on
    plot(sig2(:,1),sig2(:,2),'o-b','linewidth',3,'markerfacecolor','b');
    title('Nearest Neighbour of curves sig1 and sig2:');
    legend('sig1','sig2','location','best');
    for i=1:length(nndIdx1)
        line([sig1(nndIdx1(i),1) sig2(i,1)],...
            [sig1(nndIdx1(i),2) sig2(i,2)],...
            'color',[0.6 0.6 0.6]);
    end
    axis equal;
end

end