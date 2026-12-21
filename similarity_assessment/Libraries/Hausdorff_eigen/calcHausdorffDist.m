% Autor: Marcel Braig
% Datum: 14.12.2026
% Berechnet die Hausdorff Distanz
% Der optionale Plot ist aus HausdorffDist übernommen (Zachary Danziger, MATLAB Central File Exchange 26738):
% https://www.mathworks.com/matlabcentral/fileexchange/26738-hausdorff-distance
% Copyright (c) 2010, Zachary Danziger. BSD-Lizenz, siehe LICENSE_calcHausdorffDist.txt

function [hd, D] = calcHausdorffDist(P, Q, distanceMeas, noD, plotTrue)
% Input:
% - P = Messreihe 1 (jede Spalte eine Variable)
% - Q = Messreihe 2 (jede Spalte eine Variable)
% - distanceMeas = Abstandsmaß (z. B. "euclidean")
% - noD = 1 -> ohne Distanzmatrix, 0 -> mit Distanzmatrix
% - plotTrue = 1 -> Plotten
% Output:
% - hd = Hausdorff-Distanz
% - D = Distanzmatrix (D(n,m) = Abstand von P(n) zu Q(m))

 % Inputdimensionen
sP = size(P); sQ = size(Q);
if sP(2)~=sQ(2)
    error('Messreihen müssen die gleiche Anzahl an Variablen haben')
end


if noD

    % Variante 1: ohne Speicherung der Distanzmatrix
    maxP = 0;
    for p = 1:sP(1)
        [minP, ~] = min( pdist2(P(p,:), Q, distanceMeas) );
        if minP>maxP % neuer größter minimaler Abstand
            maxP = minP;
        end
    end

    maxQ = 0;
    for q = 1:sQ(1)
        [minQ, ~] = min( pdist2(Q(q,:), P, distanceMeas) );
        if minQ>maxQ % neuer größter minimaler Abstand
            maxQ = minQ;
        end
    end
hd = max([maxP maxQ]); % Größter minimaler Abstand
D = [];

else

    % Variante 2: mit Speicherung der Distanzmatrix
    D =  pdist2(P, Q, distanceMeas); % Abstände
    hd = max( [min(D, [], 1), min(D, [], 2)'] );

end

% Plotten (aus HausdorffDist, Copyright (c) 2010, Zachary Danziger, BSD-Lizenz)
if plotTrue==1
    if noD == 1 || sP(2)>3
        error('Für das Plotten ist die Distanzmatrix nötig bzw. eine Dimension von maximal 3')
    end

    figure
    subplot(1,2,1)
    hold on
    axis equal

    % need some data for plotting
    [mp ixp] = min(D,[],2);
    [mq ixq] = min(D,[],1);
    [mp ixpp] = max(mp);
    [mq ixqq] = max(mq);
    [m ix] = max([mq mp]);
    if ix==2
        ixhd = [ixp(ixpp) ixpp];
        xyf = [Q(ixhd(1),:); P(ixhd(2),:)];
    else
        ixhd = [ixqq ixq(ixqq)];
        xyf = [Q(ixhd(1),:); P(ixhd(2),:)];
    end

    % -- plot data --
    if sP(2) == 2
        h(1) = plot(P(:,1),P(:,2),'bx','markersize',10,'linewidth',3);
        h(2) = plot(Q(:,1),Q(:,2),'ro','markersize',8,'linewidth',2.5);
        % draw all minimum distances from set P
        Xp = [P(1:sP(1),1) Q(ixp,1)];
        Yp = [P(1:sP(1),2) Q(ixp,2)];
        plot(Xp',Yp','-b');
        % draw all minimum distances from set Q
        Xq = [P(ixq,1) Q(1:sQ(1),1)];
        Yq = [P(ixq,2) Q(1:sQ(1),2)];
        plot(Xq',Yq','-r');

        % denote the hausdorff distance
        h(3) = plot(xyf(:,1),xyf(:,2),'-ks','markersize',12,'linewidth',2);
        uistack(fliplr(h),'top')
        xlabel('Dim 1'); ylabel('Dim 2');
        title(['Hausdorff Distance = ' num2str(m)])
        legend(h,{'P','Q','Hausdorff Dist'},'location','best')

    elseif sP(2) == 1   
        ofst = hd/2;    % plotting offset
        h(1) = plot(P(:,1),ones(1,sP(1)),'bx','markersize',10,'linewidth',3);
        h(2) = plot(Q(:,1),ones(1,sQ(1))+ofst,'ro','markersize',8,'linewidth',2.5);
        % draw all minimum distances from set P
        Xp = [P(1:sP(1)) Q(ixp)];
        Yp = [ones(sP(1),1) ones(sP(1),1)+ofst];
        plot(Xp',Yp','-b');
        % draw all minimum distances from set Q
        Xq = [P(ixq) Q(1:sQ(1))];
        Yq = [ones(sQ(1),1) ones(sQ(1),1)+ofst];
        plot(Xq',Yq','-r');

        % denote the hausdorff distance
        h(3) = plot(xyf(:,1),[1+ofst;1],'-ks','markersize',12,'linewidth',2);
        uistack(fliplr(h),'top')
        xlabel('Dim 1'); ylabel('visualization offset');
        set(gca,'ytick',[])
        title(['Hausdorff Distance = ' num2str(m)])
        legend(h,{'P','Q','Hausdorff Dist'},'location','best')

    elseif sP(2) == 3
        h(1) = plot3(P(:,1),P(:,2),P(:,3),'bx','markersize',10,'linewidth',3);
        h(2) = plot3(Q(:,1),Q(:,2),Q(:,3),'ro','markersize',8,'linewidth',2.5);
        % draw all minimum distances from set P
        Xp = [P(1:sP(1),1) Q(ixp,1)];
        Yp = [P(1:sP(1),2) Q(ixp,2)];
        Zp = [P(1:sP(1),3) Q(ixp,3)];
        plot3(Xp',Yp',Zp','-b');
        % draw all minimum distances from set Q
        Xq = [P(ixq,1) Q(1:sQ(1),1)];
        Yq = [P(ixq,2) Q(1:sQ(1),2)];
        Zq = [P(ixq,3) Q(1:sQ(1),3)];
        plot3(Xq',Yq',Zq','-r');

        % denote the hausdorff distance
        h(3) = plot3(xyf(:,1),xyf(:,2),xyf(:,3),'-ks','markersize',12,'linewidth',2);
        uistack(fliplr(h),'top')
        xlabel('Dim 1'); ylabel('Dim 2'); zlabel('Dim 3');
        title(['Hausdorff Distance = ' num2str(m)])
        legend(h,{'P','Q','Hausdorff Dist'},'location','best')


    end

    subplot(1,2,2)
    [X Y] = meshgrid(1:(sQ(1)+1),1:(sP(1)+1));
    hpc = pcolor(X-0.5,Y-0.5,[[D; D(end,:)] [D(:,end); 0]]);
    set(hpc,'edgealpha',0.25)
    xlabel('ordered points in Q (o)')
    ylabel('ordered points in P (x)')
    title({'Distance (color) between points in P and Q';...
        'Hausdorff distance outlined in white'})
    colorbar('location','SouthOutside')

    hold on
    rectangle('position',[ixhd(1)-0.5 ixhd(2)-0.5 1 1],...
        'edgecolor','w','linewidth',2);

end

