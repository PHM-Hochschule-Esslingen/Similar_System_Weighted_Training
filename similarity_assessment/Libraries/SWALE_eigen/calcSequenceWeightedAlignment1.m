% Autor: Marcel Braig
% Datum: 14.12.2026
% Berechnet die Sequence Weighted Alignment (SWALE) nach dem Code der Originalveröffentlichung

function swale = calcSequenceWeightedAlignment1(R, S, gap, reward, epsilon, normalizeLength)
% Input:
% - R = Messreihe 1 (jede Spalte eine Variable)
% - S = Messreihe 2 (jede Spalte eine Variable)
% - gap = Bestrafung für Gap
% - reward = Belohnung für Match
% - epsilon = Toleranz, bis zu der zwei Elemente als identisch gelten (je Variable)
% - normalizeLength = 1 -> Normierung mit der Länge der Messreihen
% Output:
% - swale = Sequence Weighted Alignment (roh oder normiert)

if size(R,1) < size(S,1)
    temp = R;
    R = S;
    S = temp;
end

% Bestimme Intersections
intersectionList = ones(size(R,1), size(S,1));
for dim=1:size(R,2)
    tempIntersectionList = abs(S(:,dim)' - R(:,dim)) < epsilon;
    intersectionList = intersectionList .* tempIntersectionList;
end

% Matche
m = size(R,1);
n = size(S,1);
idx_m = 1:1:m;

matches(1) = 0;
matches(2:n+1) = m+1;
maxEL = 1;

for j=1:n % für alle s
    c = 1;
    temp = matches(1);
    for k=idx_m( logical(intersectionList(:,j)) ) % für alle r gematched mit s
        if temp < k
            while matches(c) < k
                c = c + 1;
            end
            temp = matches(c);
            matches(c) = k;
            if c > maxEL
                maxEL = c;
            end
        end
    end
end
maxEL = maxEL - 1;
swale = maxEL * reward + gap * (m+n-2*maxEL);

if normalizeLength == 1
    % Normierung bei unterschiedlichen Längen
    swale = swale / ( reward*min(m,n) + gap*(abs(m-n)) );
end

end
