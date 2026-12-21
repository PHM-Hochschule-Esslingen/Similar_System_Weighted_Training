% Autor: Marcel Braig
% Datum: 14.12.2026
% Berechnet die Ähnlichkeitsmessgröße DISSIM

function dissim = calcDissim(sig1, sig2)
% Input:
% - sig1 = Messreihe 1 (Table aus "time" und "signal") d.h. Spalten = Variablen
% - sig2 = Messreihe 2 (Table aus "time" und "signal") 
% Output:
% - dissim = DISSIM Distance

if ~all( diff(sig1.time) == diff(sig2.time) )
    error("Unterschiedliche Sample Rate bei DISSIM")
end

% Fitte Gerade zwischen jeweils 2 Datenpunkten
fitobject1 = cell(length(sig1.time)-1,1);
fitobject2 = cell(length(sig2.time)-1,1);
for i=1:length(sig1.time)-1
    fitobject1{i} = fit(sig1.time(i:i+1), sig1.value(i:i+1), "poly1");
    fitobject2{i} = fit(sig2.time(i:i+1), sig2.value(i:i+1), "poly1");
end

% Berechne Summe der Integrale des Euklidischen Abstands
dissim = 0;
for i=1:numel(fitobject1)
    p1 = coeffvalues(fitobject1{i});
    p2= coeffvalues(fitobject2{i});

    func= @ (x) sqrt( ( (p1(1)*x + p1(2)) - (p2(1)*x + p2(2)) ).^2 );
    dissim = dissim + integral(func, sig1.time(i), sig1.time(i+1));
end


end