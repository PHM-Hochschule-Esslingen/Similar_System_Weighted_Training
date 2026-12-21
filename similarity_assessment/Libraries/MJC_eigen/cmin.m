% Autor: Marcel Braig
% Datum: 14.12.2026
% Berechnet minimale Sprungkosten

function [cminValue, t1, t2]  = cmin(sig1, t1, sig2, t2, phi)

cminValue = inf; % Aktuell gefundene minimale Kosten
delta = 0; % Aktuelle Sprungweite
delta_min = 0;

while (t2 + delta) <= size(sig2, 1)

    c = (phi*delta)^2;

    if c >= cminValue
        if (t2 + delta) > t1 % Abbruchbedingung
            break
        end
    else
        c = c + sum( (sig1(t1,:) - sig2(t2+delta,:)).^2 );
        if c < cminValue
            cminValue = c;
            delta_min = delta;
        end
    end
    delta = delta + 1;

end

t1 = t1 + 1;
t2 = t2 + delta_min + 1;

end

