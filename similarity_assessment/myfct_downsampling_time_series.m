% Autor: Marcel Braig
% Datum: 14.12.2026
% Anzahl der Datenpunkte verringern (1: Punktanzahl vorgeben, 2: Downsampling-Faktor vorgeben)

function [sig] = myfct_downsampling_time_series(sig, downsampleSignals, numWantedPoints, gapRate, plotTrue)
% Input
% - sig: Signale
% - downsampleSignals: Downsampleart
% - numWantedPoints: Wenn Downsamplingart 1, Punkteanzahl nach Downsampling
% - gapRate: Wenn Downsamplingart 2, Downsamplingfaktor
% - plotTrue: Plotten (ja=1, nein=0)


if downsampleSignals==1
    % Möglichkeit 1: Anzahl der Datenpunkte vorgeben
    for i=1:size(sig,1)
        idx = round( linspace(1, size(sig{i,1},1), numWantedPoints) );
        sig{i,1} = sig{i,1}(idx,:);
        if plotTrue == 1
            hold on
            plot(sig{i,1}.time, sig{i,1}.value, "k--", 'HandleVisibility','off')
            hold off
        end
    end

elseif downsampleSignals==2
    % Möglichkeit 2: Downsampling-Faktor vorgeben
    for i=1:size(sig,1)
        sig{i,1} = sig{i,1}([1:gapRate:size(sig{i,1},1)], :);
        if plotTrue == 1
            hold on
            plot(sig{i,1}.time, sig{i,1}.value, "k--", 'HandleVisibility','off')
            hold off
        end
    end

else
    error("Wähle Downsamplingart aus");
end

end