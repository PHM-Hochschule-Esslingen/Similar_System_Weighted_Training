% Autor: Marcel Braig
% Datum: 14.12.2026
% Bereitet die Rohdaten für die Ähnlichkeitsmaße vor

function [sig, sig_normalized, checkTable] = myfct_preprocess_timeseries(sig, downsampling, lengthening, resampleInSeries, normalizeSig, savePath)

% Input:
% - sig = Messreihen (Table mit Spalte "final", je Zeile eine Table mit "time" und "value")
% - downsampling.activationLength = Anzahl Datenpunkte, ab der ein Downsampling erfolgt
% - downsampling.mode = 1: Anzahl Datenpunkte vorgeben, 2: Downsampling-Faktor vorgeben, 0: kein Downsampling
% - downsampling.numWantedPoints = Anzahl Datenpunkte (für 1)
% - downsampling.gapRate = Downsampling-Faktor (für 2)
% - lengthening.LenghteningMode = Verlängerung mit Endwert ("end") oder mit LenghteningValue ("lengVal")
% - lengthening.LenghteningValue = Wert(e) für die Verlängerung bis zur längsten Messreihe
% - resampleInSeries = Resampling innerhalb einer Messreihe auf die größte ("max") oder kleinste ("min") Rate
% - normalizeSig = normieren (ja/nein)
% - savePath = Pfad zum Speichern des Plots

% Output:
% - sig = Verarbeitete Messreihen
% - sig_normalized = sig normalisiert
% - checkTable = Übersicht der Änderungen

checkTable = cell2table(cell(1,5), 'VariableNames', {'starttime', 'downsampling', 'resamp_in_series', 'resamp_acc_series', 'lengthening'});
[rows, startCol] = size(sig); 

sig.raw_signal = cell(rows,1);
sig.after_downsampling = cell(rows,1);
sig.after_resamp_in_series = cell(rows,1);
sig.after_resamp_acc_series = cell(rows,1);
sig.after_lengthening = cell(rows,1);

%% Archivieren der unveränderten Werte
sig.raw_signal = sig.final;

%% Prüfe, ob alle Messreihen gleiche Startzeit
firstElementsofTime = NaN(rows, 1);
for i=1:rows
    firstElementsofTime(i) = sig.final{i}.time(1);
end

checkTable.starttime = "ok";
if round(range( firstElementsofTime ), 5) ~= 0 % verschiedene Startzeiten
    % Startzeiten angleichen
     startTimes = cellfun(@(x) x.time(1), sig.final);
     secondTimes = cellfun(@(x) x.time(2), sig.final);
     [maxStartTime, idxMaxStartTime] = max(startTimes);

    if all( maxStartTime < secondTimes(setdiff(1:end,idxMaxStartTime)) ) % späteste Startzeit liegt zwischen den ersten beiden Messwerten der übrigen Reihen
         figure
         plot( [sig.final{idxMaxStartTime,1}.time(1), sig.final{idxMaxStartTime,1}.time(2)], ...
             [sig.final{idxMaxStartTime,1}.value(1), sig.final{idxMaxStartTime,1}.value(2)] );
         hold on
         for i=setdiff(1:size(sig,1),idxMaxStartTime)
             plot( [sig.final{i,1}.time(1), sig.final{i,1}.time(2)], [sig.final{i,1}.value(1), sig.final{i,1}.value(2)] );
             newValue = interp1( [startTimes(i), secondTimes(i)], [sig.final{i,1}.value(1), sig.final{i,1}.value(2)], ...
                 maxStartTime,"linear");
             sig.final{i,1}.time(1) = maxStartTime;
             sig.final{i,1}.value(1) = newValue;
             plot(sig.final{i,1}.time(1), sig.final{i,1}.value(1), "s");
         end
         disp("Startzeiten weichen ab. Die späteste Startzeit liegt jedoch noch im Intervall zwischen der " + ...
             "Startzeit und der zweiten Zeit der anderen Messreihen -> Interpoliere")
         checkTable.starttime = "addapted";
         hold off
         title("Angepasste Startzeiten");
         savefig(savePath + "_adaptedStart");
     else
         checkTable.starttime = "error";
         error("Startzeiten zu unterschiedlich, Ähnlichkeitsvergleich nicht möglich, bitte händisch anpassen!");
     end

end

%% Anzahl der Datenpunkte verringern (Downsampling)


if downsampling.activate == 1 % Wenn Downsampling aktiviert
    [s,~] = cellfun(@size, sig.final);
    maxLength = max(s);
    if maxLength > downsampling.activationLength
        sig.final= myfct_downsampling_time_series(sig.final, downsampling.mode, downsampling.numWantedPoints, downsampling.gapRate, 0); % Downsampling
        sig.after_downsampling = sig.final;
        checkTable.downsampling = "needed";
        disp("Zeitreien werden downgesampelt")
    end
end

%% Prüfe, ob Signale gleiche Sampling Raten haben

% Unterschiedliche Samplingraten innerhalb einer Messreihe: Resampling
for i=1:rows % Für alle Messreihen
    diffTimes = diff(sig.final{i}.time); % Berechne Größe Zeitschritte
    if round(range(diffTimes), 5) ~= 0

        if resampleInSeries == "min" % Resampling auf die kleinste Samplingrate
            newDiffTimes = max(diffTimes);
        elseif resampleInSeries == "max" % Resampling auf die groesste Samplingrate
            newDiffTimes = min(diffTimes);
        end

        newTimes = sig.final{i}.time(1) : newDiffTimes : sig.final{i}.time(end); % Zeitpunkte der neuen Signalwerte
        newValues = interp1(sig.final{i}.time, sig.final{i}.value, newTimes, 'linear');     
        sig.after_resamp_in_series(i) = {table(newTimes', newValues', 'VariableNames', ["time", "value"])};
        sig.final(i) = sig.after_resamp_in_series(i); % Archivieren
        checkTable.resamp_in_series = "needed";

    end
end

if ismember('resamp_in_series', checkTable.Properties.VariableNames) && strcmp(checkTable.resamp_in_series, "needed")
    disp("Signale haben INNERHALB einer Messreihe unterschiedliche Samplingraten -> Interpolation + Resampling")
end

% Unterschiedliche Samplingraten zwischen den Messreihen: Resampling auf die höchste Rate
sameSamplingRate = 1; % d.h. true
firstDiffTimes = NaN(rows,1);
for i=1:rows % Für alle Messreihen
    firstDiffTimes(i,1)  = diff(sig.final{i}.time(1:2)); % Berechne Sampling Rate erster Zeitschritte 
end
if round(range(firstDiffTimes), 5) ~= 0
    sameSamplingRate = 0;
    checkTable.resamp_acc_series = "needed";
end

% Resampling wenn nicht alle Messreihen gleiche Sampling Rate
if sameSamplingRate == 0
    minDiffTimes = min(firstDiffTimes);
    indLongerDiffTimes = find( firstDiffTimes > minDiffTimes);
    for i = 1:numel(indLongerDiffTimes)
        curIdx = indLongerDiffTimes(i);
        newTimes = sig.final{curIdx}.time(1) : minDiffTimes : sig.final{curIdx}.time(end); % Zeitpunkte der neuen Signalwerte
        newValues = interp1(sig.final{curIdx}.time, sig.final{curIdx}.value, newTimes, 'linear');
        sig.final{curIdx} = table(newTimes', newValues', 'VariableNames', ["time", "value"]);
        sig.after_resamp_acc_series{curIdx} = sig.final{curIdx}; % Archivieren
    end
    disp("Signale haben über ALLE MESSREIHEN HINWEG unterschiedliche Samplingraten -> Interpolation + Resampling")
end

%% Prüfen, ob alle Signale gleiche zeitliche Länge haben
% Unterschiedliche Längen: kürzere Messreihen bis zur längsten verlängern
sigLength = cellfun( @(m) size(m,1), sig{1:rows,1} );
if range(sigLength) ~= 0 % Verschiedene Längen
    [maxLength, idxMax] = max(sigLength); % Maximale Länge
    timeValues = sig.final{idxMax}.time; % Zeitwerte zur maximalen Länge
    % Verlängere kürzere Messreihen mit Endwert bis zur Länge der längsten Messreihe
    for i=1:rows % Für alle Messreihen verlängern
        if strcmp(lengthening.LenghteningMode, "end") % Verlängere mit Endwert
            if size(sig.final{i},1) < maxLength % wenn Messreihe kürzer als Maximallänge
                sig.final{i} = table( sig.final{idxMax}.time, [sig.final{i}.value; sig.final{i}.value(end)*ones(maxLength-sigLength(i),1)], 'VariableNames', ["time", "value"] );
            end
        elseif strcmp(lengthening.LenghteningMode, "lengVal") % mit vorgegebenem LenghteningValue verlängern
            if length(lengthening.LenghteningValue) == 1 % Alle Messreihen mit gleichem Wert verlängern
            sig.final{i} = table( [ timeValues; timeValues(end) + ( timeValues(end) - timeValues(end-1) ) ], ...
                [sig.final{i}.value; lengthening.LenghteningValue *ones(maxLength-sigLength(i)+1,1)], 'VariableNames', ["time", "value"] );
            else % Jede Messreihe mit eigenem Wert verlängern
            sig.final{i} = table( [ timeValues; timeValues(end) + ( timeValues(end) - timeValues(end-1) ) ], ...
                [sig.final{i}.value; lengthening.LenghteningValue(i) *ones(maxLength-sigLength(i)+1,1)], 'VariableNames', ["time", "value"] );
            end
            sig.after_lengthening{i} = sig.final{i}; % Archivieren
        end
    end
   checkTable.lengthening = "needed";
   if strcmp(lengthening.LenghteningMode, "end")
        disp("Zeitreihen haben unterschiedliche Länge -> Verlängerung mit Endwert")
    elseif strcmp(lengthening.LenghteningMode, "lengVal") 
        disp("Zeitreihen haben unterschiedliche Länge -> Verlängerung mit vorgegebenem Verlängerungswert")
   end
end

%% Fülle leere Felder in "sig"
for i=1:size(sig, 2) % Für alle Spalten
    for j=1:size(sig,1) % Für alle Zeilen (Messreihen)
        if isempty(sig{j,i}{1})
            sig{j,i}{1} = sig{j,i-1}{1};
        end
    end
end

% Plotten
i=2; % Auswahl für welches Signal Plott
figure;
% Plotte finale Werte
namesVar = sig.Properties.VariableNames;
subplot(size(sig,2)-startCol+1,1,1);
plot(sig.final{i}.time, sig.final{i}.value, ".")
title( namesVar{1} )
% Plotte Zwischenschritte
for j=1:size(sig,2)-startCol
    if ~isempty(sig{i,namesVar{j+startCol}}{1,1})
        subplot(size(sig,2)-startCol+1, 1, size(sig,2)-startCol+2-j);
        plot(sig{i,namesVar{j+startCol}}{1,1}.time, sig{i,namesVar{j+startCol}}{1,1}.value, ".")
        title( namesVar{j+startCol}, "Interpreter", "none")
    else
       subplot(size(sig,2)-startCol+1, 1, size(sig,2)-startCol+2-j);
       plot(0,0);
       title( namesVar{j+startCol}, "Interpreter", "none");
    end
end
% Speichern Plot
sgtitle("Vorverarbeitungsübersicht am Bsp. " + sig.name(i))
savefig(savePath + "_Vorverarbeitungsuebersicht");
% Plotte vorverarbeitete Daten
myfct_plot_signal_classes( [ sig.final, sig{:,3} ], "Vorverarbeitete Daten" );
% Speichern Plot
savefig(savePath + "_VorverarbeiteteDaten");

%% Normalisieren (0 bis 1) über alle Messreihen (nicht einzeln, da sonst Verzerrung)
if normalizeSig == 1
    % Für "final" (d.h. resampling und lengthening)
    maxInColumn = max( table2array( vertcat(sig.final{:}) ) ); % Maximum für Zeitwerte und alle Signalwerte
    minInColumn = min( table2array( vertcat(sig.final{:}) ) ); % Minimum für Zeitwerte und alle Signalwerte
    for i=1:size(sig, 1) % Für alle Messreihen
        sig_normalized.final{i,1} = array2table( ( table2array(sig.final{i}) - minInColumn ) ./ (maxInColumn - minInColumn), 'VariableNames', [sig.final{i}.Properties.VariableNames]);
    end

    sig_normalized = struct2table(sig_normalized);

    % Name und Blende
     sig_normalized.name =  sig.name;
     sig_normalized.( string(sig(:,3).Properties.VariableNames) ) =  sig{:,3};

    % Für "after_resamp_acc_series"
    maxInColumn = max( table2array( vertcat(sig.after_resamp_acc_series{:}) ) ); % Maximum für Zeitwerte und alle Signalwerte
    minInColumn = min( table2array( vertcat(sig.after_resamp_acc_series{:}) ) ); % Minimum für Zeitwerte und alle Signalwerte
    for i=1:size(sig, 1) % Für alle Messreihen
        sig_normalized.after_resamp_acc_series{i,1} = array2table( ( table2array(sig.after_resamp_acc_series{i}) - minInColumn ) ...
            ./ (maxInColumn - minInColumn), 'VariableNames', [sig.after_resamp_acc_series{i}.Properties.VariableNames]);
    end

    % Plotte vorverarbeitete normalisierte Daten
    myfct_plot_signal_classes( [ sig_normalized.final, sig{:,3} ], "Vorverarbeitete normalisierte Daten" );
    % Speichern Plot
    savefig(savePath + "_VorverarbeiteteNormalisierteDaten");

    disp("Normalisierung der Messreihen")
else
    sig_normalized = [];
    disp("Normalisierung der Messreihen")
end

end