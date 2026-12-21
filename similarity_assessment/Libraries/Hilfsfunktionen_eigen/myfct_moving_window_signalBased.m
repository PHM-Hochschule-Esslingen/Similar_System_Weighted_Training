% Autor: Marcel Braig
% Datum: 14.12.2026

%% Teilt das Signal in mehrere Windows auf und berechnet dann Features
% Moving Window über eine Referenzgröße (z. B. die Zeit) mit Featureberechnung je Fenster

function features = myfct_moving_window_signalBased(signal, splitMeasure, stepSize, windSize, measureForFeatures, midEndWindow, assignedTime, featureNames)
% Input:
% - signal: Signal als Table (Größen und optional Label)
% - splitMeasure: Größe, nach der die Fenster eingeteilt werden (z. B. die Zeit)
% - stepSize: Sprungweite in Einheit von splitMeasure
% - windSize: Fensterbreite in Einheit von splitMeasure
% - measureForFeatures: Größe(n), auf denen Features berechnet werden
% - midEndWindow: "mid" oder "end" (Wert der übrigen Größen aus Fenstermitte oder -ende)
% - assignedTime: "mes" (Zeit der Messwerte) oder "int" (Zeit des Intervalls)
% - featureNames: zu berechnende Features
% Output:
% - features: Features, übrige Größen und Label

lowerBound = min(signal.(splitMeasure));
upperBound = max(signal.(splitMeasure));

% Fenstergrenzen
intervals = frameintervals([lowerBound, upperBound], stepSize, windSize);

% Lösche die Windows, die hinten hinausragen
intervals(intervals.TimeEnd>upperBound,:) = [];

features = cell(numel(measureForFeatures)+1,1);

% Vorbelegung für Größen ohne Featureberechnung
notForFeatures = ~ismember(signal.Properties.VariableNames,measureForFeatures);
addTable = array2table( NaN(height(intervals),sum(notForFeatures)) );
addTable.Properties.VariableNames = signal(:,notForFeatures).Properties.VariableNames;
features{numel(measureForFeatures)+1} = addTable;

% Featureberechnung

for ct = 1:height(intervals) % Für jedes Intervall

    % Signalteil in Window
    intervalValues = signal( signal.(splitMeasure)>=intervals{ct,1} & signal.(splitMeasure)<intervals{ct,2},: );

        % Berechne für Signalteil in Window die Features
    for meas = 1:numel(measureForFeatures)

        % Berechne Features
        features{meas}(ct,:) = myfct_calculate_statistic_features(intervalValues(:,splitMeasure), intervalValues(:,measureForFeatures(meas)), featureNames);


        if ct==1
            addTable = array2table( NaN(height(intervals)-1, size(features{meas},2)) );
            addTable.Properties.VariableNames = features{meas}.Properties.VariableNames;
            features{meas} = [features{meas}; addTable];
        end

    end

    % Übrige Größen ergänzen (Wert aus Fenstermitte oder -ende)

     numValuesInInterval = size(intervalValues, 1);

     % Variante: Schreibe in die Mitte
     if strcmp(midEndWindow, "mid")
         if mod(numValuesInInterval, 2) == 0
             features{numel(measureForFeatures)+1}{ct,:} = mean(...
                 table2array( [intervalValues(numValuesInInterval/2 ,notForFeatures); intervalValues(numValuesInInterval/2+1, notForFeatures)] ), 1 );
         else
             features{numel(measureForFeatures)+1}(ct,:) = intervalValues(floor(numValuesInInterval/2)+1, notForFeatures);
         end

         % Zeit des Fensters je nach assignedTime setzen
         if strcmp(assignedTime, "mes")
         elseif strcmp(assignedTime, "int")
             features{numel(measureForFeatures)+1}{ct,splitMeasure} = mean( table2array(intervals(ct,:)) );
         else
             error("Falsche Angabe für auszuwählende Zeit")
         end

    % Variante: Schreibe ins Ende
     elseif strcmp(midEndWindow, "end") 
         features{numel(measureForFeatures)+1}(ct,:) = intervalValues(end, notForFeatures);

         % Zeit des Fensters je nach assignedTime setzen
         if strcmp(assignedTime, "mes")
             if ct==1 && meas==1
                 disp("Wähle als Zeit die letzte Messwertzeit der im Intervall liegenden Punkte");
             end
         elseif strcmp(assignedTime, "int")
             features{numel(measureForFeatures)+1}{ct,splitMeasure} = table2array(intervals(ct,end));
             if ct==1 && meas==1
                 disp("Wähle als Zeit die späteste Intervallzeit");
             end
         else
             error("Falsche Angabe für auszuwählende Zeit")
         end

     else
         error("Falsche Angabe bei Auswahl restliche Größen aus Window");
     end

end

features = [features{:,1}]; % Darstellung als eine Table

end