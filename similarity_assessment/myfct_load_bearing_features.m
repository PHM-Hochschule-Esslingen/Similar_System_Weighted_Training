% Autor: Marcel Braig
% Datum: 14.12.2026
% Lädt die vorverarbeiteten Features der Lagerdaten

function [sig] = myfct_load_bearing_features(selectedRotationSpeed, selectedForce, sigOption)

    % Merkmalsdatei laden
    load(fullfile(fileparts(mfilename('fullpath')), 'Data', 'Bearing', 'features_timeseries_mean.mat'), "features");

    % Messreihen mit anderer Drehzahl und Kraft entfernen
    selected = cellfun(@(A) any(A.Speed_Set==selectedRotationSpeed), features(4,:)); % enthalten Drehzahl
    selected = selected & cellfun(@(A) any(A.TEMP_Force_mm==selectedForce), features(4,:)); %.. und Kraft
    if ~all(selected)
        warning("Es werden Daten aus der geladenen Datei entfernt. Ist das gewollt?")
    end
    features = features(:,selected);

    % Auswahl von Zeit und Mittelwertvibration
    selFeatures = cellfun( @(m) m(:,{'Time', 'absMean_Acceleration'}), features(1,:), 'UniformOutput', false)'; % Auswahl der Merkmale
    % Mittlere Absolutwerte verwenden
    selFeatures = cellfun( @(m) renamevars(m,["Time","absMean_Acceleration"], ["time","value"]), selFeatures, 'UniformOutput', false);

    % Domänenklassifikations-Art
    if sigOption == 1
        % Variante 1: Klassen = Kombination aus Lagertyp, Prüfstand und Betriebsbedingung
        selType = cellfun(@table2array, features(4,:), 'UniformOutput', false);
        selType = cellfun(@(A) strjoin(A, "_"), selType);
        selType = selType' + "_" + string(vertcat(features{2,:}));
        sig = table(selFeatures, features(3,:)', cellstr(char(selType)), 'VariableNames', ["final", "name", "type"]);
    elseif sigOption ==2
        % Variante 2: Klassen = Lagertyp und Prüfstand
        selType = cellfun(@(A) A.("Bearing+Rig"), features(4,:)); % Klassen für Evaluation
        selType = selType';
        sig = table(selFeatures, features(3,:)', cellstr(char(selType)), 'VariableNames', ["final", "name", "type"]);
    end
    % Gewählt: Variante 2


    % Prüfen ob alle Messreihen gleiche zeitliche Länge und gleiche Samplingrate
    sameLength = cellfun(@(m) size(m,1), sig.final);
    test1 = all(sameLength == sameLength(1));

    sameSampling = cellfun(@(m) diff(m.time), sig.final, 'UniformOutput', false);
    sameSampling = [sameSampling{:}];
    test2 = all( all(sameSampling == sameSampling(:,1)) );

    if ~(test1 && test2)
        error("Messreihen haben unterschiedliche Sampling Rate");
    end


end