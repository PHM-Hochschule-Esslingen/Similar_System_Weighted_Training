% Autor: Marcel Braig
% Datum: 14.12.2026
% Bildet aus den Parameterwerten in "parameter" eine Table mit allen möglichen Kombinationen

function combPar = myfct_combine_parameter(parameter)
% Input
% - parameter = Struktur mit Feldern. Jedes Feld enthält als Vektor die zu untersuchenden Werte eines Parameters
% Output
% - combPar = Table mit den Parameterwertekombinationen (jede Spalte ein Parameter)

names = fieldnames(parameter); % Alle Parameternamen
numNames = numel(names);

% Prüfen, ob Parameterwert keine Zahl (d.h. ein String)
isNoNumber = false(numNames, 1);
for i=1:numNames
    isNoNumber(i) = ~isnumeric( parameter.(names{i}) );
end

tempString = [];
for i=1:numNames % Für alle Parameter
    if isNoNumber(i) == false % Wenn Parameter Zahlenwerte
        tempString = [tempString, 'parameter.', names{i}, ','];
    else
        tempString = [tempString, '1:numel(parameter.', names{i}, ')', ','];
    end
end

eval( ['combPar = combvec(', tempString(1:end-1), ');'] ); % Kombiniere
combPar = array2table(combPar', "VariableNames", names);

% Tausche Dummy-Zahlen bei Parametern die keine Zahlenwerte haben wieder aus
for i=1:numNames % Für alle Parameter
    if isNoNumber(i) == true
        entries = parameter.(names{i});
        vec = combPar{:,i};
        mapped = entries(vec(:));
        combPar.(names{i}) = mapped(:);
    end
end

end