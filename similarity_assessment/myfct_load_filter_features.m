% Autor: Marcel Braig
% Datum: 14.12.2026
% Lädt die vorverarbeiteten Features der Filterdaten

function [sig] = myfct_load_filter_features()

% Merkmalsdatei laden
load(fullfile(fileparts(mfilename('fullpath')), 'Data', 'Filter', 'features.mat'), "features");

% Herauspicken des Zeit- und Differenzdrucksignals
for i=1:size(features,2)
    sig{i,1} = table(features{1,i}.Time, features{1,i}.mean_Differential_Pressure, 'VariableNames', ["time", "value"]);
    sig{i,2} = features{3,i};
    sig{i,3} = {convertStringsToChars(features{4,i}.Orifice)};
end
sig = cell2table(sig, "VariableNames", ["final", "name", "type"]);


end