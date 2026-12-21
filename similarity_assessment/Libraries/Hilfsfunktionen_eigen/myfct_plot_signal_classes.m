% Autor: Marcel Braig
% Datum: 14.12.2026

%% Plotten von mehreren Signalen mit gleicher Farbe für gleiche Klassen
% Signale derselben Klasse (z. B. derselben Blende) erhalten dieselbe Farbe.


function f = myfct_plot_signal_classes(data, mainTitle)

% Input:
% - data = Struktur mit Signalen (je Signal Table mit Spalten x und y)
% - mainTitle = Haupttitel
% Output:
% - f = Figure Handle

% Figure erstellen
f = figure;
sgtitle(mainTitle, 'Interpreter', 'none', FontName = 'times', FontSize = 15);

% Farbwerte zuweisen
if ischar( [data{:,2}] )
    [classes,~,ic] = unique(data(:,2));
else
    [classes,~,ic] = unique([data{:,2}]);
end

if max(ic)>8
    colours = {[0 0.4470 0.7410];...
        [0.8500 0.3250 0.0980];...
        [0.9290 0.6940 0.1250];...
        [0.4940 0.1840 0.5560];...
        [0.4660 0.6740 0.1880];...
        [0.3010 0.7450 0.9330];...
        [0.6350 0.0780 0.1840];...
        [1 0 0];...
        [0 1 0];...
        [0 0 1];...
        [0 1 1];...
        [1 0 1];...
        [1 1 0];...
        [0 0 0]};
        for additional = 1:max(ic)-14
            colours{end+1} = [rand rand rand];
        end
else
    colours = {0*[1 1 1];...
        1.4*[0 95/255 156/255];...
        0.7*[1 1 1];...
        0.3*[1 1 1];...
        [0 172/255 239/255];...
        [192/255 22/255 54/255];...
        0.6*[0 172/255 239/255];...
        [226/255 100/255 100/255]};
end

    % Für alle zu plottende Signale "hold on"
    hold on
    for i=1:size(data,1)
        h(ic(i)) = plot(data{i,1}.(1), data{i,1}.(2), "color", colours{ic(i)});
    end
    hold off

    lgd = legend(h, classes, 'Interpreter', 'none', 'FontSize', 11);
    objhl = findobj(lgd, 'Type', 'line');      % find line icons inside the legend
    set(objhl, 'LineWidth', 12);

    axNames = data{1,1}.Properties.VariableNames;
    xlabel(axNames{1}, 'Interpreter', 'none');
    ylabel(axNames{2}, 'Interpreter', 'none');
    grid;
    ax = gca;
    ax.FontSize = 12; ax.FontName = 'times';

end
