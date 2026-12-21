% Autor: Marcel Braig
% Datum: 14.12.2026
% Einheitliche Formatierung der aktuellen Abbildung

function myfct_make_plot_pretty()

    % Titel
    t = get(gca, 'Title');
    t.FontName = 'times';
    t.FontSize = 15;

    % Legend
    lgd = findobj(gca, 'Type', 'Legend');
    if ~isempty(lgd) && strcmp(lgd.Visible, "on")
        lgd.FontName = 'times';
        lgd.FontSize = 12;
        legend('show', 'Location', 'best')
    end

    % x und y Achsenbeschriftung
    xlabelHandle = get(gca, 'XLabel');
    ylabelHandle = get(gca, 'YLabel');
    xlabelHandle.FontName = 'times';
    xlabelHandle.FontSize = 12;
    ylabelHandle.FontName = 'times';
    ylabelHandle.FontSize = 12;

    % x und y Skala
    ax = gca;
    ax.FontSize = 12; ax.FontName = 'times';

    % Strichstärke
    p = findobj(gca, 'Type', 'Line');
    set(p, 'LineWidth', 1.5);
    set(p, 'MarkerSize', 15);

    children = ax.Children;
    topLine = children(1); % The first child is the topmost object
    topLine.LineStyle = ':'; % gepunktete Linie

    % Gitter
    grid;

    % Figure Größe
    f = gcf;
    f.Position = [100, 100, 800, 400]; % [left, bottom, width, height]


end