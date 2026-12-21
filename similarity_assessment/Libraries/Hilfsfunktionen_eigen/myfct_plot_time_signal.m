% Autor: Marcel Braig
% Datum: 14.12.2026
% Plottet das Zeitsignal 

function [] = myfct_plot_time_signal(t, y, labels, titleString)
% Input: 
% t = Zeitswerte
% y = Signal
% labels.x, labels.y = Achsenbezeichnung
% title = Titel der Grafik

plot(t, y);
title(titleString, 'Interpreter', 'none');
xlabel(labels.x, 'Interpreter', 'none');
ylabel(labels.y, 'Interpreter', 'none');

myfct_make_plot_pretty()

end