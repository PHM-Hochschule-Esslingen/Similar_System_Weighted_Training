% Autor: Marcel Braig
% Datum: 14.12.2026
% Diese Funktion berechnet das Powerspektrum und das Frequenzspektrum


function [pow, freq] = myfct_fft_and_powerspec(signal, time, sampleFreq, fftOrPow, useEnvelop, plotFig)

% Input
% signal = Signal von dem die FFT / das PowerSpektrum berechnet werden soll - array
% time = Zeitwerte zum Signal - array
% sampleFreq = Abtastfrequenz (in Hz)
% fftOrPow = 1->fft, 2->Powerspektrum, 3 -> beide
% useEnvelop = 1-> lege Hüllkurve um das Signal und bilde dann davon das Spektrum
% plotFig = Plotten der berechneten Spektren

% Output
% pow = Table mit den Powerspektrumswerten und den zugehörigen Frequenzen
% freq = Table mit den FFT-Werten und den zugehörigen Frequenzen

if useEnvelop == 1
    [signal,~] = envelope(signal);
end

if fftOrPow == 1 || fftOrPow == 3
    % Berechne FFT d.h. Frequenzspektrum
    Y = fft(signal);
    L = length(signal);                             % Signallänge
    S2 = abs(Y/L);                                   % Compute the two-sided spectrum S2
    S1 = S2(1:floor(L/2)+1);                    % Compute the single-sided spectrum S1
    S1(2:end-1) = 2*S1(2:end-1);

    % Umrechnung in ein einseitiges Spektrum

    f_s = sampleFreq*(0:(L/2))/L;             % Frequenzwerte
    freq =  table(f_s', S1, 'VariableNames', ["Frequency","FFTValue"]); % Rückgabe
    pow = [];

    if plotFig == 1 % Plot
        figure
        plot(f_s, S1)
        title('Single-Sided Amplitude Spectrum')
        xlabel('f (Hz)')
        ylabel('Single-Sided Spectrum')
    end
end

if fftOrPow == 2 || fftOrPow == 3
    % Berechne Powerspektrum
    xTable = timetable(seconds(time), signal);
    [P, f_p] = pspectrum(xTable);

    pow = table(f_p, P, 'VariableNames', ["Frequency","PowValue"]); % Rückgabe
    freq = [];

    if plotFig == 1 % Plot
        figure
        plot(f_p, P)
        grid on
        xlabel('f (Hz)')
        ylabel('Power Spectrum')
        title('Power Spectrum - Default Frequency Resolution')
    end
end

end