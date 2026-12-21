% Autor: Marcel Braig
% Datum: 14.12.2026
% Gibt die gespeicherten Parameter zurück

function parameter = myfct_load_similarity_measures_parameter(dataSource, selSimMeasures)

%% "Unabhängig" von den Daten

% Short Time Series Distance (STS)
if any(selSimMeasures == "sts")
    parameter.sts.distanceMeas = "euclidean";
end
% Discrete Fourier Transform (DFT)
if any(selSimMeasures == "dft")
    parameter.dft.distanceMeas = "euclidean";
end
% Hausdorff Distance
if any(selSimMeasures == "hausdorff")
    parameter.hausdorff.distanceMeas = "euclidean";
end
% Dynamic Time Warping (DTW)
if any(selSimMeasures == "dtw")
    parameter.dtw.distMeas = "euclidean";
end
% Edit Distance
if any(selSimMeasures == "edit")
    parameter.edit.distMeas = "euclidean";
end
% Longest Common Subsequence (LCSS)
if any(selSimMeasures == "lcs")
    parameter.lcs.normalizeLength = 0; % 1 -> LCS mit der Länge der kürzeren Messreihe normieren
end
% Minimum Jump Cost dissimilarity (MJC) (Symmetrische Version)
if any(selSimMeasures == "mjc")
end
% Discrete Frechet Distance
if any(selSimMeasures == "discFrechet")
    parameter.discFrechet.distMeas = "euclidean";
end
% Nearest Neighbour Distance
if any(selSimMeasures == "nearNeig")
    parameter.nearNeig.distMeas = "euclidean";
end
% Sequence Weighted Alignment (SWALE)
if any(selSimMeasures == "swale")
    parameter.swale.normalizeLength = 0; % 1 -> SWALE mit der Länge der Messreihen normieren
end
% Angular Metric for Shape Similarity (AMSS)
if any(selSimMeasures == "amss")
end

% Bei DISSIM ist der euklidische Abstand, bei SpADe die Manhattan-Distanz fest codiert.

%% Abhängig von den Daten

if strcmp(dataSource, "generate")

    % Mahalanobis Distance
    if any(selSimMeasures == "mahalanobis")
        parameter.mahalanobis.numWantedPoints = [5, 7, 10, 15]; % Anzahl verbleibender Datenpunkte (0 = keine Kürzung)
    end
    % Discrete Fourier Transform (DFT)
    if any(selSimMeasures == "dft")
        parameter.dft.numFreq = [3, 4, 5, 6]; % Anzahl Frequenzen am Anfang des Spektrums
    end
    % Edit Distance
    if any(selSimMeasures == "edit")
        parameter.edit.tol = [0.2, 0.5, 1];
    end
    % Longest Common Subsequence (LCSS)
    if any(selSimMeasures == "lcs")
        parameter.lcs.eps = [0.2, 0.5, 1];
    end
    % Minimum Jump Cost dissimilarity (MJC) (Symmetrische Version)
    if any(selSimMeasures == "mjc")
        parameter.mjc.betaVal = [0.5, 1];
    end
    % Sequence Weighted Alignment (SWALE)
    if any(selSimMeasures == "swale")
        parameter.swale.p_sel = -1; % Bestrafung für Gap (< 0)
        parameter.swale.r_sel = 1; % Belohnung für Match (> 0)
        parameter.swale.epsilon = [0.2, 0.5, 1];
    end
    % Spatial Assembly Distance (SpADe)
    if any(selSimMeasures == "spade")
        parameter.spade.numValForwindSize = [5, 7, 9]; % Fensterbreite als ungefähre Anzahl Messwerte je Fenster
        parameter.spade.w_amp = [0.5, 1];                         % Gewichtung Amplitudenunterschied in D1
        parameter.spade.w_shp = [0.5, 1];                         % Gewichtung Steigungsunterschied in D1
        parameter.spade.epsilon = [0.2, 0.4, 0.7, 1];
        parameter.spade.W1 = 0.5;                         % Gewichtung in D2
        parameter.spade.W2 = 0.5;                         % Gewichtung in D2
        parameter.spade.W3 = 0.5;                         % Gewichtung in D2
        parameter.spade.W4 = 0.5;                         % Gewichtung in D2
    end
    % Angular Metric for Shape Similarity (AMSS)
    if any(selSimMeasures == "amss")
        parameter.amss.windowSize = [5, 10, 20]; % Fensterbreite der Glättung
    end

elseif strcmp(dataSource, "filter")

    % Mahalanobis Distance
    if any(selSimMeasures == "mahalanobis")
        parameter.mahalanobis.numWantedPoints = [2, 3, 4, 5, 6, 7, 8, 9, 10]; % Anzahl verbleibender Datenpunkte (0 = keine Kürzung)
    end
    % Discrete Fourier Transform (DFT)
    if any(selSimMeasures == "dft")
        parameter.dft.numFreq = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]; % Anzahl Frequenzen am Anfang des Spektrums
    end
    % Edit Distance
    if any(selSimMeasures == "edit")
        parameter.edit.tol = [0.2, 0.4, 0.6, 0.8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20, 25, 30];
    end
    % Longest Common Subsequence (LCSS)
    if any(selSimMeasures == "lcs")
        parameter.lcs.eps = [0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20, 25, 30];
    end
    % Minimum Jump Cost dissimilarity (MJC) (Symmetrische Version)
    if any(selSimMeasures == "mjc")
        parameter.mjc.betaVal = [0.2, 0.4, 0.6, 0.8, 1, 1.2, 1.4, 1.6, 1.8, 2, 2.2, 2.4, 2.6, 2.8, 3, 3.2, 3.4, 3.6, 3.8, 4, 5];
    end
    % Sequence Weighted Alignment (SWALE)
    if any(selSimMeasures == "swale")
        parameter.swale.p_sel = [-1]; % Bestrafung für Gap (< 0)
        parameter.swale.r_sel = [1]; % Belohnung für Match (> 0)
        parameter.swale.epsilon = [0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 20, 25, 30];
    end
    % Spatial Assembly Distance (SpADe)
    if any(selSimMeasures == "spade")
        parameter.spade.numValForwindSize = [2, 5, 8, 11];
        parameter.spade.w_amp = [0, 0.001, 0.01, 0.1, 0.5];
        parameter.spade.w_shp = [0, 0.001, 0.01, 0.1, 0.5];
        parameter.spade.epsilon = [0, 0.001, 0.01, 0.1, 0.5];
        parameter.spade.W =  [0.5, 1];
    end
    % Angular Metric for Shape Similarity (AMSS)
    if any(selSimMeasures == "amss")
        parameter.amss.windowSize = [1, 5, 10, 15, 20];
    end

elseif strcmp(dataSource, "gear")

    % Mahalanobis Distance
    if any(selSimMeasures == "mahalanobis")
        parameter.mahalanobis.numWantedPoints = [2, 3, 4, 5];
    end
    % Discrete Fourier Transform (DFT)
    if any(selSimMeasures == "dft")
        parameter.dft.numFreq = [3, 4, 5, 6]; % Anzahl Frequenzen am Anfang des Spektrums
    end
    % Edit Distance
    if any(selSimMeasures == "edit")
        parameter.edit.tol = [0.01, 0.05, 0.1, 0.2];
    end
    % Longest Common Subsequence (LCSS)
    if any(selSimMeasures == "lcs")
        parameter.lcs.eps = [0.01, 0.05, 0.1, 0.2];
    end
    % Minimum Jump Cost dissimilarity (MJC) (Symmetrische Version)
    if any(selSimMeasures == "mjc")
        parameter.mjc.betaVal = [0.2, 0.5, 1];
    end
    % Sequence Weighted Alignment (SWALE)
    if any(selSimMeasures == "swale")
        parameter.swale.p_sel = -1; % Bestrafung für Gap (< 0)
        parameter.swale.r_sel = 1; % Belohnung für Match (> 0)
        parameter.swale.epsilon = [0.01, 0.05, 0.1, 0.2];
    end
    % Spatial Assembly Distance (SpADe)
    if any(selSimMeasures == "spade")
        parameter.spade.numValForwindSize = [5, 7, 9]; % Fensterbreite als ungefähre Anzahl Messwerte je Fenster
        parameter.spade.w_amp = [0.5, 1];                      % Gewichtung Amplitudenunterschied in D1
        parameter.spade.w_shp = [0.5, 1];                       % Gewichtung Steigungsunterschied in D1
        parameter.spade.epsilon = [0.005, 0.01, 0.02]; 
        parameter.spade.W1 = 0.5;                         % Gewichtung in D2
        parameter.spade.W2 = 0.5;                         % Gewichtung in D2
        parameter.spade.W3 = 0.5;                         % Gewichtung in D2
        parameter.spade.W4 = 0.5;                         % Gewichtung in D2
    end
    % Angular Metric for Shape Similarity (AMSS)
    if any(selSimMeasures == "amss")
        parameter.amss.windowSize = [5, 10, 20]; % Fensterbreite der Glättung
    end

elseif strcmp(dataSource, "battery")

    % Mahalanobis Distance
    if any(selSimMeasures == "mahalanobis")
        parameter.mahalanobis.numWantedPoints = [2, 3, 5, 7];
    end
    % Discrete Fourier Transform (DFT)
    if any(selSimMeasures == "dft")
        parameter.dft.numFreq = [3, 4, 5, 6]; % Anzahl Frequenzen am Anfang des Spektrums
    end
    % Edit Distance
    if any(selSimMeasures == "edit")
        parameter.edit.tol = [0.05, 0.1, 0.2, 0.5]; 
    end
    % Longest Common Subsequence (LCSS)
    if any(selSimMeasures == "lcs")
        parameter.lcs.eps = [0.2, 0.5, 0.7, 1];
    end
    % Minimum Jump Cost dissimilarity (MJC) (Symmetrische Version)
    if any(selSimMeasures == "mjc")
        parameter.mjc.betaVal =  [0.2, 0.5, 1];
    end
    % Sequence Weighted Alignment (SWALE)
    if any(selSimMeasures == "swale")
        parameter.swale.p_sel = -1; % Bestrafung für Gap (< 0)
        parameter.swale.r_sel = 1; % Belohnung für Match (> 0)
        parameter.swale.epsilon = [0.2, 0.5, 0.7, 1];
    end
    % Spatial Assembly Distance (SpADe)
    if any(selSimMeasures == "spade")
        parameter.spade.numValForwindSize = [13, 15, 16]; 
        parameter.spade.w_amp = [0.5, 1];                        % Gewichtung Amplitudenunterschied in D1
        parameter.spade.w_shp = [0.5, 1];                        % Gewichtung Steigungsunterschied in D1
        parameter.spade.epsilon = [0.01, 0.05, 0.1];
        parameter.spade.W1 = 0.5;                         % Gewichtung in D2
        parameter.spade.W2 = 0.5;                         % Gewichtung in D2
        parameter.spade.W3 = 0.5;                         % Gewichtung in D2
        parameter.spade.W4 = 0.5;                         % Gewichtung in D2
    end
    % Angular Metric for Shape Similarity (AMSS)
    if any(selSimMeasures == "amss")
        parameter.amss.windowSize = [5, 7, 9];
    end

elseif strcmp(dataSource, "bearing")

    % Mahalanobis Distance
    if any(selSimMeasures == "mahalanobis")
        parameter.mahalanobis.numWantedPoints = [2, 3, 4, 5, 6, 7, 8, 9, 10]; % Anzahl verbleibender Datenpunkte (0 = keine Kürzung)
    end
    % Discrete Fourier Transform (DFT)
    if any(selSimMeasures == "dft")
        parameter.dft.numFreq = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]; % Anzahl Frequenzen am Anfang des Spektrums
    end
    % Edit Distance
    if any(selSimMeasures == "edit")
        parameter.edit.tol = [0.001, 0.005, 0.01, 0.05, 0.1, 0.15, 0.2];
    end
    % Longest Common Subsequence (LCSS)
    if any(selSimMeasures == "lcs")
        parameter.lcs.eps = [0.0001, 0.0005, 0.001, 0.005, 0.01];
    end
    % Minimum Jump Cost dissimilarity (MJC) (Symmetrische Version)
    if any(selSimMeasures == "mjc")
        parameter.mjc.betaVal = [3, 3.3, 3.5, 3.7, 4, 4.3, 4.5, 4.7, 5];
    end
    % Sequence Weighted Alignment (SWALE)
    if any(selSimMeasures == "swale")
        parameter.swale.p_sel = [-1]; % Bestrafung für Gap (< 0)
        parameter.swale.r_sel = [1]; % Belohnung für Match (> 0)
        parameter.swale.epsilon = [0.0001, 0.0005, 0.001, 0.005, 0.01];
    end
    % Spatial Assembly Distance (SpADe)
    if any(selSimMeasures == "spade")
        parameter.spade.numValForwindSize = [2, 4, 6, 8];
        parameter.spade.w_amp = [0.5, 1, 1.5, 2];
        parameter.spade.w_shp = [0, 0.5, 1];
        parameter.spade.epsilon = [0, 0.001, 0.01, 0.1];
        parameter.spade.W =  [0.5, 1];
    end
    % Angular Metric for Shape Similarity (AMSS)
    if any(selSimMeasures == "amss")
        parameter.amss.windowSize = [15, 20, 25, 30];
    end


elseif strcmp(dataSource, "filterFeature")

    % Mahalanobis Distance
    if any(selSimMeasures == "mahalanobis")
        parameter.mahalanobis.numWantedPoints = [2:20]; % Anzahl verbleibender Datenpunkte (0 = keine Kürzung)
    end
    % Discrete Fourier Transform (DFT)
    if any(selSimMeasures == "dft")
        parameter.dft.numFreq = [1:23]; % Anzahl Frequenzen am Anfang des Spektrums
    end
    % Edit Distance
    if any(selSimMeasures == "edit")
        parameter.edit.tol = [15:0.1:20];
    end
    % Longest Common Subsequence (LCSS)
    if any(selSimMeasures == "lcs")
        parameter.lcs.eps = [15:0.1:25];
    end
    % Minimum Jump Cost dissimilarity (MJC) (Symmetrische Version)
    if any(selSimMeasures == "mjc")
        parameter.mjc.betaVal = [0.5:0.05:1.5];
    end
    % Sequence Weighted Alignment (SWALE)
    if any(selSimMeasures == "swale")
        parameter.swale.p_sel = [-1]; % Bestrafung für Gap (< 0)
        parameter.swale.r_sel = [1]; % Belohnung für Match (> 0)
        parameter.swale.epsilon = [15:0.1:25];
    end
    % Spatial Assembly Distance (SpADe)
    if any(selSimMeasures == "spade")
        parameter.spade.numValForwindSize = [3:10]; % Fensterbreite als ungefähre Anzahl Messwerte je Fenster
        parameter.spade.w_amp =  [0.1:0.1:0.5];
        parameter.spade.w_shp =  [0.03:0.01:0.07];
        parameter.spade.epsilon = [0.005:0.002:0.015];
        parameter.spade.W =  [0.5:0.2:1.5];
    end
    % Angular Metric for Shape Similarity (AMSS)
    if any(selSimMeasures == "amss")
        parameter.amss.windowSize = [10:2:20]; % Fensterbreite der Glättung
    end

elseif strcmp(dataSource, "bearingFeature")

    % Mahalanobis Distance
    if any(selSimMeasures == "mahalanobis")
        parameter.mahalanobis.numWantedPoints = [2, 3, 4, 5, 6, 7, 8, 9, 10]; % Anzahl verbleibender Datenpunkte (0 = keine Kürzung)
    end
    % Discrete Fourier Transform (DFT)
    if any(selSimMeasures == "dft")
        parameter.dft.numFreq = [1:16]; % Anzahl Frequenzen am Anfang des Spektrums
    end
    % Edit Distance
    if any(selSimMeasures == "edit")
        parameter.edit.tol = [0.001:0.0001:0.01];
    end
    % Longest Common Subsequence (LCSS)
    if any(selSimMeasures == "lcs")
        parameter.lcs.eps = [0.001:0.0001:0.01];
    end
    % Minimum Jump Cost dissimilarity (MJC) (Symmetrische Version)
    if any(selSimMeasures == "mjc")
        parameter.mjc.betaVal = [4:0.01:4.5];
    end
    % Sequence Weighted Alignment (SWALE)
    if any(selSimMeasures == "swale")
        parameter.swale.p_sel = [-1]; % Bestrafung für Gap (< 0)
        parameter.swale.r_sel = [1]; % Belohnung für Match (> 0)
        parameter.swale.epsilon = [0.001:0.0001:0.01];
    end
    % Spatial Assembly Distance (SpADe)
    if any(selSimMeasures == "spade")
        parameter.spade.numValForwindSize = [12:14]; % Fensterbreite als ungefähre Anzahl Messwerte je Fenster
        parameter.spade.w_amp =  [0.4, 0.5, 0.6];
        parameter.spade.w_shp = [0, 0.0001, 0.0005];
        parameter.spade.epsilon = [0.0055, 0.0060, 0.0065];
        parameter.spade.W =  [1.8, 1.9, 2];
    end
    % Angular Metric for Shape Similarity (AMSS)
    if any(selSimMeasures == "amss")
        parameter.amss.windowSize = [25:30]; % Fensterbreite der Glättung
    end

else
    error("Unbekannte Daten!")

end

if ~exist("parameter", "var")
    parameter =  struct([]);
end

end