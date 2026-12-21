# Third-party notices

The following files contain code derived from third-party sources. These parts are subject to their original licenses, not to the MIT License of this repository.

## Keras callbacks (Apache License 2.0)

`weighted_training/Train_Nets.py`: the classes `CustomEarlyStopping` and `CustomModelCheckpoint` are modified versions of `EarlyStopping` and `ModelCheckpoint` from Keras 3.3.3
(<https://github.com/keras-team/keras/blob/v3.3.3/keras/src/callbacks/early_stopping.py>, <https://github.com/keras-team/keras/blob/v3.3.3/keras/src/callbacks/model_checkpoint.py>).
Copyright The Keras Authors. Licensed under the Apache License, Version 2.0 (see `weighted_training/LICENSE_Apache-2.0.txt`).
Modifications: an initial validation loss (e.g. of the untrained model) can be passed as the starting reference for the best value, and an initial threshold for saving checkpoints.

## arrow (BSD license)

`similarity_assessment/Libraries/Hilfsfunktionen_eigen/myfct_draw_arrow.m` is a renamed, otherwise unmodified copy of `arrow` (version 2.3.0, 3 May 2023) by Erik A. Johnson, MATLAB Central File Exchange 278 (<https://www.mathworks.com/matlabcentral/fileexchange/278-arrow>).
Copyright (c) 2023, Erik A Johnson. Distributed under the BSD license of the File Exchange submission; see `similarity_assessment/Libraries/Hilfsfunktionen_eigen/LICENSE_myfct_draw_arrow.txt`.

## Discrete Frechet Distance (BSD license)

`similarity_assessment/Libraries/DiscreteFrechetDistance_eigen/calcDiscreteFrechetDist.m` is a modified version of `DiscreteFrechetDist` (version 1.4.0, 29 May 2013) by Zachary Danziger, MATLAB Central File Exchange 31922 (<https://www.mathworks.com/matlabcentral/fileexchange/31922-discrete-frechet-distance>).
Copyright (c) 2011, Zachary Danziger. Distributed under the BSD license of the File Exchange submission; see `similarity_assessment/Libraries/DiscreteFrechetDistance_eigen/LICENSE_calcDiscreteFrechetDist.txt`.
Modifications by Marcel Braig: renamed variables, German comments, point distances computed with `pdist2` (selectable distance measure), coupling sequence computed only when plotting is enabled, plots for one- and two-dimensional series and an additional plot of the aligned signals.

## Hausdorff Distance (BSD license)

`similarity_assessment/Libraries/Hausdorff_eigen/calcHausdorffDist.m`: the optional visualization (point sets with their minimum distances and the distance matrix) is taken from `HausdorffDist` (version 1.6.0, 2 April 2013) by Zachary Danziger, MATLAB Central File Exchange 26738 (<https://www.mathworks.com/matlabcentral/fileexchange/26738-hausdorff-distance>). The distance computation itself is a separate implementation based on `pdist2` with a selectable distance measure.
Copyright (c) 2010, Zachary Danziger. Distributed under the BSD license of the File Exchange submission; see `similarity_assessment/Libraries/Hausdorff_eigen/LICENSE_calcHausdorffDist.txt`.

## pretty confusion matrix (Apache License 2.0)

`weighted_training/pretty_cm.py` is a modified version of `pretty_cm.py` from "pretty-confusion-matrix" by Phongsathorn Kittiworapanya (<https://github.com/phongsathorn1/pretty-confusion-matrix>), which itself was forked and modified from "pretty-print-confusion-matrix" by Wagner Cipriano (<https://github.com/wcipriano/pretty-print-confusion-matrix>).
Copyright 2021 Phongsathorn Kittiworapanya; original code by Wagner Cipriano. Both projects are licensed under the Apache License, Version 2.0 (see `weighted_training/LICENSE_Apache-2.0.txt`); neither provides a NOTICE file. The file in this repository remains under the Apache License 2.0.
Modifications by Marcel Braig: German docstrings and comments, optional saving of the figure as PDF (parameter `savePath`), and a non-interactive matplotlib backend.
