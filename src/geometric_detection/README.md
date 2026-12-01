Main code for geometric structure detection

See `src/geometric_detection/__init__.py` for coordinate conventions and helpers.

TODO (Alan)
- [x] lines.py: DeepLSD wrapper -> line segments
- [x] vp.py: ransac computation of vanishing points (grouping lines into vanishing points)
- [x] scores.py: 3 scores, convergence of lines to vanishing points, camera validity, horizon VPs collinear
- [x] camera.py: focal length + principal point from vanishing points
- [x] __init__.py: coordinate convention + helpers
- [x] metrics.py: AUC (bootstrap CI), TPR @ 1% FPR (sameer)
- [x] preprocess.py: image preprocessing (sameer)
- [x] visualizer.py: draw lines, VPs, etc for failure gallery (sameer)
