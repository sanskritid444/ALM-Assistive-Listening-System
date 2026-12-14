# Holistic Landmarker asset

The 12-class INCLUDE checkpoint was trained with MediaPipe Holistic Landmarker.
Place `holistic_landmarker.task` in this directory:

`backend/isl/models/holistic_landmarker.task`

The ALM camera recognizer loads both the 55-class hand/pose checkpoint and the
12-class Holistic checkpoint. Each model evaluates the same camera window with
its own feature pipeline. If one returns a prediction above its confidence
threshold, the result with the larger margin above threshold is shown. Their
label sets are disjoint, for 67 modeled labels total. If a model fails to load,
the other can still provide camera predictions and the backend health response
reports the partial model availability.
