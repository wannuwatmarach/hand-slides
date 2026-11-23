# Public dataset: kinivi / hand-gesture-recognition-mediapipe

- Source: https://github.com/kinivi/hand-gesture-recognition-mediapipe
  (`model/keypoint_classifier/keypoint.csv`, original author Kazuhito Takahashi, English version by Nikita Kiselov)
- License: Apache License 2.0 (see `LICENSE` in this folder)
- 4,787 hand poses, each = 21 MediaPipe hand landmarks (x, y) relative to the wrist
- Classes: 0 Open, 1 Close, 2 Pointer, 3 OK

How Hand Slides uses it (`public_data.py`):

| their class | our gesture |
|---|---|
| Open | open (แบมือ) |
| Close | fist (กำมือ) |
| Pointer | point (ชี้นิ้ว) |
| OK | pinch (จีบนิ้ว: thumb touches index) |

Each row is re-scaled by palm size (the same as `common.features`) and also added mirrored,
so it works for both hands. The public data is always used for training only; the test set
is our own hands, so the accuracy we report is on people the public data never saw.
