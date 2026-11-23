# Public dataset: HaGRID v2 (HAnd Gesture Recognition Image Dataset)

- Source: https://github.com/hukenovs/hagrid  — paper: https://arxiv.org/abs/2206.08219
- License: Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0)
- We used only the annotations file (`annotations_with_landmarks/annotations.zip`, 686 MB):
  MediaPipe hand landmarks for each hand. No images.
- `hagrid_landmarks.csv` = 15,000 hands from 6,771 different people, 2,500 per gesture,
  at most 3 hands per person, already in Hand Slides' feature format (42 numbers, see `common.features`).
- Made with `convert_hagrid.py` (in this folder).

| HaGRID gesture | our gesture |
|---|---|
| palm, stop | open (แบมือ) |
| fist | fist (กำมือ) |
| one, point | point (ชี้นิ้ว) |
| peace, two_up | two (ชูสองนิ้ว) |
| ok | pinch (จีบนิ้ว) |
| no_gesture, call, like, dislike, rock, mute | other (ท่าอื่น ๆ) |

HaGRID gives landmarks in 0..1 image coordinates without the image size, so portrait and
landscape photos are stretched differently. The palm (wrist + knuckles) keeps its shape in every
gesture, so `convert_hagrid.py` estimates each user's photo aspect from the palm proportions
(0.786 width/length, measured on the kinivi data) and corrects x before normalising.
Check: a model trained only on kinivi recognises these HaGRID hands 87% correctly (86% without the fix).

The column `split` keeps HaGRID's own train/test split (split by person), which `train.py` uses
as an unseen-people test set when we have no data of our own yet.
