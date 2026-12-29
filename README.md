**3D-Print L-Bracket Defect Detection (PyTorch)**

ML detection pipeline for identifying defects (primarily stringing and hole occlusion) on 3D-printed L-brackets. The system is trained only on good examples. A frozen ImageNet-pretrained ResNet50 (via torchvision) extracts 2048-dimensional features; a Mahalanobis distance model is then fit on those features. At inference time each component is photographed from two sides; the two anomaly scores are averaged (paired evaluation) and compared against a threshold.Results.

- All defect components correctly flagged
- All good components correctly accepted except one outlier (light stringing)
- Perfect separation on the remaining test set after averaging the two views

Notes
- Dataset is small (~35 components total).
- Defects were produced with deliberately poor print settings rather than collected from normal production.
- Images captured with a 2022 Android phone (48 MP main camera) under consistent lighting and setup.
- A simple preprocessing crop centers the bracket (OpenCV).

Scripts
- Pytorch_ResNet.py — feature extraction, Mahalanobis fitting, and evaluation
- evaluate_pairs.py — pair-aware inference on a folder of A/B images

<img width="1500" height="750" alt="Figure_PyTorchPreModel_Data" src="https://github.com/user-attachments/assets/4dbe0e36-c0c1-4635-baf7-7acea7e11fef" />





---------------------------------------------------------------------------------------------------------------
**Anomalib Version**

On test data, correctly labeled all defect components (9/9). Labeled most good components as good (4/5). 

Scripts 
- Pre-process script cropping images to components.
- Training script to build a model on 'good' processed 640x640 images.
- Evaluate script for inference on a new component (evaluates two sides and applies model and threshold).


With the small dataset of only 35 total components it's good, correctly identifying all defects, though could be improved with perfect printer settings (and more data).

Photos were shot with an Android from 2022 on the 48MP main camera with good book lighting and consistent setup.
<img width="1500" height="750" alt="workspaceartifactsaveraged_scores_scatter" src="https://github.com/user-attachments/assets/fbab6702-4eb7-4ed3-a7fa-e42a5d5ec6d0" />

"Good" outlier mislabeled:

<img width="655" height="668" alt="Good Batch8A" src="https://github.com/user-attachments/assets/e8905de7-f1c5-4abd-8de7-4d1f22eb0e6e" />
<img width="652" height="669" alt="Good Batch8B" src="https://github.com/user-attachments/assets/da1b058c-850f-449e-b82c-17918bee6067" />

