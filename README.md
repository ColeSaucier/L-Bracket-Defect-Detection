Project utilizing anomalib Python package and OpenCV for defect detection (particularly 3d printed L brackets).

Python scripts 
- Pre-process script cropping images to components.
- Training script to build a model on 'good' processed 640x640 images.
- Evaluate script for a new component (evaluates two sides and applies model and threshold).

Used for defect detection in 3d printed L-bracket particularly stringing/hole occlusion issues.

On test data, correctly labeled all defect components (9/9) and labeled most good components as good (4/5). 
With the small dataset of only 35 total components it's good, correctly identifying all defects, though could be improved with better printer settings for our good set and more data.

Photos were shot with an Android from 2022 on the 48MP main camera with good book lighting and consistent setup.
<img width="1500" height="750" alt="workspaceartifactsaveraged_scores_scatter" src="https://github.com/user-attachments/assets/fbab6702-4eb7-4ed3-a7fa-e42a5d5ec6d0" />

"Good" outlier mislabeled:

<img width="655" height="668" alt="Good Batch8A" src="https://github.com/user-attachments/assets/e8905de7-f1c5-4abd-8de7-4d1f22eb0e6e" />
<img width="652" height="669" alt="Good Batch8B" src="https://github.com/user-attachments/assets/da1b058c-850f-449e-b82c-17918bee6067" />

