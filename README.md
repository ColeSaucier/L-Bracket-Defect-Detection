Quick project utilizing anomalib Python package and OpenCV for defect detection (particularly 3d printed L brackets).

Python scripts 
- Pre-process script cropping images to components.
- Training script to build a model on 'good' processed 640x640 images.
- Evaluate script for a new component (evaluates two sides and applies model and threshold).

Used for defect detection in 3d printed L-bracket particularly stringing and hole occlusion.

On test data, correctly labeled all defect components (9/9) and labeled most good components as good (4/5). 
With the small dataset of only 35 total components it's good, correctly identifying all defects, though could be improved with better printer settings for our good set and more data.

Photos were shot with an Android from 2022 on the 48MP main camera with good book lighting and consistent setup.
