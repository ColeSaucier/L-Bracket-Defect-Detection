#Process 4k phone photo and issolate to component via OpenCV. Add edited images to new folder.

import cv2
import numpy as np
from pathlib import Path


# Sort the 4 points: top-left, top-right, bottom-right, bottom-left
def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]          # top-left
    rect[2] = pts[np.argmax(s)]          # bottom-right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]       # top-right
    rect[3] = pts[np.argmax(diff)]       # bottom-left
    return rect


def process_image(image_path):
    """Apply contour-based rotation + crop. Returns cropped image or None."""
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Could not load: {image_path}")
        return None

    # --- Contour approach ---
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower = np.array([20, 120, 120])
    upper = np.array([40, 255, 255])
    mask = cv2.inRange(hsv, lower, upper)

    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print(f"No contour found: {image_path}")
        return None

    cnt = max(contours, key=cv2.contourArea)

    # Oriented bounding box
    rect = cv2.minAreaRect(cnt)
    box = cv2.boxPoints(rect)
    box = np.intp(box)

    ordered = order_points(box)

    # Angle from top edge
    dx = ordered[1][0] - ordered[0][0]
    dy = ordered[1][1] - ordered[0][1]
    angle = np.degrees(np.arctan2(dy, dx))

    # Rotate
    center, size, _ = rect
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))

    # Crop with matched relative padding
    w, h = int(size[0]), int(size[1])
    if w < h:
        w, h = h, w

    pad_w = int(0.02 * w)
    pad_h = int(0.12 * h)

    x1 = max(0, int(center[0] - w / 2 - pad_w))
    y1 = max(0, int(center[1] - h / 2 - pad_h))
    x2 = min(rotated.shape[1], int(center[0] + w / 2 + pad_w))
    y2 = min(rotated.shape[0], int(center[1] + h / 2 + pad_h))
    cropped = rotated[y1:y2, x1:x2]

    return cropped


def process_folder(folder_path):
    folder = Path(folder_path)
    if not folder.is_dir():
        raise NotADirectoryError(folder_path)

    # Create output folder: original name + "edited"
    out_folder = folder.parent / f"{folder.name}_edited"
    out_folder.mkdir(exist_ok=True)

    # Collect and sort image files
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    images = sorted(
        [p for p in folder.iterdir() if p.suffix.lower() in extensions],
        key=lambda p: p.name.lower()
    )

    if not images:
        print("No images found.")
        return

    # Naming: start side=B, num=0
    # For each image: swap side; if side becomes A, increment; then save
    side = "B"
    num = 0
    folder_stem = folder.name

    for img_path in images:
        # Increment handling first
        side = "A" if side == "B" else "B"
        if side == "A":
            num += 1

        cropped = process_image(img_path)
        if cropped is None:
            print(f"Skipped: {img_path.name}")
            continue

        # Name: foldername + number + side
        out_name = f"{folder_stem}{num}{side}{img_path.suffix}"
        out_path = out_folder / out_name
        cv2.imwrite(str(out_path), cropped)
        print(f"Saved: {out_name}")

    print(f"\nDone. Output folder: {out_folder}")


if __name__ == "__main__":
    process_folder("/Users/colesaucier/Documents/PythonCode/2026/3D Print Defect Model for L Bracket/Good Batch")