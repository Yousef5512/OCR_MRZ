"""
Step 10 - preprocess_mrz.py

What this does:
- Loads our trained YOLO model
- Detects the MRZ box in an image
- Crops just that region out
- Applies preprocessing so OCR can read it more easily:
    1. Grayscale
    2. Denoise
    3. Contrast enhancement (CLAHE)
    4. Threshold (pure black & white)
- Saves EVERY stage as a separate image, so we can visually compare them

Run it from your project folder:
    python preprocess_mrz.py path/to/some_test_image.jpg
"""

import sys
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

# --- Settings you may need to change ---
WEIGHTS_PATH = Path("runs/detect/train-2/weights/best.pt")
DEFAULT_IMAGE = Path("data/valid/images/passport_0011_rotate_jpg.rf.618a7ebe5ce878762adac115466c81c0.jpg")
OUTPUT_DIR = Path("output/preprocessing")


def detect_mrz_box(model, image_path):
    """Run YOLO on the image and return the box with the highest confidence."""
    results = model(str(image_path))
    boxes = results[0].boxes

    if boxes is None or len(boxes) == 0:
        return None

    # If there are multiple detections, pick the one YOLO is most confident about
    best_box = max(boxes, key=lambda b: b.conf[0].item())
    x1, y1, x2, y2 = best_box.xyxy[0].tolist()
    return int(x1), int(y1), int(x2), int(y2)


def crop_with_padding(image, box, padding=5):
    """Crop the box out of the image, with a little extra margin (padding)
    so we don't accidentally cut off part of the MRZ text."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box

    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)

    return image[y1:y2, x1:x2]


def deskew(image):
    """Detect the tilt angle of the text and rotate the image to straighten it.

    How it works (in simple terms):
    - We find all the dark pixels (the text).
    - We fit a rotated rectangle around them.
    - That rectangle's angle tells us how tilted the text is.
    - We rotate the whole image back by that angle.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Invert + threshold so text becomes white on black
    # (easier for OpenCV to find the text pixels as one connected shape)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) == 0:
        return image  # nothing found, skip deskew

    angle = cv2.minAreaRect(coords)[-1]

    # cv2.minAreaRect returns angles in a quirky range; normalize it
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    # Skip rotation if the angle is tiny (already straight) or looks like
    # a detection error (very large angle usually means something went wrong)
    if abs(angle) < 0.5 or abs(angle) > 45:
        return image

    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    rotated = cv2.warpAffine(
        image, rotation_matrix, (w, h),
        flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    return rotated


def main():
    if len(sys.argv) > 1:
        image_path = Path(sys.argv[1])
    else:
        image_path = DEFAULT_IMAGE

    if not image_path.exists():
        print(f"Image not found: {image_path}")
        return

    if not WEIGHTS_PATH.exists():
        print(f"Trained model not found at: {WEIGHTS_PATH}")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Step A: Detect the MRZ box ---
    model = YOLO(str(WEIGHTS_PATH))
    box = detect_mrz_box(model, image_path)

    if box is None:
        print("No MRZ detected in this image.")
        return

    print(f"Detected MRZ box: {box}")

    # --- Step B: Load the original image and crop the MRZ ---
    image = cv2.imread(str(image_path))
    cropped = crop_with_padding(image, box)
    cv2.imwrite(str(OUTPUT_DIR / "1_cropped.jpg"), cropped)

    # --- Step B.5: Deskew (straighten tilted text) ---
    deskewed = deskew(cropped)
    cv2.imwrite(str(OUTPUT_DIR / "1b_deskewed.jpg"), deskewed)

    # --- Step C: Grayscale ---
    # Removes color information, keeps only brightness.
    # OCR engines work on brightness patterns, not color.
    gray = cv2.cvtColor(deskewed, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(str(OUTPUT_DIR / "2_gray.jpg"), gray)

    # --- Step D: Denoise ---
    # Smooths out small grainy noise while trying to keep text edges sharp.
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    cv2.imwrite(str(OUTPUT_DIR / "3_denoised.jpg"), denoised)

    # --- Step E: Contrast enhancement (CLAHE) ---
    # CLAHE = Contrast Limited Adaptive Histogram Equalization.
    # In simple terms: it makes dark areas darker and light areas lighter,
    # locally, so text stands out more clearly from the background.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrasted = clahe.apply(denoised)
    cv2.imwrite(str(OUTPUT_DIR / "4_contrast.jpg"), contrasted)

    # --- Step F: Threshold (convert to pure black & white) ---
    # Otsu's method automatically picks the best brightness cutoff point,
    # so we don't have to guess a fixed number ourselves.
    _, thresholded = cv2.threshold(
        contrasted, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    cv2.imwrite(str(OUTPUT_DIR / "5_threshold.jpg"), thresholded)

    print(f"\nAll preprocessing stages saved in: {OUTPUT_DIR.resolve()}")
    print("Open each image (1 through 5) to see how the MRZ gets cleaned up step by step.")


if __name__ == "__main__":
    main()