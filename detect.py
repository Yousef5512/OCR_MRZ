"""
Step 9 - detect.py

What this does:
- Loads our trained YOLO model (best.pt)
- Runs it on ONE test image
- Draws a box around the detected MRZ
- Saves the result so we can look at it
- Prints the box coordinates (in pixels) so we can crop it later

Run it from your project folder:
    python detect.py path/to/some_test_image.jpg

If you don't pass an image path, it will look for a default one
(change DEFAULT_IMAGE below to any image on your computer).
"""

import sys
from pathlib import Path
from ultralytics import YOLO

# --- Settings you may need to change ---
WEIGHTS_PATH = Path("runs/detect/train-2/weights/best.pt")  # your trained model
DEFAULT_IMAGE = Path("data/valid/images/passport_0011_rotate_jpg.rf.618a7ebe5ce878762adac115466c81c0.jpg")              # fallback test image
OUTPUT_DIR = Path("output/detections")                       # where results are saved


def main():
    # Get image path from command line, or use the default
    if len(sys.argv) > 1:
        image_path = Path(sys.argv[1])
    else:
        image_path = DEFAULT_IMAGE

    if not image_path.exists():
        print(f"Image not found: {image_path}")
        print("Pass a valid image path, e.g.:")
        print("    python detect.py test_images/sample1.jpg")
        return

    if not WEIGHTS_PATH.exists():
        print(f"Trained model not found at: {WEIGHTS_PATH}")
        return

    # Load our trained MRZ detector
    model = YOLO(str(WEIGHTS_PATH))

    # Run detection on the image
    results = model(str(image_path))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # results is a list (one entry per image); we only passed one image
    result = results[0]

    # Save the image with the box drawn on it, so we can look at it
    save_path = OUTPUT_DIR / f"detected_{image_path.name}"
    result.save(filename=str(save_path))
    print(f"Saved visualization to: {save_path}")

    # Print the box coordinates in pixels (we'll need these for cropping later)
    boxes = result.boxes
    if boxes is None or len(boxes) == 0:
        print("No MRZ detected in this image.")
        return

    print(f"\nFound {len(boxes)} MRZ box(es):")
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box.xyxy[0].tolist()  # corner coordinates in pixels
        conf = box.conf[0].item()               # confidence score (0 to 1)
        print(f"  Box {i}: x1={x1:.0f}, y1={y1:.0f}, x2={x2:.0f}, y2={y2:.0f}  (confidence={conf:.2f})")


if __name__ == "__main__":
    main()