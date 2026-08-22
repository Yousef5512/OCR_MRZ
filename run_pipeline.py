"""
Step 13 - run_pipeline.py

The FULL pipeline in one script:
    Image -> YOLO detect MRZ -> crop -> deskew -> preprocess -> OCR -> parse -> JSON

Works two ways:
    1) One image:
        python run_pipeline.py path/to/image.jpg

    2) A whole folder of test images (easy + hard cases):
        python run_pipeline.py path/to/folder --batch

In batch mode, it saves one JSON file per image into output/results/,
plus a summary printed at the end (how many succeeded/failed).
"""

import sys
import json
import re
import argparse
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from PIL import Image as PILImage
from ultralytics import YOLO

# ============================================================
# Settings you may need to change
# ============================================================
WEIGHTS_PATH = Path("runs/detect/train-2/weights/best.pt")
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

OUTPUT_DIR = Path("output/results")
DEBUG_DIR = Path("output/debug")  # saves intermediate images for inspection

MRZ_LINE_LENGTH = 44
MRZ_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"


# ============================================================
# Step A - Detection (from detect.py)
# ============================================================
def detect_mrz_box(model, image_path):
    results = model(str(image_path), verbose=False)
    boxes = results[0].boxes
    if boxes is None or len(boxes) == 0:
        return None
    best_box = max(boxes, key=lambda b: b.conf[0].item())
    x1, y1, x2, y2 = best_box.xyxy[0].tolist()
    return int(x1), int(y1), int(x2), int(y2)


# ============================================================
# Step B - Crop + Deskew + Preprocess (from preprocess_mrz.py)
# ============================================================
def crop_with_padding(image, box, padding=5):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(w, x2 + padding)
    y2 = min(h, y2 + padding)
    return image[y1:y2, x1:x2]


def deskew(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) == 0:
        return image
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) < 0.5 or abs(angle) > 45:
        return image
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, rotation_matrix, (w, h),
                           flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def preprocess_for_ocr(cropped):
    deskewed = deskew(cropped)
    gray = cv2.cvtColor(deskewed, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    contrasted = clahe.apply(denoised)
    _, thresholded = cv2.threshold(contrasted, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresholded


# ============================================================
# Step C - OCR (from ocr_mrz.py)
# ============================================================
def run_ocr(preprocessed_image):
    pil_image = PILImage.fromarray(preprocessed_image)
    scale = 3
    pil_image = pil_image.resize((pil_image.width * scale, pil_image.height * scale), PILImage.LANCZOS)
    config = f"--psm 6 -c tessedit_char_whitelist={MRZ_CHARS}"
    return pytesseract.image_to_string(pil_image, config=config)


# ============================================================
# Step D - Parsing (from mrz_parser.py)
# ============================================================
def clean_ocr_text(raw_text):
    text = raw_text.upper()
    return re.sub(r"[^A-Z0-9<]", "", text)


def split_into_lines(raw_text):
    lines = [clean_ocr_text(line) for line in raw_text.strip().splitlines() if line.strip()]
    fixed_lines = []
    for line in lines:
        if len(line) < MRZ_LINE_LENGTH:
            line = line + "<" * (MRZ_LINE_LENGTH - len(line))
        else:
            line = line[:MRZ_LINE_LENGTH]
        fixed_lines.append(line)
    return fixed_lines


def fix_missing_filler(line1):
    if len(line1) > 1 and line1[1] != "<":
        line1 = line1[0] + "<" + line1[1:]
        line1 = line1[:MRZ_LINE_LENGTH]
    return line1


def parse_line1(line1):
    line1 = fix_missing_filler(line1)
    doc_type = line1[0]
    country = line1[2:5]
    name_field = line1[5:44].rstrip("<")
    surname_given = name_field.split("<<", 1)
    surname = surname_given[0].replace("<", " ").strip()
    given_names = surname_given[1].replace("<", " ").strip() if len(surname_given) > 1 else ""
    return {"document_type": doc_type, "issuing_country": country,
            "surname": surname, "given_names": given_names}


def parse_line2(line2):
    passport_no = line2[0:9].rstrip("<")
    nationality = line2[10:13]
    dob = line2[13:19]
    sex = line2[20]
    expiry = line2[21:27]
    return {"passport_no": passport_no, "nationality": nationality,
            "dob": dob, "sex": sex, "expiry": expiry}


def parse_mrz(raw_text):
    lines = split_into_lines(raw_text)
    if len(lines) < 2:
        return {"error": f"Expected 2 MRZ lines, got {len(lines)}."}
    line1_data = parse_line1(lines[0])
    line2_data = parse_line2(lines[1])
    return {
        "passport_no": line2_data["passport_no"],
        "name": f'{line1_data["surname"]}<<{line1_data["given_names"]}',
        "nationality": line2_data["nationality"],
        "dob": line2_data["dob"],
        "expiry": line2_data["expiry"],
        "sex": line2_data["sex"],
        "issuing_country": line1_data["issuing_country"],
    }


# ============================================================
# Full pipeline for ONE image
# ============================================================
def process_image(model, image_path, save_debug_images=False):
    image = cv2.imread(str(image_path))
    if image is None:
        return {"error": f"Could not read image: {image_path}"}

    box = detect_mrz_box(model, image_path)
    if box is None:
        return {"error": "No MRZ detected"}

    cropped = crop_with_padding(image, box)
    preprocessed = preprocess_for_ocr(cropped)

    if save_debug_images:
        DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(DEBUG_DIR / f"{image_path.stem}_cropped.jpg"), cropped)
        cv2.imwrite(str(DEBUG_DIR / f"{image_path.stem}_preprocessed.jpg"), preprocessed)

    raw_text = run_ocr(preprocessed)
    result = parse_mrz(raw_text)
    result["_raw_ocr_text"] = raw_text.strip()
    result["_detected_box"] = box
    return result


# ============================================================
# Entry point
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("path", help="Path to an image, or a folder if using --batch")
    parser.add_argument("--batch", action="store_true", help="Treat path as a folder of images")
    parser.add_argument("--debug", action="store_true", help="Save cropped/preprocessed images for inspection")
    args = parser.parse_args()

    if not WEIGHTS_PATH.exists():
        print(f"Trained model not found at: {WEIGHTS_PATH}")
        return

    model = YOLO(str(WEIGHTS_PATH))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    input_path = Path(args.path)

    if args.batch:
        if not input_path.is_dir():
            print(f"{input_path} is not a folder. Use --batch only with a folder.")
            return

        image_paths = sorted([p for p in input_path.iterdir()
                               if p.suffix.lower() in (".jpg", ".jpeg", ".png")])

        if not image_paths:
            print(f"No images found in {input_path}")
            return

        succeeded, failed = 0, 0
        for image_path in image_paths:
            result = process_image(model, image_path, save_debug_images=args.debug)
            out_file = OUTPUT_DIR / f"{image_path.stem}.json"
            out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")

            if "error" in result:
                failed += 1
                print(f"[FAIL] {image_path.name}: {result['error']}")
            else:
                succeeded += 1
                print(f"[OK]   {image_path.name} -> {out_file.name}")

        print(f"\nDone. {succeeded} succeeded, {failed} failed.")
        print(f"JSON results saved in: {OUTPUT_DIR.resolve()}")

    else:
        if not input_path.exists():
            print(f"Image not found: {input_path}")
            return

        result = process_image(model, input_path, save_debug_images=args.debug)
        print(json.dumps(result, indent=2))

        out_file = OUTPUT_DIR / f"{input_path.stem}.json"
        out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nSaved to: {out_file.resolve()}")


if __name__ == "__main__":
    main()