"""
Step 11 - ocr_mrz.py

What this does:
- Takes the final preprocessed MRZ image (5_threshold.jpg from Step 10)
- Runs Tesseract OCR on it
- Prints the raw text it reads

Run it from your project folder:
    python ocr_mrz.py

Requirements:
- Tesseract OCR engine installed (see Step 11.1 instructions)
- pytesseract installed (pip install pytesseract) - already done in Step 6
"""

from pathlib import Path
import pytesseract
from PIL import Image

# --- Settings you may need to change ---

# Point this to wherever tesseract.exe actually is on YOUR computer.
# This is the default install location on Windows.
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# The preprocessed image from Step 10
INPUT_IMAGE = Path("output/preprocessing/5_threshold.jpg")

# MRZ only ever uses these characters: A-Z, 0-9, and "<" as a filler.
# Telling Tesseract this in advance massively improves accuracy,
# since it won't waste guesses on punctuation, lowercase letters, etc.
MRZ_CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<"


def upscale(image, scale=3):
    """MRZ crops are small. Tesseract reads much better on larger images,
    so we resize up before running OCR."""
    new_size = (image.width * scale, image.height * scale)
    return image.resize(new_size, Image.LANCZOS)


def main():
    if not INPUT_IMAGE.exists():
        print(f"Image not found: {INPUT_IMAGE}")
        print("Run preprocess_mrz.py first (Step 10) to generate it.")
        return

    image = Image.open(INPUT_IMAGE)
    image = upscale(image, scale=3)

    # --psm 6 = "treat this as a single uniform block of text"
    # -c tessedit_char_whitelist = only allow MRZ characters
    config = f'--psm 6 -c tessedit_char_whitelist={MRZ_CHARS}'
    raw_text = pytesseract.image_to_string(image, config=config)

    print("=== Raw OCR output ===")
    print(raw_text)
    print("=======================")

    # Save it to a text file too, so we can inspect/reuse it later
    output_path = Path("output/ocr_raw_text.txt")
    output_path.write_text(raw_text, encoding="utf-8")
    print(f"\nAlso saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()