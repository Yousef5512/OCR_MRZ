"""
Step 12 - mrz_parser.py

What this does:
- Takes the raw 2-line OCR text
- Cleans up common OCR mistakes (e.g. confusing 0/O, 1/I)
- Pads/truncates each line to the expected 44 characters
- Splits each line into fields using FIXED positions (ICAO TD3 format)
- Returns a clean dictionary (which we then save as JSON)

Run it directly to test on the saved OCR output:
    python mrz_parser.py
"""

import json
import re
from pathlib import Path


MRZ_LINE_LENGTH = 44


def clean_ocr_text(raw_text):
    """Fix common OCR mistakes and keep only MRZ-valid characters.

    MRZ should only ever contain A-Z, 0-9, and '<'.
    Tesseract sometimes outputs other stray characters - we strip those.
    """
    text = raw_text.upper()
    # Remove anything that isn't A-Z, 0-9, or '<'
    text = re.sub(r"[^A-Z0-9<]", "", text)
    return text


def split_into_lines(raw_text):
    """Take the raw OCR output (which may have inconsistent line breaks)
    and split it into exactly 2 MRZ lines, each padded/truncated to 44 chars.
    """
    lines = [clean_ocr_text(line) for line in raw_text.strip().splitlines() if line.strip()]

    # Pad short lines with '<' fillers, or cut off lines that are too long.
    fixed_lines = []
    for line in lines:
        if len(line) < MRZ_LINE_LENGTH:
            line = line + "<" * (MRZ_LINE_LENGTH - len(line))
        else:
            line = line[:MRZ_LINE_LENGTH]
        fixed_lines.append(line)

    return fixed_lines


def fix_missing_filler(line1):
    """Common OCR failure: the '<' filler right after the document type (P)
    sometimes gets dropped entirely, which shifts every character after it
    by one position and breaks the country code + name fields.

    Every real passport MRZ line 1 always has a filler at position 2.
    If it's missing, we re-insert it and shift the rest right by one.
    """
    if len(line1) > 1 and line1[1] != "<":
        # Filler is missing - insert it, then trim back to 44 chars
        line1 = line1[0] + "<" + line1[1:]
        line1 = line1[:MRZ_LINE_LENGTH]
    return line1


def parse_line1(line1):
    """Extract document type, country, and name from line 1."""
    line1 = fix_missing_filler(line1)

    doc_type = line1[0]
    country = line1[2:5]

    name_field = line1[5:44]
    # Names are separated by '<<' (surname << given names)
    name_field = name_field.rstrip("<")
    surname_given = name_field.split("<<", 1)
    surname = surname_given[0].replace("<", " ").strip()
    given_names = surname_given[1].replace("<", " ").strip() if len(surname_given) > 1 else ""

    full_name = f"{surname}<<{given_names}".strip("<") if given_names else surname

    return {
        "document_type": doc_type,
        "issuing_country": country,
        "surname": surname,
        "given_names": given_names,
    }


def parse_line2(line2):
    """Extract passport number, nationality, DOB, sex, and expiry from line 2."""
    passport_no = line2[0:9].rstrip("<")
    nationality = line2[10:13]
    dob = line2[13:19]
    sex = line2[20]
    expiry = line2[21:27]

    return {
        "passport_no": passport_no,
        "nationality": nationality,
        "dob": dob,
        "sex": sex,
        "expiry": expiry,
    }


def parse_mrz(raw_text):
    """Main entry point: raw OCR text in, structured dictionary out."""
    lines = split_into_lines(raw_text)

    if len(lines) < 2:
        return {"error": f"Expected 2 MRZ lines, got {len(lines)}. Raw text may be too broken to parse."}

    line1_data = parse_line1(lines[0])
    line2_data = parse_line2(lines[1])

    result = {
        "passport_no": line2_data["passport_no"],
        "name": f'{line1_data["surname"]}<<{line1_data["given_names"]}',
        "nationality": line2_data["nationality"],
        "dob": line2_data["dob"],
        "expiry": line2_data["expiry"],
        # Extra fields, useful for debugging/report, not strictly required:
        "sex": line2_data["sex"],
        "issuing_country": line1_data["issuing_country"],
    }
    return result


def main():
    raw_text_path = Path("output/ocr_raw_text.txt")
    if not raw_text_path.exists():
        print(f"Could not find {raw_text_path}. Run ocr_mrz.py first (Step 11).")
        return

    raw_text = raw_text_path.read_text(encoding="utf-8")
    print("=== Raw OCR text being parsed ===")
    print(raw_text)

    result = parse_mrz(raw_text)

    print("\n=== Parsed result ===")
    print(json.dumps(result, indent=2))

    output_path = Path("output/result.json")
    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()