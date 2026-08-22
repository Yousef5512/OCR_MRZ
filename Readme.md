# Passport MRZ Detection and Extraction Pipeline

An end-to-end Computer Vision pipeline to detect, crop, preprocess, and extract structured JSON data from passport Machine Readable Zones (MRZ).

## Architecture
1. **Object Detection**: YOLOv8 (trained to localize the MRZ region).
2. **Preprocessing**: OpenCV (Grayscale conversion, 2x upscaling, Gaussian Blur, Otsu's Thresholding).
3. **OCR**: Tesseract OCR (configured with character whitelist and PSM 6).
4. **MRZ Parsing**: Slicing according to ICAO 9303 standard to export structured JSON.

## Performance Metrics
- **Precision**: 0.998
- **Recall**: 0.979
- **mAP50**: 0.981
- **mAP50-95**: 0.725

## Installation & Setuppy