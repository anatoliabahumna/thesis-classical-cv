# Controlled Classical CV Pipeline

This pipeline performs blister-pack pill presence and absence analysis under controlled capture conditions. It is specialized for top-down images of circular pills or circular blister cavities captured with uniform lighting, stable camera distance, stable camera angle, and a tuned OpenCV configuration.

The method is classical computer vision only. It does not train machine-learning models, does not run AI inference, and does not depend on neural networks.

## Processing Stages

1. Load one blister-pack image from disk.
2. Convert the image to grayscale and apply configured preprocessing.
3. Detect the blister region of interest using edge and contour geometry.
4. Run Canny edge detection inside the selected ROI.
5. Detect circular pill or cavity candidates with `cv2.HoughCircles`.
6. Use the configured contour fallback when Hough detections do not satisfy validation rules.
7. Extract per-region handcrafted features.
8. Classify each detected region as `present` or `missing` using configured rule thresholds.
9. Build the result dictionary and write configured JSON/debug artifacts.

## Feature Set

Each detected circular candidate receives these features:

- `mean_intensity`: grayscale mean inside the candidate circle.
- `edge_density`: fraction of edge pixels inside the candidate circle.
- `center_ring_contrast`: absolute intensity difference between a center disk and an outer ring.

The classifier scores every candidate against the configured present and missing rule sets. The result includes the selected label, rule scores, rule hits/misses, and low-confidence status.

## Configuration

The default configuration lives in:

```text
configs/default.yaml
```

The main parameter groups are:

- `preprocessing`: normalization, CLAHE, median blur, and Gaussian blur.
- `roi`: ROI Canny thresholds, morphology, rectangularity, area threshold, and padding.
- `edge`: Canny thresholds for candidate detection.
- `detection.hough`: circle transform radius, distance, and accumulator settings.
- `detection.validation`: expected candidate count and radius consistency checks.
- `detection.fallback`: contour-based candidate detection thresholds.
- `classification`: feature masks, present/missing thresholds, and low-confidence vote gap.
- `output`: JSON and debug-image artifact behavior.

## Operating Envelope

Supported:

- circular pills or circular blister cavities
- top-down capture
- uniform lighting
- stable camera setup
- image scale matching the tuned Hough radius range
- single-image analysis

Outside the defined operating envelope:

- arbitrary pill shapes
- elongated capsules
- heavy perspective distortion
- uncontrolled lighting
- strongly varying image scale
- general medical-image analysis
