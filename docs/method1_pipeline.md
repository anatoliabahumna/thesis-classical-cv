# Method 1 Pipeline

This MVP implements a classical computer vision baseline for blister-pack analysis under a mostly controlled capture setup. It is deliberately transparent and configurable so you can inspect each stage, retune thresholds, and replace modules later.

## Processing Stages

1. Load one blister image from disk.
2. Convert to grayscale, optionally normalize contrast, apply CLAHE, and denoise with blur.
3. Try to localize the blister region with contour geometry. If ROI detection is weak, fall back to the full image and record a warning.
4. Run Canny edge detection on the ROI.
5. Run `cv2.HoughCircles` as the primary cavity detector.
6. If the Hough result looks unreliable, run a contour or ellipse fallback detector.
7. Extract per-region handcrafted features.
8. Classify each detected region as `present` or `missing` using explicit threshold rules.
9. Save debug images, JSON output, and concise terminal summaries.

## First-Pass Feature Set

The first iteration uses only these three region features:

- `mean_intensity`: grayscale mean inside the candidate circle.
- `edge_density`: fraction of edge pixels inside the candidate circle.
- `center_ring_contrast`: absolute intensity difference between a center disk and an outer ring.

The code is intentionally structured so `gradient energy` and `Laplacian variance` can be added later if the first three features are not discriminative enough on real blister samples.

## Key Parameters To Tune First

- `detection.hough.minRadius` and `detection.hough.maxRadius`: align these with the expected pill or cavity size in pixels.
- `detection.hough.minDist`: prevent duplicate detections on neighboring cavities.
- `detection.hough.param2`: lower values usually increase sensitivity and false positives; higher values reduce detections.
- `edge.canny_low` and `edge.canny_high`: adjust edge strength sensitivity.
- `classification.present.*` and `classification.missing.*`: tune the rule thresholds using the saved JSON feature values and debug overlays.

## Current Limitations

- ROI localization is geometric and lightweight. It does not yet rectify full perspective distortion.
- Detection assumes pill or cavity regions are roughly circular.
- The rule-based classifier is intentionally simple and may need per-setup threshold tuning.
- Strong reflections, severe blur, or unusual blister materials can still reduce reliability.
