# Screen Grabber

Run the manual/assisted annotation tool from the repository root:

```bash
uv run streamlit run tools/screen_grabber/app.py
```

`approved_annotations.jsonl` and `skipped_patients.jsonl` are stored beside the
app. Approved records include project/patient IDs, representative image path,
image dimensions, annotation source, and top-left/top-right/bottom-right/
bottom-left coordinates.

## Extraction methods

Select a method above the image, adjust its available controls in the sidebar,
then click **Run method** to preview the detected outline and perspective-
corrected screen. Automatic methods estimate four screen corners; inspect the
preview before approving. The sidebar only shows method-specific controls for
the selected method.

### Automatic methods

- **LAB Pillarbox** finds dark vertical pillar bars using the image's LAB
  lightness channel. It thresholds the lightness image, removes small regions
  with morphological opening, joins nearby regions with closing, then searches
  for two tall, filled contours. Their combined hull estimates the screen
  corners.
- **LAB Variant** uses the same LAB threshold and contour cleanup, but tests
  each of the largest candidate contours as a possible pillar bar. It estimates
  corners from the first contour that passes the shape checks. Unlike LAB
  Pillarbox, this method uses the **Candidates** setting.
- **HSV Bezel** separates a bright, low-saturation (white) bezel from the
  screen, then closes gaps in the resulting mask. It checks large contours and
  accepts a hull that fills most of its enclosing rotated rectangle; polygon
  approximation or the rectangle supplies the four corners.
- **Otsu** converts the image to grayscale, blurs it, and automatically
  thresholds it with Otsu's method. It closes gaps and searches the largest
  contours for a four-corner polygon.
- **Canny** blurs the grayscale image, detects edges with Canny, and searches
  the largest resulting contours for a four-corner polygon.

### Automatic method parameters

| Sidebar control | Methods | Meaning and default |
| --- | --- | --- |
| **LAB threshold** | LAB Pillarbox, LAB Variant | Lightness cutoff from 0 to 255; pixels at or below it are treated as dark. Default: `45`. |
| **Candidates** | LAB Variant, HSV Bezel, Otsu, Canny | Number of largest contours to test. Range: `1–20`; default: `5`. LAB Pillarbox instead checks all contours. |
| **Canny low / Canny high** | Canny | Lower and upper edge-detection thresholds. Each ranges from `0–255`; defaults: `50` and `100`. |
| **LAB pillar aspect ratio** | LAB Pillarbox, LAB Variant | Minimum long-side-to-short-side ratio for a pillar contour. Range: `1.0–10.0`; default: `1.6`. |
| **LAB contour area range** | LAB Pillarbox, LAB Variant | Minimum and maximum pillar contour area as fractions of the whole image. Defaults: `0.015–0.300` (1.5%–30%). |
| **LAB contour-to-box fill** | LAB Pillarbox, LAB Variant | Minimum fraction of the pillar's rotated rectangle that must be occupied by its contour. Range: `0.10–1.00`; default: `0.45`. |
| **HSV white Value threshold** | HSV Bezel | A pixel is considered white only when its HSV Value is greater than this cutoff. Range: `0–255`; default: `10`. |
| **HSV white Saturation threshold** | HSV Bezel | A pixel is considered white only when its HSV Saturation is below this cutoff. Range: `0–255`; default: `50`. |
| **HSV polygon approximation** | HSV Bezel | Polygon simplification tolerance as a fraction of the hull perimeter. Range: `0.005–0.500`; default: `0.020`. |
| **HSV hull fill ratio** | HSV Bezel | Minimum hull-to-rotated-rectangle area ratio for accepting a bezel contour. Range: `0.50–1.00`; default: `0.85`. |

### Other annotation modes

- **Manual**: click four points around the screen, then approve. Use **Reset
  points** to start over. The saved corners are ordered top-left, top-right,
  bottom-right, bottom-left.
- **Full Image / No Screen**: treats the entire image as the screen and saves
  its four outer corners.
