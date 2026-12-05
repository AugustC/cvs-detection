# Ground-truth Viewer

Run the viewer from the repository root:

```bash
uv run streamlit run tools/ground_truth_viewer/app.py
```

The app requires `DATABASE_URL` (from the environment or repository `.env`) and the existing DVC remote configuration. It fetches original frames from `s3_data/{s3_path}` on demand; downloaded originals are cached under `~/.cache/cvs-detection/ground_truth_viewer/`.

The warped images and masks must already exist under `data/ml_dataset`. The app filters patients/tasks by `cvs` or `no_cvs`, then lets you select an available frame. It displays the original image, the warped image when present, CVAT polygons over the original, the stored single-channel mask, and the mask over the warped image.

The mask files remain single-channel class-index PNGs. The main warped-image view overlays this stored filled mask, mapping each class index to its CVAT label color from the database. The **Polygon fill alpha** slider controls the overlay opacity (default `0.85`).
