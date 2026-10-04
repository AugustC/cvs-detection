When new data is on CVAT, run the following command to download the data:

```bash
uv run python -m scripts.run_sync # download data from CVAT and update DB

dvc update data.dvc # update data.dvc with file from remote
dvc pull # pull data from remote storage to s3_data dir
dvc exp run # perform resize and normalization of images and save to s3_data dir
```

Then you can run the training script:

```bash
uv run python -m scripts.train
```
