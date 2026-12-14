# University training for 24 and 3 hours

Use notebooks/multihorizon/04_AIA_training.ipynb from this checkout. Install the packages in requirements-training.txt with CUDA-enabled PyTorch. Extract GrayBox_short_v2.zip into the repository so outputs/short_v2 contains 3h and 24h. Set images to the directory containing samples_npz. Set output to durable local storage. The ZIP contains case and checksum manifests only. Training_images_v2.txt lists 39,503 unique files relative to the bucket mirror (217,605,840,373 bytes). Keep their paths. Later inference needs additional images.

Run the notebook with RUN_FITS disabled first. This checks file sizes and runs a two-case CPU forward pass per horizon. Then enable RUN_FITS and rerun the final cell. One GPU process fits fresh models sequentially. A checkpointed run resumes from the same folder with identical settings. Preserve contract, normalisation, histories and all checkpoints. Seed completion still requires saved-model replay before inference.

On the Mac the original fit lists were scanned for MD5 before filtering. To rebuild in a clean workspace with the original data and inference metadata, run python -m scripts.pin_short_images IMAGE_ROOT and python -m scripts.short_aia. For the retained union, 35,049 images matched archived MD5 values. The other 4,454 received local reference digests only. The loader checks bytes and identity while reading. Historical delivery and source quality remain unverified.

The candidate cohort is retrospective. V2 purges known development windows whose outcome end plus 24 hours reaches the end of the assigned block. Unknown labels remain excluded. Future roles are descriptive and retain overlap at the 2026 boundary. Refit SHARP on the identical V2 split before fusion. Do not combine the original exploratory SHARP scores with these fits. Recheck event and region overlap before interpreting performance. GOES provides event labels only.

## Test scope

The full historical suite runs on the archive host with Python 3.11+ and CUDA hidden
(`CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests -v`). It requires
the original 72-hour preparation folders, predecessor snapshots and source mirrors
under `outputs/`. Each archived test class imports its own copy of the training
code. A shared import cache previously mixed different time budgets and checkpoint
contracts during discovery.

The school code archive excludes these private historical fixtures. For the
short-horizon workstation, run `python -m unittest discover -s tests -p test_archive_imports.py`
to check import isolation, then run the notebook preflight above on the actual data.
Neither check verifies GPU training or reproduces the historical 72-hour run.
