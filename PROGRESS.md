# Progress Log

## 15-09-2026 — Environment setup
- Created GitHub repo, folder structure
- Downloaded APTOS-2019 via Kaggle API
- Sanity-check for data loading

## 16-09-2026 — EDA
- Checked data integrity (no duplicates, no missing values)
- Class distribution: severe imbalance, classes 0/2 dominant
- Image sizes vary → need padding + resize
- Two visually distinct image types (color balance) → possible camera/source difference
- ~~TODO (next): verify whether image type correlates with diagnosis class before preprocessing~~ → done (21-09-2026)

## 21-09-2026 — Color bias check
- Verified "cool" vs "warm" image correlation with diagnosis using HSV saturation
- Confirmed: class 0 has the highest proportion of cool images — risk of shortcut learning
- Requirement for preprocessing: aggressive color normalization

## 24-09-2026 — Preprocessing pipeline
- Implemented: crop black borders → stretch resize → Ben Graham color processing → circular boundary mask
- Chose stretch over aspect-ratio-preserving resize for clean boundary masking

## 29-09-2026 — Dataset & stratified split
- Implemented stratified 70/15/15 train/val/test split (`03_dataset_split.ipynb`)
- Saved split CSVs to `data/processed/aptos2019/splits/` for reproducibility
- Implemented DiabeticRetinopathyDataset (`src/data/dataset.py`): loads image via
  preprocess_pipeline, applies transform, returns {image, label}
- Sanity-checked: dataset[0] returns correct tensor shape (3, 384, 384) and dtype (float32)
- ~~TODO (next): implement augmentation transforms for train split (currently identical
  to val/test — only ToTensor + Normalize)~~ → done (05-10-2026)

## 05-10-2026 — Augmentation pipeline & DataLoader
- Implemented augmentation for train split: horizontal/vertical flip, rotation, color jitter
- Verified vertical flip validity for fundus images via literature (see `04_augmentation.ipynb`)
- Implemented get_dataloader() with random shuffling for train only
- Sanity-checked: batch shape [8, 3, 384, 384], correct dtypes, visual grid confirms
  augmentation variety without introducing new artifacts

## 12-10-2026 — Kaggle environment & config
- No local GPU -> Training setup in Kaggle notebook
- Added src/config.py: environment-aware paths (local vs Kaggle)
- Verified execution of `src/data/dataset.py` on Kaggle: batch shape [8, 3, 384, 384], correct dtypes and labels
- Bottleneck: On-the-fly preprocessing caused data loading delays (~2.25s/batch with num_workers=0, 
  ~0.97s with num_workers=4, batch_size=32), leaving the GPU idle
- Added src/data/cache_preprocessed.py (resumable, atomic writes, integrity check against pipeline output)
- Updated Dataset to read from cache when preprocessed_dir is provided, falling back to on-the-fly 
  processing for inference
- Cache effectiveness (batch_size=32): Improved from 2.25s to 0.15s/batch for num_workers=0 (~15x speedup), 
  and from 0.97s to 0.09s/batch for num_workers=4 (~11x speedup)

## 19-10-2026 — Baseline model & first full training
- Removed duplicated `split` argument from `get_dataloader()`, it is now stored only in the Dataset
- Added `requirements.txt`; added `*.pt` / `*.pth` to `.gitignore`
- Chose CrossEntropy Loss + pretrained `efficientnet_lite0` (timm) as baseline for simplicity
- Sanity check (`05_baseline_sanity_check.ipynb`, CPU, 200 train / 50 val, 3 epochs): train loss decreases, pipeline works end to end
- Full run on Kaggle GPU (`06_baseline_training.ipynb`): AdamW lr=1e-4, batch size 32, 10 epochs
- Result: best val QWK 0.8407 (epoch 9); epochs 4-10 stay within 0.79-0.84
- Best model weights (`best_efficientnet_lite0.pth`) are saved in Kaggle Output
- ~~TODO (next): confusion matrix on val to see error types~~ → done (27-10-2026)

## 27-10-2026 — Model selection in Colab & final test evaluation
- All experiments in Google Colab; earlier Kaggle runs (`efficientnet_lite0`) are superseded, notebooks 05/06 removed (see git history)
- All runs and plots: `05_modeling_experiments.ipynb`
- Chose `efficientnet_b0`: top backbones are on the same level (val QWK ~0.85), but b0 is 2-6x faster
- Regression is weaker alone but complementary → final model: ensemble of CE and regression (val QWK 0.892, optimistic)
- Test (run once): CE 0.847, ensemble 0.884 → ensemble accepted as the final model
- ~~TODO (next): test confusion matrix + bootstrap CI~~ → done (29-10-2026)

## 29-10-2026 — Test analysis & Inference pipeline
- Test confusion matrices + paired bootstrap (`05_modeling_experiments.ipynb`)
- Added `src/inference.py`: `InferencePipeline` (CE expected value + regression, w=0.65, thresholds tuned on val)
- Weights are expected in `models/` (`effnetb0_reg.pth`, `effnetb0_clf.pth`), not in git
- ~~TODO (next): verify that the pipeline reproduces test QWK 0.884; Grad-CAM~~ → done (04-11-2026)

## 04-11-2026 — Check of the inference pipeline & Grad-CAM
- Added `src/evaluate.py`: runs `InferencePipeline` on every test image and reproduces test QWK 0.884
- Removed the demo block from `src/inference.py`
- Added `06_gradcam_visualization.ipynb`: Grad-CAM for classifier and regressor, one test image per class

## 08-11-2026 — Grad-CAM module
- Added `src/explain.py`: Grad-CAM for classifier and regressor

## 10-11-2026 — API
- Added `src/api.py`: FastAPI service and `/predict` endpoint
- Refactored monolithic `src/api.py` into a modular `src/api/` package (`main.py`, `routes.py`, `schemas.py`)

## 11-11-2026 — API
- Refactored API architecture (`main.py`, `routes.py`) to use lifespan and app.state to fix circular import
- Fixed event loop blocking during inference in `/predict` endpoint with asyncio.to_thread (`routes.py`)
- `/predict` input validation: 10 MB size limit, image verification, unexpected errors are logged on the server and returned as a 500 error without internal details
- Added `/health` endpoint
- ~~TODO (next): Grad-CAM explanation endpoints~~ → done (17-11-2026)

## 17-11-2026 — API
- Refactored image validation into a shared async context manager (`validate_and_save_upload`)
- Implemented `encode_array` utility to serialize NumPy arrays (CAMs) into base64 format
- Added `/explain`: prediction + preprocessed image and two Grad-CAM maps in one response
- Centralized global exception handling in `src/api/main.py` (`global_exception_handler`)
- ~~TODO (next): lock around model access (Grad-CAM hooks)~~ → done (20-11-2026)

## 20-11-2026 — API
- `/predict` and `/explain` share an `asyncio.Lock` (Grad-CAM hooks on shared models are unsafe under concurrent requests)
- Added API tests (`tests/test_api.py`): health, validation (400/413/500), lock invariant, lock released after errors
- ~~TODO (next): Docker, README~~ → done (27-11-2026)

## 27-11-2026 — Docker & Deployment
- Hosted model weights (`effnetb0_clf.pth`, `effnetb0_reg.pth`) on Hugging Face
- Containerized FastAPI service (`Dockerfile`, `compose.yaml`, `.dockerignore`) with external `./models` volume mount
- Published `:latest` and `:with-weights` images to Docker Hub
- Completed `README.md` with project overview and deployment instructions

## 17-12-2026 — Refactoring training, evaluation, and postprocessing
- Moved `train`, `evaluate`, `predict_raw`, and `postprocessing` utilities (`ThresholdOptimizer`, `ensemble_score`, `logits_to_probs_and_preds`) into `src/models/`.
- Moved model constants to `config.py`, and moved `src/evaluate.py` to `scripts/evaluate_ensemble.py`.
- Consolidated the ensemble formula (previously duplicated across four notebook cells and `predict_single`) into `ensemble_score`.
- API response schema: removed `class_score` from `PredictionDetails`
- QWK on test reproduced: 0.884.
