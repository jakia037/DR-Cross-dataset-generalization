# Cross-Dataset Generalization and Calibration of Transfer-Learned CNNs for Diabetic Retinopathy Grading

Deep learning project for five-grade diabetic retinopathy (DR) classification (No DR, Mild, Moderate, Severe, Proliferative DR). Models are trained on APTOS 2019 and evaluated internally and on the external MESSIDOR-2 dataset. The project focuses on cross-dataset generalisation, calibration, threshold transfer and domain shift.

**Authors:** Karima Akter Jakia, Choity Mollick, Razorshi Prozzol Talukdar (supervisor)
**Institution:** Department of CSE, North East University Bangladesh, Sylhet

## Contents
| Folder | What it contains |
|---|---|
| `proposal/` | Project proposal |
| `source_code/` | Training/evaluation notebook, evaluation script|
| `presentation/` | Presentation slides |
| `paper/` | IEEE paper (LaTeX source and PDF) |

## Datasets
- **APTOS 2019** (3,662 images): training and internal evaluation. Official source: [Kaggle APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection) (we used the pre-resized 224 × 224 Kaggle version).
- **MESSIDOR-2** (1,744 gradable images): external test only. Official source: [ADCIS MESSIDOR-2](https://www.adcis.net/en/third-party/messidor2/) (we used the 512 × 512 pre-resized Kaggle version). (registration needed for both).


## Pipeline
1. **Cleaning:** exact duplicates (MD5), near-duplicates (cosine similarity > 0.995 on 48 × 48 thumbnails), label-conflict removal → 3,488 images.
2. **Split:** 10% internal test (347), remaining 3,141 in 5 group-aware stratified folds (seed 42).
3. **Preprocessing:** P0 = retina crop + 224 × 224 bicubic; P1 = P0 + CLAHE (LAB L-channel).
4. **Models:** EfficientNetB0, DenseNet121, fusion (1,280 + 1,024 → 512), Ens-2 and Ens-3 (probability average).
5. **Training:** two-stage transfer learning (head, then fine-tuning with BatchNorm frozen); sparse categorical cross-entropy with class weights.
6. **Evaluation:** QWK, accuracy, balanced accuracy, macro-F1, referable-DR AUC, sensitivity/specificity, PR-AUC, ECE, Brier; bootstrap CIs; paired bootstrap, McNemar and DeLong tests.
7. **Calibration and thresholds:** temperature, class-prior offsets and thresholds fitted on APTOS out-of-fold predictions only, then applied unchanged.
8. **Explainability:** Grad-CAM (fold-4 DenseNet121), t-SNE and logistic-regression domain classifier.

## Key results
| Setting | DenseNet121 (P0) |
|---|---|
| APTOS 5-fold CV: QWK / accuracy | 0.880 ± 0.007 / 0.802 |
| APTOS internal test (n = 347): QWK / referable AUC | 0.914 / 0.986 |
| MESSIDOR-2 external (n = 1,744): QWK / referable AUC | 0.400 / 0.803 |
| Domain classifier AUC (DenseNet features / mean RGB) | 1.00 / 0.78 |

Performance dropped substantially on MESSIDOR-2 (QWK 0.40–0.49 across models), and calibration deteriorated (ECE 0.275). See the paper for details.

## How to reproduce
1. Download APTOS 2019 and MESSIDOR-2 (see above), and place them in the paths used in the notebook.
2. Open `source_code/<notebook>.ipynb` on Kaggle or Colab with a GPU.
3. Run the cells in order: cleaning → split → training (B0, DenseNet121, fusion, CLAHE variant) → predictions → evaluation (`final_eval.py`) → analysis (calibration, thresholds, Grad-CAM, t-SNE).

## Streamlit app
```bash
pip install -r source_code/requirements.txt
streamlit run source_code/app.py
```
The app loads `models/DR_densenet121_P0.weights.h5`. Upload a fundus image (JPG/PNG) to get the predicted grade, confidence, class probabilities and a Grad-CAM overlay.

> The model weights file (~ size) is available from: <Google Drive / Kaggle link>

## Limitations
- APTOS is stored at 224 × 224; MESSIDOR-2 only as a 512 × 512 pre-resized version.
- One training seed per fold; no repeated runs.
- Severe (17) and Proliferative DR (26) are few in the internal test set.
- Duplicate threshold chosen by visual inspection.
- Grad-CAM is qualitative and from one fold-specific model.
- Research prototype only. Not for clinical use.

## Requirements
Python 3.10+, TensorFlow 2.x, NumPy, pandas, scikit-learn, SciPy, OpenCV, Pillow, Matplotlib, Streamlit (see `source_code/requirements.txt`).

## License
Code: [MIT License](LICENSE). Datasets: their own licences (APTOS 2019 Kaggle rules, MESSIDOR-2 agreement).
