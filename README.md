# TFRA-Net: Smartphone IMU-Based Early PD Screening

This repository provides the PyTorch implementation of **TFRA-Net** (*Time-Frequency Risk Aggregation Network*) for smartphone IMU-based early Parkinson's disease (PD) screening.

The method uses triaxial acceleration (TAA) and triaxial angular velocity (TAV) signals collected during smartphone walking tasks. TFRA-Net extracts complementary time and frequency features from non-stationary IMU signals and converts segment-level score into user-level screening results through max-based risk aggregation.

> This code is intended for research use in digital health and smartphone-based early PD screening. It is not a stand-alone clinical diagnostic network.

---

## Repository Structure

```text
.
├── main.py        # Data loading, preprocessing, training, evaluation, and saving results
├── model.py       # TFRA-Net model definition
└── README.md
```

---

## Model Overview

TFRA-Net contains the following main components:

1. **Feature Encoder Module**  
   Maps raw smartphone IMU signals into a higher-dimensional representation and enhances informative motion channels.

2. **Time Branch**  
   Uses temporal self-attention to capture local and long-range motion dependencies.

3. **Frequency Branch**  
   Uses Haar discrete wavelet transform (DWT) to extract multi-scale rhythm information and local perturbations.

4. **Time-Frequency Cross-Attention Block**  
   Enables bidirectional interaction between time-domain and frequency-domain representations.

5. **Multi-Level Feature Fusion**  
   Aggregates informative features from multiple feature levels.

6. **User-Level Risk Aggregation**  
   Converts segment-level scores into subject-level screening results using max-based aggregation.

---

## Requirements

The code was developed with the following environment:

```text
Python 3.8+
PyTorch 2.0+
CUDA 11.8+ or CUDA 12.x
NumPy
Pandas
Scikit-learn
tqdm
```

A typical installation command is:

```bash
pip install torch numpy pandas scikit-learn tqdm
```

For GPU acceleration, please install the PyTorch version compatible with your CUDA environment.

---

## Data Format

The input data should be saved as a `.pkl` file containing a 6-element tuple:

```python
(rotation_list, acc_list, ts_list, user_ids, labels, files_out)
```

Each acceleration and gyroscope sample should contain three axes. 
## Training and Evaluation

Run training with a fixed configuration:

```bash
python main.py \
  --pkl_path ./data/earlyPD_HC_outbound.pkl \
  --save_dir ./runs_outbound \
  --split_mode user \
  --sensor_mode both \
  --agg_mode max \
  --epochs 50 \
  --k_folds 5 \
  --batch_size 32 \
  --lr 1e-4 \
  --optimizer adam \
  --weight_decay 1e-5 \
  --max_frames 1600 \
  --no_resume
```

## Output Files

After training, the result directory may contain files such as:

```text
runs_outbound/
├── fold_metrics.csv
├── fold1_best.pt
├── fold1_best.json
├── fold2_best.pt
├── fold2_best.json
├── ...
└── summary_results.csv
```

Common output metrics include:

| Metric | Meaning |
|---|---|
| `AUC` | Area under the ROC curve |
| `FNR` | False negative rate |
| `SPE` | Specificity |
| `PPV` | Positive predictive value |
| `NPV` | Negative predictive value |
| `F1` | F1-score |
| `ACC` | Accuracy |
| `Sens` | Sensitivity / recall |

For early screening, FNR and sensitivity are important, but specificity, PPV, and NPV should also be considered to evaluate the false-positive burden.

---

## User-Level Aggregation

The model produces segment-level prediction scores. For user-level screening, the scores from all segments belonging to the same user are aggregated.

The recommended setting is:

```bash
--agg_mode max
```

Max aggregation preserves the strongest segment-level score and favors high-sensitivity first-stage screening. However, it may reduce specificity and increase false-positive predictions. Therefore, positive screening results should be interpreted as indications for further professional clinical assessment rather than as stand-alone diagnostic decisions.
