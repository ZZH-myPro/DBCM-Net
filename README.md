# Early Parkinson's Disease Detection Using Dual-Branch Cross-Modal Ensemble Network With Mobile Phone Tapping Records

## Abstract

Early Parkinson's disease (PD) detection is challenging because conventional diagnosis depends on clinical assessment and may not be feasible for frequent monitoring. Mobile phones equipped with intelligent systems and multiple sensors make early PD detection possible. Finger tapping records recorded by a smartphone can serve as a low-cost and easily accessible mobile digital biomarker using only ordinary sensors, where accelerometer data record tapping-associated phone motion and coordinate data reflect spatial fine-motor control. However, tapping data collected via mobile devices are affected by significant inter-subject variability and multi-scale signal variations, and the two types of data differ in sampling characteristics, rendering robust cross-modal learning non-trivial. To address these mobile sensing challenges, we propose DBCM-Net, a dual-branch cross-modal ensemble network for smartphone-based tapping data. DBCM-Net learns multi-scale features and enhances channel-wise relationships to capture discriminative tapping-related patterns across different scales. It further aligns with and exchanges complementary information between acceleration and coordinate modalities via bidirectional cross-attention, and improves decision-making robustness through result-level ensemble fusion. Experiments conducted on the mPower dataset demonstrate the effectiveness of DBCM-Net for early PD detection. These findings support the potential use of tapping data as a mobile digital biomarker for non-invasive screening.

**Keywords:** Parkinson's disease, mobile phone, tapping records, multi-scale feature, result-level ensemble.

## Environment

- Python 3.8 or later
- PyTorch 2.x (CPU or CUDA)
- NumPy 1.x
- scikit-learn 1.1.3 or later
- tqdm

## Search-space example

CIMF in both modality branches and bidirectional cross-modal attention are built into the architecture. They have no configuration fields or command-line switches.

The following Bash example specifies the input file, runtime settings, and hyperparameter search space. Replace `data.pkl` with your data path. The input must contain paired ACC3D/COO2D recordings, labels, and participant identifiers; `embedded` uses identifiers stored in the input file.

```bash
settings=(
  --data_pickle data.pkl
  --subject_ids_file embedded --id_column subject_id
  --subject_aggregation mean
  --kfold 5 --epochs 70 --validation_fraction 0.2
  --early_stopping_patience 10 --early_stopping_min_delta 0.0001
  --min_lr 0.000001 --lr 0.001 --batch_size 32
  --optimizer adamw --weight_decay 0.001
  --acc_seq_len 1800 --loc_seq_len 260
  --modality both --ensemble combined
  --aug --balanced_sampling
  --aug_p_time 0.5 --aug_p_rotation 0.5 --aug_p_shift 0.3 --aug_shift_max 0.3
  --threshold auto --seed 42
  --num_workers 0 --device auto --torch_threads 0
  --reject_short_acc --progress
)

python grid_search.py "${settings[@]}" --output_root runs/grid \
  --grid_lrs 0.001,0.0001 --grid_bszs 16,32 \
  --grid_opts adamw --grid_wds 0.001 --grid_max_runs 0
```

Grid values replace the corresponding single-configuration settings. `--grid_max_runs 0` evaluates the full search space. Each outer fold selects its configuration and automatic threshold using its own internal validation subset, then evaluates the held-out test participants.
