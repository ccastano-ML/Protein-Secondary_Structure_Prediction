# Protein Secondary Structure Prediction (Q3) with Deep Learning

A reproducible sequence-to-sequence deep learning pipeline built in TensorFlow/Keras to predict 3-state protein secondary structure (**Q3**: α-helix, β-sheet, coil) directly from primary amino acid sequences and normalized hydrophobicity, without Multiple Sequence Alignments (MSAs), PSSM evolutionary profiles, or pretrained protein language models.

## Problem & Labels

Secondary structure labels are derived from experimental 3D structures (X-ray crystallography / NMR) via DSSP and collapsed from 8 states (`Q8`) into 3 standard classes (`Q3`):

| Q3 Class | Symbol | DSSP 8-State Mapping |
| :--- | :---: | :--- |
| **Helix** | `H` | `H` (α-helix), `G` (3₁₀-helix), `I` (π-helix) |
| **Sheet** | `E` | `E` (β-strand), `B` (β-bridge) |
| **Coil** | `C` | `C` (coil), `T` (turn), `S` (bend) |

## Datasets

| File | Raw Seqs | Filtered Seqs | Length Range (Mean) | Raw Class Balance (`C` / `H` / `E`) | Source |
| :--- | ---: | ---: | :--- | :--- | :--- |
| `training_secondary_structure_train.csv` | 8,678 | 6,164 | 20 – 1,632 (256.0) | 42.6% / 36.0% / 21.4% | NetSurfP-2.0 / TAPE Q3 Train Split |
| `validation_secondary_structure_valid.csv` | 2,170 | 1,566 | 20 – 1,228 (256.7) | 42.2% / 37.2% / 20.6% | NetSurfP-2.0 / TAPE Q3 Validation Split |
| `CB513.csv` | 511 | 495 | 20 – 874 (281.8) | 43.8% / 34.0% / 22.2% | [Kaggle (CB513 Benchmark)](https://www.kaggle.com/datasets/tamzidhasan/protein-secondary-structure-casp12-cb513-ts115) |

### Data Hygiene & Leakage Prevention
* **Strict Held-Out Test Split:** `CB513.csv` is held out exclusively for final evaluation. Any exact sequences overlapping with `CB513` are removed from Train and Validation (`Train ∩ CB513 = 0`, `Val ∩ CB513 = 0`).
* **Standard Amino Acid Filtering:** All splits are filtered strictly to the 20 standard amino acids (`ACDEFGHIKLMNPQRSTVWY`), dropping sequences containing ambiguous residue tokens (`X`).
* **Encoding & Masking:** Index `0` is reserved strictly for `<PAD>` while standard amino acids map to `1–20`. Target labels use an explicit map (`{"C": 0, "E": 1, "H": 2}`). Inverse-frequency class weights computed strictly from the training split (`C: 0.496`, `E: 1.000`, `H: 0.596`) are applied to real residues, while all padded slots receive `sample_weight = 0.0` during training, validation, and evaluation.

## Model Architecture (`Protein_Q3_Conv1D_BiLSTM`)

A compact dual-input hybrid **Conv1D + BiLSTM** (**209,699 trainable parameters**, ~819 KB):

### Input Features
* **Amino acid identity:** Integer-indexed learned embeddings over the 20 standard amino acids (`Embedding(input_dim=21, output_dim=32)` with `0` reserved for `<PAD>`).
* **Hydrophobicity:** Normalized average hydrophobicity scale (`CIDH920105`) from the [AAindex Database](https://www.genome.jp/aaindex/), passed as a dedicated `float32` input tensor and concatenated directly with the amino acid embedding (`(None, 33)`).

### Network Layers & Training Setup
1. **Local Motif Extraction:** `Conv1D(filters=64, kernel_size=5, activation="relu", padding="same")` — symmetric 5-residue window (~1 α-helix turn).
2. **Bidirectional Context:** `Bidirectional(LSTM(units=128, return_sequences=True))` — captures upstream and downstream sequence context.
3. **Regularization & Classification:** `Dropout(0.3)` → `Dense(3, activation="softmax")`.
4. **Optimization:** `Adam(learning_rate=6e-4)`, `sparse_categorical_crossentropy`, `batch_size=32`, `EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)` (best checkpoint restored at Epoch 18).

## Verified Evaluation Results

All metrics are computed strictly on real, non-padded residues. On `CB513`, the official per-residue domain mask (`cb513_mask`) is applied so only valid benchmark positions are scored.

| Split | Sequences | Scored Real Residues | True Q3 Accuracy | Macro F1 | Weighted F1 |
| :--- | ---: | ---: | :---: | :---: | :---: |
| **Validation (TAPE / NetSurfP)** | 1,566 | 409,502 | **70.05%** | 0.692 | 0.704 |
| **Held-Out Test (`CB513` Official Mask)** | 495 | 81,378 | **68.41%** | 0.680 | 0.688 |

### Per-Class Breakdown (`CB513` Held-Out Test Set)

| Secondary Structure Class | Precision | Recall | F1-Score | Scored Residue Support |
| :--- | :---: | :---: | :---: | ---: |
| **Coil (`C`)** | 0.713 | 0.664 | **0.688** | 35,043 |
| **Beta-Sheet (`E`)** | 0.544 | 0.725 | **0.621** | 18,347 |
| **Alpha-Helix (`H`)** | 0.787 | 0.682 | **0.731** | 27,988 |

> **Benchmark Context:** ~68–70% single-sequence Q3 accuracy is consistent with sequence-only neural baselines trained without evolutionary features (MSA/PSSM) or pretrained protein language model embeddings (e.g., ESM-2, ProtT5), which typically push CB513 Q3 into the 80–87% range. Inverse-frequency weighting boosted minority-class β-sheet recall to 72.5% while trading off precision, reflecting the difficulty of capturing long-range β-strand pairings from single sequences alone.

## Evaluation Audit & Refactor (Completed)

An audit of the initial exploratory notebook (`Protein_Secondary__Structure_Prediction_with_LSTM.ipynb`) identified four silent bugs that inflated raw accuracy to ~94%. All four were fixed in this refactored pipeline:

1. **Unmasked Zero-Padding Inflation:** Previously, `LabelEncoder` mapped Coil (`C`) to `0` and `pad_sequences` padded ~80% of the tensor with `0`s without masking, causing unmasked `model.evaluate()` to report **94.2%** accuracy. Fixed by applying `sample_weight = 0.0` to all padded slots during training/validation and slicing strictly to real/masked residues at evaluation.
2. **Input ID Collision & Float Truncation:** Previously, `0` simultaneously represented Alanine (`A`), unknown `X`, and `<PAD>`, while `pad_sequences`'s default `dtype="int32"` truncated decimal hydrophobicity values to integers before feeding them into an `Embedding` layer. Fixed by reserving `0` for `<PAD>`, shifting amino acids to `1–20`, and feeding hydrophobicity through a separate `float32` input branch.
3. **Data Leakage & Unapplied Filter:** Removed `CB513` contamination from training/validation splits, fixed a variable-shadowing bug where the standard-amino-acid filter was never passed downstream, and applied the official `cb513_mask` at test time.
4. **Feature & Evaluation Cleanup:** Dropped an unverified heuristic hydrogen-bond feature, replaced alphabetical `LabelEncoder` with an explicit class map so confusion matrix `H`/`E` axes cannot swap, and consolidated the pipeline into a clean 6-cell reproducible notebook.

## Repository Structure

```text
.
├── data/
│   ├── CB513.csv
│   ├── training_secondary_structure_train.csv
│   └── validation_secondary_structure_valid.csv
├── models/
│   └── protein_q3_conv1d_bilstm.keras
├── protein_q3_conv1d_bilstm.ipynb
└── README.md
```

## Quick Start

Run `protein_q3_conv1d_bilstm.ipynb` in Google Colab (T4 GPU recommended; ~8 minutes for 20 epochs) with the three CSV files in the working directory, or load the saved model directly for inference:

```python
import tensorflow as tf

model = tf.keras.models.load_model("models/protein_q3_conv1d_bilstm.keras")
```

## Future Improvements

* Benchmark additional published AAindex physicochemical scales (e.g., Chou-Fasman α-helix and β-sheet propensities) alongside hydrophobicity.
* Extend evaluation to **Q8** (8-state DSSP) and **SOV** (Segment Overlap) metrics.
* Evaluate pretrained protein language model embeddings (e.g., **ESM-2** in PyTorch) as frozen or fine-tuned representations over the same splits.
* Enforce sequence-identity clustering (<30% homology via MMseqs2/CD-HIT) between training and test splits to guarantee strict structural generalization.
