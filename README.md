# Protein Secondary Structure Prediction (Q3) with Deep Learning

Sequence-to-sequence deep learning models built in TensorFlow/Keras to predict 3-state protein secondary structure (**Q3**: α-helix, β-sheet, coil) directly from primary amino acid sequences without Multiple Sequence Alignments (MSAs) or PSSM evolutionary profiles.

## Problem & Labels

Secondary structure labels are derived from experimental 3D structures (X-ray crystallography / NMR) via DSSP and collapsed from 8 states (`Q8`) into 3 standard classes (`Q3`):

| Q3 Class | Symbol | DSSP 8-State Mapping |
| :--- | :---: | :--- |
| **Helix** | `H` | `H` (α-helix), `G` (3₁₀-helix), `I` (π-helix) |
| **Sheet** | `E` | `E` (β-strand), `B` (β-bridge) |
| **Coil** | `C` | `C` (coil), `T` (turn), `S` (bend) |

## Datasets

| File | Sequences | Length Range (Mean) | Residue Class Balance (`C` / `H` / `E`) | Source |
| :--- | ---: | :--- | :--- | :--- |
| `CB513.csv` | 511 | 20 – 874 (281.8) | 43.8% / 34.0% / 22.2% | [Kaggle (CB513 Benchmark)](https://www.kaggle.com/datasets/tamzidhasan/protein-secondary-structure-casp12-cb513-ts115) |
| `training_secondary_structure_train.csv` | 8,678 | 20 – 1,632 (256.0) | 42.6% / 36.0% / 21.4% | NetSurfP-2.0 / TAPE Q3 Train Split |
| `validation_secondary_structure_valid.csv` | 2,170 | 20 – 1,228 (256.7) | 42.2% / 37.2% / 20.6% | NetSurfP-2.0 / TAPE Q3 Validation Split |

> **Preprocessing:** Sequences containing ambiguous residue tokens (`X`) are filtered during modeling, and inverse-frequency class weights are applied via per-position sample weighting to address class imbalance (particularly for β-sheets, which make up ~21–22% of residues).

## Architecture & Iterative Exploration

Starting from a sequence-composition Logistic Regression baseline, the notebook explores several deep sequence-to-sequence architectures in TensorFlow/Keras (`Adam` optimizer, `sparse_categorical_crossentropy`, `EarlyStopping` on validation loss):

1. **Stacked LSTM (`CB513`):** Amino acid embedding (`dim=64`) → 2× LSTM (`64` units) → Dense (`3`).
2. **Bidirectional LSTM (`CB513`):** Added bidirectional context (`128` units/direction), dropout (`0.2`), and inverse-frequency sample weighting.
3. **Hybrid Conv1D + BiLSTM (`CB513`):** Added a `Conv1D` layer (`kernel_size=2`, `padding='same'`) before the BiLSTM to capture local motif patterns alongside longer-range sequential dependencies, plus `softmax` output and tuned learning rate (`0.0005`).
4. **Attention & Transformer Experiments (`CB513`):** Tested sinusoidal positional encodings + `MultiHeadAttention` (`4` and `16` heads) stacked on BiLSTM, as well as a custom 2-layer **Transformer Encoder** (`MultiHeadAttention`, residual connections, `LayerNormalization`, and point-wise FFN). On the smaller `CB513` split alone, the hybrid `Conv1D + BiLSTM` outperformed the higher-capacity attention models due to limited sample size.
5. **Expanded-Data Hybrid Conv1D + BiLSTM (Final Model):** Scaled the `Conv1D` (`64` filters) + `BiLSTM` (`128` units/direction) architecture (~208K trainable parameters) to the combined dataset (`CB513` + `training_secondary_structure_train.csv`, 9,175 sequences total; 80/10/10 train/val/test split) and evaluated on the separate `validation_secondary_structure_valid.csv` set.

### Engineered Features Explored
* **Amino acid identity:** Integer-indexed embeddings over the 20 standard amino acids.
* **Hydrophobicity:** Normalized average hydrophobicity scale (`CIDH920105`) from the [AAindex Database](https://www.genome.jp/aaindex/).
* **Local hydrogen-bond propensity heuristic:** Sequence-distance scoring over helix- and sheet-associated neighboring residues.

## Evaluation Results (Final Conv1D + BiLSTM)

Because non-padded classes (`E` and `H`) are unaffected by zero-padding, their per-class classification metrics provide the cleanest measure of real-residue learning on the held-out test split (918 sequences, 238,445 real amino acid residues):

| Secondary Structure Class | Precision | Recall | F1-Score | True Residue Support |
| :--- | :---: | :---: | :---: | ---: |
| **Beta-Sheet (`E`)** | 0.62 | 0.63 | **0.62** | 51,336 |
| **Alpha-Helix (`H`)** | 0.70 | 0.79 | **0.74** | 84,946 |
| **Estimated Non-Padded Q3 (Held-Out Test)** | — | — | **~69.5%** | 238,445 |
| **Estimated Non-Padded Q3 (External Validation, 1,566 seqs)** | — | — | **~69.9%** | 409,502 |

> **Benchmark Context:** ~69–70% single-sequence Q3 accuracy is consistent with sequence-only neural baselines trained without evolutionary features (MSA/PSSM) or pretrained protein language model embeddings (e.g., ESM-2, ProtT5), which typically push CB513 Q3 into the 80–87% range.

## Evaluation Audit & Known Limitations (In Progress)

A post-hoc audit of the initial exploratory notebook (`Protein_Secondary__Structure_Prediction_with_LSTM.ipynb`) identified three implementation bugs that are queued for cleanup in the next refactor:

1. **Unmasked Zero-Padding Inflation:** `tf.keras.preprocessing.sequence.pad_sequences` pads variable-length proteins with `0`, which collided with `LabelEncoder`'s mapping of Coil (`C` → `0`) and Alanine (`A` → `0`). Because ~79–81% of padded tensor positions in the expanded splits are trailing zeros, Keras's raw unmasked `model.evaluate()` accuracy printed **94.2%** (test) and **93.6%** (validation) instead of the true ~69.5–70% real-residue Q3 score. *Planned fix:* Shift amino acid tokens to `1–20`, reserve `0` strictly for `<PAD>`, and apply a binary residue mask (`sample_weight = 0` on padded positions) during both training and evaluation.
2. **Float Truncation in `pad_sequences`:** `pad_sequences` defaults to `dtype='int32'`, which truncated continuous float hydrophobicity and hydrogen-bond features before feeding them into an `Embedding` layer. *Planned fix:* Pad continuous features as `float32` and concatenate them directly after the amino acid embedding layer.
3. **Confusion Matrix Label Order:** `LabelEncoder` encodes classes alphabetically (`0: C, 1: E, 2: H`), whereas the notebook's seaborn heatmap tick labels were ordered `['C', 'H', 'E']`. The classification report values reported above follow the true `LabelEncoder` indices (`1 = E`, `2 = H`).

## Future Improvements

* Complete the masked-loss / `float32` feature refactor and report exact masked Q3, Q8, and SOV (Segment Overlap) metrics.
* Evaluate pretrained protein language model embeddings (e.g., **ESM-2** in PyTorch) as frozen or fine-tuned representations over the same train/validation/test splits.
* Enforce sequence-identity clustering (e.g., <30% homology via MMseqs2/CD-HIT) between training and test splits to guarantee strict structural generalization.
