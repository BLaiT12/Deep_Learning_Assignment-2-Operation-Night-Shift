# Operation Night Shift — Deep Learning in Cybersecurity (Assignment 2)

> **Astana IT University · Deep Learning in Cybersecurity (DLC), Weeks 3–4**
> Two leakage-free deep learning detectors for a university SOC: a **character-level CNN** for phishing URLs and a **packed LSTM** for anomalous HDFS log sequences — packaged into a single live CLI scoring tool (`predict.py`).

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.16.0-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.0-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Seed](https://img.shields.io/badge/SEED-42-2E7D32)](#reproducibility)

---

## Team & Contributions

| Team Member | Contribution | Commit |
| :--- | :--- | :---: |
| **Yestay Arnuruly** | **Part 1:** Phishing URL Detection (`part1_phishing.ipynb`, `src/night_shift.py`, `models/part1/`, `results/part1/`, `screenshots/part1/`, `requirements.txt`) and preparation of the project report (`REPORT123.pdf`) | `348c7b6`, `d904e21` |
| **Abylay Tabayev** | **Part 2:** HDFS Log Anomaly Detection (`part2_logs.ipynb`, `models/part2/`, `results/part2/`, `screenshots/part2/`) and **Part 3:** Prediction Tool and Handover (`predict.py`, `part3_handover.ipynb`, `results/part3/`, `screenshots/part3/`) | `5f8fb3c` |

---

## Key Results at a Glance

| Part | Detector | Split / Subset | Val Thr | Test PR-AUC | Test F1 | Test FPR | Key Takeaway |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Part 1** | TF-IDF Char n-gram (3–5) + LogReg | Unseen domains (`35,302`) | `0.0900` | `0.9987` | `0.9963` | `0.0013` | Drops to `0.9467` val PR-AUC when URLs are normalized |
| **Part 1** | **Character-level CNN** (`22,881` params) | Unseen domains (`35,302`) | `0.5580` | **`0.9988`** | **`0.9977`** | **`0.0001`** | Strong on PhiUSIIL, but **10/10 fooled** by red-team shortcut test |
| **Part 2** | Count Vectorizer + LogReg | All test (`22,500`) / Unseen (`853`) | `0.25` | `0.9693` / `0.9161` | `0.9843` / `0.9456` | `0.0010` / `0.0276` | Ignores event order |
| **Part 2** | **Packed LSTM** (`21,537` params, `L=28`) | All test (`22,500`) / Unseen (`853`) | `0.71` | **`0.9937`** / **`0.9741`** | **`0.9878`** / **`0.9509`** | **`0.0003`** / **`0.0087`** | **+0.0580 PR-AUC** & **3.2× lower FPR** on unseen sequences; order test **`-95.19%`** |
| **Part 3** | **`predict.py` Handover Tool** | Red-team URLs (`10`) & HDFS test sample (`20`) | Saved | — | — | — | Reproduces Part 1 CNN to `4.06e-07`; handles all 3 HDFS event formats |

**Label convention everywhere:** `1 = phishing / anomaly`, `0 = legitimate / normal`.  
**Evaluation policy:** All hyperparameters, epochs, and F1-optimal thresholds are chosen on **validation**; each **test** split is evaluated **once**.

---

## Repository Structure

```text
├── README.md                                  # Full project overview, results, screenshots & conclusions
├── requirements.txt                           # Pinned Python package versions
├── predict.py                                 # Standalone CLI scorer for URLs (Part 1 CNN) and HDFS logs (Part 2 LSTM)
├── notebooks/
│   ├── part1_phishing.ipynb                   # Part 1: PhiUSIIL EDA, domain split, TF-IDF, UrlCNN, red-team test
│   ├── part2_logs.ipynb                       # Part 2: HDFS 150k sample, block split, baseline, packed LSTM, order test, 3 blocks
│   └── part3_handover.ipynb                   # Part 3: predict.py verification, format check, forecast table, CISO brief
├── models/
│   ├── part1/                                 # url_cnn.pt (94 KB), cnn_config.json, url_vocab.json, thresholds.json
│   └── part2/                                 # hdfs_lstm.pt (90 KB), hdfs_count_baseline.joblib, part2_metrics.json
├── src/
│   └── night_shift.py                         # Shared Part 1 helper module
├── results/
│   ├── part1/                                 # Metrics, split check, shortcut analysis, errors, red-team scores
│   ├── part2/                                 # part2_metrics.json
│   └── part3/                                 # redteam_urls/scored.csv, hdfs_test_sample_20/scored.csv, part3_forecast.csv
└── screenshots/
    ├── part1/                                 # Executed cell screenshots for Part 1 (1.1–1.4)
    ├── part2/                                 # Executed cell screenshots for Part 2 (2.1–2.4)
    └── part3/                                 # Executed cell screenshots for Part 3 (3.1–3.2)
```

> **Note:** Raw datasets (`PhiUSIIL_Phishing_URL_Dataset.csv` and Loghub `HDFS_v1/preprocessed/`) and large TF-IDF `.joblib` caches are excluded from the repository to keep it lightweight. All model checkpoints needed by `predict.py` are included directly in `models/`.

---

## Part 1 — The Phishing Wave (Character-Level CNN)

**Dataset:** PhiUSIIL Phishing URL Dataset (`235,795` URLs, `220,086` unique domains; labels inverted so `1 = phishing`, `0 = legitimate`: `100,945` phishing / `42.81%`, `134,850` legitimate / `57.19%`).

### 1.1–1.2 Class Comparison, Shortcut & Domain Split
| Class | Count | Mean Length | Median Length | Starts with `https://` | Contains `www.` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Phishing (`1`)** | `100,945` | `46.24` | `34.0` | `48.74%` | `41.45%` |
| **Legitimate (`0`)** | `134,850` | `27.23` | `27.0` | **`100.00%`** | **`100.00%`** |

- **Shortcut found:** In PhiUSIIL, **100% of legitimate URLs** start with `https://` and contain `www.` (raw ROC-AUC separation strength `0.7927` for `www.`, `0.7563` for `https://`). Removing scheme, `www.`, and trailing `/` drops TF-IDF validation PR-AUC from **`0.9991` to `0.9467`** (`-0.0524`), confirming heavy reliance on surface URL formatting rather than phishing intent.
- **Leakage-free split:** `GroupShuffleSplit` by `Domain` (`70/15/15`, seed `42`): Train `164,994` (`153,372` domains), Val `35,499` (`32,865`), Test `35,302` (`32,866`) with **`0` shared domains** across splits.

### 1.3 Character-Level CNN (`UrlCNN`)
- **Architecture:** `Embedding(67, 32) → Conv1d(k=5, 128 filters) → ReLU → masked global max pooling → Dropout(0.3) → Linear(128, 1)` (`22,881` trainable parameters, `max_length = 73` from 95th percentile).
- **Test Confusion Matrix (`N = 35,302`, thr = `0.5580`):** `TN = 20,339`, `FP = 3`, `FN = 67`, `TP = 14,893` (PR-AUC **`0.9988`**, F1 **`0.9977`**, Precision **`0.9998`**, Recall **`0.9955`**, FPR **`0.000147`**).

### 1.4 Offline Red-Team Attack (10 Synthetic `.test`/`.example` URLs)
- **5/5 phishing evasions** fooled the CNN (scores `0.0222–0.0932`, all `< 0.5580`) by preserving `https://www.` with short hostnames and query-parameter mutations (`?redirect=login`, `?section=secure`, etc.).
- **5/5 legitimate false alarms** fooled the CNN (scores `0.9998–1.0000`, all `≥ 0.5580`) simply by using ordinary paths, nested subdomains, encoded parameters, or internationalized names.
- All URLs were treated strictly as strings offline — never opened, visited, or resolved.

<details>
<summary><b>📸 View Part 1 Screenshots</b></summary>

#### 1.1 Class Comparison & URL Length Histogram
![Part 1.1 Class Comparison](screenshots/part1/01_task_1_1_class_comparison.png)
![Part 1.1 Length Histogram](screenshots/part1/01_task_1_1_length_histogram.png)

#### 1.2 Zero Domain Overlap & TF-IDF Format Check
![Part 1.2 Domain Overlap](screenshots/part1/02_task_1_2_domain_overlap.png)
![Part 1.2 TF-IDF Format Check](screenshots/part1/03_task_1_2_tfidf_format_check.png)

#### 1.3 CNN Architecture, Training, Learning Curves, Test & Errors
![Part 1.3 CNN Architecture](screenshots/part1/04_task_1_3_cnn_architecture.png)
![Part 1.3 CNN Training Loop](screenshots/part1/05_task_1_3_cnn_training_loop.png)
![Part 1.3 CNN Learning Curves](screenshots/part1/06_task_1_3_cnn_learning_curves.png)
![Part 1.3 CNN Test and Confusion](screenshots/part1/07_task_1_3_cnn_test_and_confusion.png)
![Part 1.3 CNN Test Errors](screenshots/part1/08_task_1_3_cnn_test_errors.png)

#### 1.4 Red-Team Evaluation
![Part 1.4 Benign Red Team](screenshots/part1/09_task_1_4_benign_red_team.png)
![Part 1.4 Red Team Verification](screenshots/part1/19_task_1_4_imported_redteam_verification.png)

</details>

---

## Part 2 — The Silent Cluster (Packed LSTM for HDFS Logs)

**Dataset:** Loghub `HDFS_v1` (`575,061` blocks, `0` duplicate `BlockId`s). Per assignment spec, a **stratified sample of `150,000` blocks** (`seed = 42`) is used: `145,608` Normal (`0`), `4,392` Anomaly (`1`, **`2.9280%`**).

### 2.1 Statistics & Leakage-Free Block Split
- **Sequence lengths:** Median `19.0`, **95th percentile `L = 28`**, Max `298` (`6,196` blocks / `4.13%` exceed `L = 28`). Distinct event IDs: `29`.
- **70/15/15 stratified block split (`seed = 42`):** Train `105,000` / Val `22,500` / Test `22,500` with **`0` overlapping `BlockId`s**.
- **Seen vs unseen exact sequences in test:**
  - **Seen:** `21,647` blocks (`96.21%`) — `494` anomalies (`2.28%`)
  - **Unseen:** `853` blocks (`3.79%`) — `165` anomalies (`19.34%`)

### 2.2–2.3 Model Comparison (Single Final Test Evaluation)
- **LSTM Architecture:** `Embedding(30, 16, padding_idx=0) → LSTM(16, 64, batch_first=True)` with `pack_padded_sequence` → `last hidden state → Linear(64, 1)` (**`21,537` trainable parameters**, train-only vocab with `PAD=0`, `UNK=1`; 1 rare event absent from train maps to `UNK`).
- **Training:** `BCEWithLogitsLoss(pos_weight = 33.16)`, Adam (`lr = 1e-3`), batch size `256`, `max_epochs = 10`, early stopping on val PR-AUC (`patience = 2`), best epoch `10` (val PR-AUC **`0.9842`**).

| Model | Subset | Blocks | Thr (val) | PR-AUC | F1 | Precision | Recall | FPR |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Count LogReg | All test | `22,500` | `0.25` | `0.9693` | `0.9843` | `0.9691` | `1.0000` | `0.0010` |
| Count LogReg | Seen sequences | `21,647` | `0.25` | `0.9923` | `0.9980` | `0.9960` | `1.0000` | `0.0001` |
| Count LogReg | **Unseen sequences** | `853` | `0.25` | `0.9161` | `0.9456` | `0.8967` | `1.0000` | `0.0276` |
| **LSTM (packed)** | All test | `22,500` | `0.71` | **`0.9937`** | **`0.9878`** | **`0.9908`** | `0.9848` | **`0.0003`** |
| **LSTM (packed)** | Seen sequences | `21,647` | `0.71` | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`1.0000`** | **`0.0000`** |
| **LSTM (packed)** | **Unseen sequences** | `853` | `0.71` | **`0.9741`** | **`0.9509`** | **`0.9627`** | `0.9394` | **`0.0087`** |

- **Confusion Matrices (All test):** Count LogReg `TN=21,820, FP=21, FN=0, TP=659` · **LSTM `TN=21,835, FP=6, FN=10, TP=649`**.
- **Order Test (exact counts preserved inside `seq[:28]`, verified with `assert Counter(orig) == Counter(shuf)`):**
  - Original PR-AUC **`0.9937`** → Shuffled PR-AUC **`0.0478`** (**`-0.9459`**, **`-95.19%`**), F1 **`0.9878 → 0.0754`**.

### 2.4 Three Explained Blocks & Key Failure Discovery
1. **Detected Anomaly #1 — `blk_8555422981586118838`** (score `1.0000`, seen, len `21`): Two `E20` errors (*"BlockInfo not found in volumeMap"*) at positions 19–20 during deletion inside `seq[:28]`.
2. **Detected Anomaly #2 — `blk_3437027121216803293`** (score `1.0000`, **unseen**, len `21`): Orphan-block error `E28` (*"addStoredBlock ... But it does not belong to any file"*) at position 19 inside `seq[:28]`.
3. **Missed Anomaly — `blk_6679918649714812632`** (score `0.3824`, **unseen**, len `32`, **truncated at `L=28`**): Contains the exact same `E28` error, but at **position 30** — cut off by truncation! Remarkably, **all 10/10 false negatives** in the entire test set are unseen sequences longer than 28 whose `E28`/`E20` error occurred after position 28.

### Part 2 Screenshots

**2.1 Statistics & Seen/Unseen Counts**
![Part 2.1 Stats and Seen/Unseen](screenshots/part2/2.1_stats_seen_unseen.png)

**2.3 Model Class with `pack_padded_sequence`**
![Part 2.3 Model Class with Packing](screenshots/part2/2.3_model_packing.png)

**2.3 Learning Curves**
![Part 2.3 Learning Curves](screenshots/part2/2.3_learning_curves.png)

**2.3 Test Table (Baseline vs LSTM on All / Seen / Unseen)**
![Part 2.3 Test Table](screenshots/part2/2.3_test_table.png)

**2.3 Order Test**
![Part 2.3 Order Test](screenshots/part2/2.3_order_test.png)

**2.4 Three Explained Blocks**
![Part 2.4 Explained Blocks](screenshots/part2/2.4_explained_blocks.png)

---

## Part 3 — The Handover (`predict.py`, Forecast & CISO Brief)

### 3.1 CLI Scoring Tool (`predict.py`)
- Automatically detects `url` (loads **Part 1 `UrlCNN`**, thr `0.558030`) or `events` (loads **Part 2 `HDFSLSTM`**, thr `0.710000`, `L=28`).
- Appends `score` (`0..1`) and `alert` (`0`/`1`) while preserving all original CSV columns.
- Accepts **all common HDFS notations** identically: `E5 E22 E7`, `[E5,E22,E7]`, and `['E5', 'E22', 'E7']` (all yield `0.999819`).
- Reproduces Part 1's reference red-team scores within **`4.06e-07`**.

### 3.2 Forecast per 10,000 Inputs
| Detector / Traffic | Test PR-AUC | Alerts / 10k inputs | False alarms / 10k neg | Test (TP/FP/FN/TN) |
| :--- | :---: | :---: | :---: | :---: |
| URL CNN — Unseen domains (`42.38%` phish) | `0.9988` | `4,219.6` | `1.5`* | `14893 / 3 / 67 / 20339` |
| HDFS LSTM — All test mix (`2.93%` anomaly) | `0.9937` | `291.1` | `2.7` | `649 / 6 / 10 / 21835` |
| HDFS LSTM — Unseen sequences (`19.34%` anomaly) | `0.9741` | `1,887.5` | `87.2` | `155 / 6 / 10 / 682` |

*\*Real enterprise email traffic will produce far more false alarms due to PhiUSIIL's `www.`/`https://` shortcut confirmed in Part 1.4.*

### CISO Brief (`135` words)
> Deploy the HDFS LSTM log detector in shadow/alerting mode immediately: on our held-out test split it reached PR-AUC 0.9937 overall (0.9741 on unseen sequences) with only ~3 false alarms per 10,000 blocks overall (~87 per 10,000 normal unseen blocks). Hold the URL CNN as a secondary warning signal, not an auto-blocker. Although its unseen-domain test PR-AUC is 0.9988 (~1.5 false alarms per 10,000 legitimate emails on PhiUSIIL), our red-team test exposed a severe shortcut: all 5 phishing URLs keeping https://www. evaded detection, while all 5 ordinary legitimate URLs with paths or subdomains were flagged. Real enterprise traffic will therefore produce far more false alarms than the test split predicts. Next step: retrain the URL detector on normalized, real-world mail-gateway URLs including legitimate deep paths and phishing URLs using https://www., then calibrate thresholds on production telemetry.

### Part 3 Screenshots

**3.1 `predict.py` on Red-Team URLs & 20 Random HDFS Test Blocks**
![Part 3.1 predict.py output](screenshots/part3/3.1_predict_both_files.png)

**3.2 Forecast Table & CISO Brief (`135` words)**
![Part 3.2 Forecast and CISO Brief](screenshots/part3/3.2_forecast_and_ciso_brief.png)

---

## Answers to Assignment Questions

<details>
<summary><b>Part 2 Questions (click to expand)</b></summary>

1. **Why keep repeated sequences here, and why report unseen sequences separately?**  
   In HDFS, most healthy blocks follow canonical replication/deletion traces; removing duplicates would distort the real operational distribution and anomaly rate (`2.93%`). Keeping repeats reflects production traffic (`96.21%` of test blocks appear verbatim in train), while reporting **unseen sequences separately** (`853` blocks, `3.79%`) measures true generalization without memorization (`0.9741` PR-AUC, `0.0087` FPR vs count baseline `0.9161` PR-AUC, `0.0276` FPR).
2. **Does your RNN use the order of events? Use the order test to answer.**  
   Yes — strongly. Shuffling events inside each truncated sequence `seq[:28]` (exact per-block counts verified identical) collapses PR-AUC from **`0.9937` to `0.0478`** (`-0.9459`, **`-95.19%`**) and F1 from **`0.9878` to `0.0754`**.
3. **What would go wrong without `pack_padded_sequence`?**  
   The LSTM would step over trailing `PAD = 0` tokens after shorter sequences end. Taking `hidden[-1]` would read a state diluted by meaningless padding steps instead of the block's final real event, corrupting both forward representations (especially on short 2–6 event blocks) and backward gradients.

</details>

<details>
<summary><b>Part 3 Question (click to expand)</b></summary>

**Why could your detectors perform worse on real new traffic than on your test split, even with a correct split?**
1. **Dataset shortcuts (URLs):** PhiUSIIL's legitimate URLs are 100% short `https://www.` root pages, unlike real enterprise links with paths, subdomains, and query parameters (`5/5` evasions and `5/5` false alarms in Part 1.4).
2. **Base-rate shift:** Real email gateways see far fewer phishing emails than PhiUSIIL's `42.4%`, amplifying false alarms relative to true hits and lowering real-world precision and PR-AUC.
3. **Concept drift, `UNK` events, and truncation (HDFS):** Updates introduce novel traces and event IDs; truncating at `L = 28` already caused all `10/10` missed test anomalies whose `E28`/`E20` error occurred after position 28.
4. **Adaptive attackers:** Real adversaries actively exploit look-alike domains, shorteners, redirects, and benign prefixes.

</details>

---

## Reproducibility & Quickstart

```bash
pip install -r requirements.txt

# Run standalone live scorer (works immediately with included models/)
python predict.py --input results/part3/redteam_urls.csv --output redteam_scored.csv
python predict.py --input results/part3/hdfs_test_sample_20.csv --output hdfs_sample_20_scored.csv
```

To retrain from scratch:
- **Part 1:** Place `PhiUSIIL_Phishing_URL_Dataset.csv` in the configured path and run `notebooks/part1_phishing.ipynb`.
- **Part 2:** Download Loghub `HDFS_v1.zip`, extract `preprocessed/` (`Event_traces.csv`, `anomaly_label.csv`, `HDFS.log_templates.csv`) next to the notebook, and run `notebooks/part2_logs.ipynb` (`~5–6 min` on CPU, `SEED = 42`).
- **Part 3:** Run `notebooks/part3_handover.ipynb` (`~20 s`).

---

## Conclusions & Limitations

- **Main takeaway:** Proper splitting (`GroupShuffleSplit` by domain, stratified block split with separate unseen-sequence reporting) and adversarial testing are essential. High test scores alone (`0.9988` PR-AUC on PhiUSIIL) can hide severe shortcuts that fail immediately under red-teaming.
- **Recommended next steps:** (1) Retrain the URL CNN on normalized, real-world mail-gateway URLs including legitimate deep paths and phishing URLs using `https://www.`. (2) Increase `L` or use **sliding windows with max-pooling/OR aggregation per block** in Part 2 to eliminate the `L = 28` truncation blind spot that caused `10/10` missed anomalies.
- **Generative AI disclosure:** Generative AI assistance was used for notebook refactoring, debugging pickling issues, generating execution screenshots, and structuring documentation; all code runs reproducibly and outputs are verified locally.
