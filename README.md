# SpamLens AI — Explainable Spam Detector & Read-Only Inbox Scanner








**SpamLens AI** is an **Explainable AI (XAI)** email spam detection system built with **Multinomial Naive Bayes**, **Best-First Keyword Search (Log-Likelihood Ratio)**, **3-Layer Decision Path Graphs**, and a **Read-Only IMAP Inbox Scanner**—packaged as a standalone desktop application (`.exe` / Linux binary).

> Built by **[Mahdi Sedghi](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2FMahdi-Sedghi)** — Final AI Course Project, Faculty of Computer Engineering, Allameh Tabataba'i University.

---

## Key Features

- **Bayesian Classification (98.14% Test Accuracy):** Multinomial Naive Bayes with Laplace smoothing ($\alpha = 1.0$) and zero-leakage 70/30 stratified train-test evaluation.
- **Intelligent Keyword Search (Best-First Search):** Formulates keyword extraction as an AI state-space search (`Initial State = full email` → `Goal State = optimal top-k subset`) using a priority queue (`heapq`) guided by **Log-Likelihood Ratio (LLR)**.
- **3-Layer Decision Path Graphs:** Visualizes exactly which keywords pushed an email toward `SPAM` or `HAM`, with edge thickness scaled by each word's LLR impact.
- **Modern Dark-Mode Desktop GUI:** Paste or upload `.eml`/`.txt` files, load custom CSV/TSV datasets to retrain live, view live Confusion Matrices, and export decision graphs as high-res PNGs.
- **Read-Only Inbox Scanner Agent:** Connects to Gmail/IMAP strictly in `readonly=True` mode using `BODY.PEEK[]` (never deletes, moves, or marks messages as read), with automatic **Persian / non-English language detection** and MIME Base64/Quoted-Printable decoding.

---

## Download Standalone App (`.exe` / Linux)

Download the latest ready-to-run executable from the **[GitHub Releases Page](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2FMahdi-Sedghi%2FSpamLens-AI%2Freleases)**—no Python installation required:

- **Windows:** `SpamLens-AI-Windows.exe`
- **Linux:** `SpamLens-AI-Linux`

---

## Model Performance (SMS Spam Collection — 70/30 Split)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Ham (Safe)** | 0.9869 | 0.9917 | 0.9893 | 1,446 |
| **Spam** | 0.9447 | 0.9152 | 0.9297 | 224 |
| **Macro Avg** | 0.9658 | 0.9534 | 0.9595 | 1,670 |
| **Weighted Avg** | **0.9813** | **0.9814** | **0.9813** | **1,670** |

- **Overall Accuracy:** `98.14%` across `1,670` test messages (`3,895` train / `1,670` test)
- **Confusion Matrix:** `TN = 1,434` | `FP = 12` | `FN = 19` | `TP = 205` (False Positive Rate `< 0.83%`)

---

## How the AI Pipeline Works

1. **Preprocessing (`src/preprocessing.py`):** Lowercasing, punctuation removal, and English stopword filtering (with offline scikit-learn fallback).
2. **Naive Bayes (`src/classifier.py`):** Computes log-posterior probabilities using conditional independence and Laplace smoothing ($\alpha = 1.0$).
3. **Best-First Keyword Search (`src/search.py`):** Scores each vocabulary word by $\text{LLR}(w) = \log P(w \mid \text{spam}) - \log P(w \mid \text{ham})$ and expands highest-heuristic subsets via a min-heap priority queue until reaching the optimal top-$k$ keywords.
4. **Decision Graph (`src/graph.py`):** Renders a 3-layer directed graph (`Email Input → Top Keywords → SPAM / HAM`) with `NetworkX` and `Matplotlib`.

---

## Run from Source

```bash
git clone https://github.com/Mahdi-Sedghi/SpamLens-AI.git
cd SpamLens-AI
python -m venv .venv

# macOS / Linux:
source .venv/bin/activate
# Windows (PowerShell):
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
python app.py
```

---

## Read-Only Gmail Inbox Scanner Setup

1. Open [myaccount.google.com/security](https://www.google.com/search?q=https%3A%2F%2Fmyaccount.google.com%2Fsecurity) and enable **2-Step Verification**.
2. Use the top search bar on your Google Account page and search **`App passwords`**.
3. Create an App Password named `SpamLens` and paste the 16-letter code into **Tab 3 (Read-Only Inbox Scanner)**.
4. Click **Scan Inbox (Read-Only)**—the app inspects headers and text snippets without modifying or marking any email as read.

---

## Project Structure

```text
SpamLens-AI/
├── app.py                                 # 3-tab CustomTkinter Desktop GUI
├── requirements.txt                       # Python dependencies
├── .github/workflows/release.yml          # Auto-builds Windows .exe & Linux binary on tag push
├── src/
│   ├── preprocessing.py                   # Text cleaning & offline stopword handling
│   ├── classifier.py                      # Multinomial Naive Bayes & evaluation metrics
│   ├── search.py                          # Best-First Search + Log-Likelihood Ratio
│   ├── graph.py                           # 3-layer NetworkX / Matplotlib decision graphs
│   ├── language.py                        # English vs. Persian/non-English detector
│   └── imap_scanner.py                    # Read-only IMAP inbox scanner (BODY.PEEK)
├── notebooks/
│   └── spam_detection_project.ipynb       # Complete academic notebook + Persian report cells
├── data/                                  # SMS Spam Collection dataset
└── outputs/                               # Exported decision graphs & screenshots
```

---

## Author

**Mahdi Sedghi** — [GitHub @Mahdi-Sedghi](https://www.google.com/search?q=https%3A%2F%2Fgithub.com%2FMahdi-Sedghi)
