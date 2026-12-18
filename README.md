# IMDb Sentiment Analysis with PyTorch

A learning-focused NLP project that classifies IMDb movie reviews as **positive** or **negative** using TF-IDF features and a PyTorch neural network built with `nn.RNN`.

> **Project status:** Experimental notebook. The recorded test accuracy is **87.19%** (8,647 correct out of 9,917). This number comes from the existing notebook run.

## Dataset

- Source file expected: `data/IMDB Dataset.csv`
- Original rows: **50,000**, with 25,000 positive and 25,000 negative reviews
- Columns: `review`, `sentiment`
- Missing values: **0** in both columns
- Exact duplicate rows: **418**; **49,582** remain after duplicate removal

The dataset is not created by this project. Verify its original source and redistribution terms before public upload. If you do not include it, obtain an authorized copy and save it at the path above.

## Current workflow

1. Load the dataset and remove duplicate rows.
2. Lowercase reviews; attempt URL and punctuation removal; remove HTML; apply NLTK stop-word filtering and Porter stemming.
3. Label-encode sentiment and vectorize reviews with TF-IDF (`max_features=5000`).
4. Split data 80/20 into train and test sets (`random_state=42`).
5. Convert TF-IDF features to tensors, train a PyTorch `nn.RNN` classifier for 10 epochs with batch size 64.
6. Evaluate test accuracy and accept an example user review for preprocessing.


## Results

| Metric | Recorded notebook output |
| --- | ---: |
| Accuracy | 87.19% |
| Correct test predictions | 8,647 |
| Test examples | 9,917 |
| Epochs | 10 |
| TF-IDF maximum features | 5,000 |
| RNN hidden size | 128 |

Results are from the original notebook run.

## Quick start (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab stopwords
jupyter lab
```

Open `IMDB_sentiment_analysis.ipynb` and run cells top to bottom. The CSV must be present in `data/`. The version-free dependency list is a starting point, not a tested lockfile. 

## Repository structure

```text
imdb-sentiment-analysis/
├── IMDB_sentiment_analysis.ipynb
├── data/
│   └── IMDB Dataset.csv       
├── README.md
├── requirements.txt
└── .gitignore
```

## Planned improvements

- Compare a TF-IDF + Logistic Regression baseline against the current model.
- For a real sequence model, replace TF-IDF input with token IDs + embeddings and evaluate an LSTM/GRU.
- Add precision, recall, F1, confusion matrix, deterministic seeds, validation split, and epoch-averaged training/validation loss.
- Save the model **and** the fitted vectorizer and preprocessing pipeline to support inference.
- Complete a prediction function for unseen user reviews.
