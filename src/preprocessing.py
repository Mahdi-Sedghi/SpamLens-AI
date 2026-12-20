import re
from pathlib import Path
import pandas as pd
import nltk
from nltk.corpus import stopwords

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

def get_stopwords() -> set[str]:
    """Load NLTK English stopwords, with an offline fallback to scikit-learn."""
    try:
        return set(stopwords.words("english"))
    except LookupError:
        try:
            nltk.download("stopwords", quiet=True)
            return set(stopwords.words("english"))
        except Exception:
            return set(ENGLISH_STOP_WORDS)


def clean_text(text: str, stop_words: set[str] | None = None) -> str:
    """Lowercase text, remove punctuation, and filter out English stopwords."""
    if stop_words is None:
        stop_words = get_stopwords()

    text = str(text).lower()
    # Replace punctuation with spaces so joined words don't merge
    text = re.sub(r"[^\w\s]", " ", text)
    # Remove extra whitespace and filter stopwords
    tokens = [word for word in text.split() if word not in stop_words]
    return " ".join(tokens)


def load_dataset(file_path: str | Path) -> pd.DataFrame:
    """Load SMS Spam Collection from Kaggle (spam.csv) or UCI (SMSSpamCollection)."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path.resolve()}")

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path, encoding="latin-1")
        if {"v1", "v2"}.issubset(df.columns):
            df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "raw_text"})
        elif {"label", "text"}.issubset(df.columns):
            df = df[["label", "text"]].rename(columns={"text": "raw_text"})
        else:
            df = df.iloc[:, :2].copy()
            df.columns = ["label", "raw_text"]
    else:
        df = pd.read_csv(
            path, sep="\t", header=None, names=["label", "raw_text"], encoding="utf-8"
        )

    df["label"] = df["label"].astype(str).str.strip().str.lower()
    df = df[df["label"].isin(["ham", "spam"])].dropna().reset_index(drop=True)
    return df


def preprocess_dataset(file_path: str | Path) -> pd.DataFrame:
    """Return a clean DataFrame with 'text' (cleaned), 'label' (ham/spam), and 'raw_text'."""
    df = load_dataset(file_path)
    stop_words = get_stopwords()
    df["text"] = df["raw_text"].apply(lambda msg: clean_text(msg, stop_words))
    # Drop any rows that became empty after cleaning
    df = df[df["text"].str.len() > 0].reset_index(drop=True)
    return df[["text", "label", "raw_text"]]


if __name__ == "__main__":
    # Auto-detect the dataset file inside data/
    data_dir = Path("data")
    candidates = [data_dir / "spam.csv", data_dir / "SMSSpamCollection"]
    dataset_path = next((p for p in candidates if p.exists()), None)

    if dataset_path is None:
        print("Put 'spam.csv' (Kaggle) or 'SMSSpamCollection' (UCI) inside the data/ folder first.")
    else:
        clean_df = preprocess_dataset(dataset_path)
        print(f"Loaded from: {dataset_path}")
        print(f"Shape: {clean_df.shape}")
        print("\nClass distribution:")
        print(clean_df["label"].value_counts())
        print("\nFirst 5 cleaned rows:")
        print(clean_df[["label", "text"]].head())