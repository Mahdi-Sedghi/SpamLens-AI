from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

from src.preprocessing import clean_text, get_stopwords


class SpamNaiveBayesClassifier:
    """Multinomial Naive Bayes spam classifier with evaluation utilities."""

    def __init__(self, alpha: float = 1.0):
        self.vectorizer = CountVectorizer()
        self.model = MultinomialNB(alpha=alpha)
        self.stop_words = get_stopwords()
        self.is_trained = False

    def train_and_evaluate(self, df, test_size: float = 0.30, random_state: int = 42) -> dict:
        """Split 70/30, train MultinomialNB, and return evaluation metrics."""
        X_train_text, X_test_text, y_train, y_test = train_test_split(
            df["text"],
            df["label"],
            test_size=test_size,
            random_state=random_state,
            stratify=df["label"],  # keeps the same spam/ham ratio in train & test
        )

        # Fit vectorizer ONLY on training data to prevent data leakage
        X_train = self.vectorizer.fit_transform(X_train_text)
        X_test = self.vectorizer.transform(X_test_text)

        self.model.fit(X_train, y_train)
        self.is_trained = True

        y_pred = self.model.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "f1_spam": f1_score(y_test, y_pred, pos_label="spam"),
            "f1_weighted": f1_score(y_test, y_pred, average="weighted"),
            "confusion_matrix": confusion_matrix(y_test, y_pred, labels=["ham", "spam"]),
            "report": classification_report(y_test, y_pred, digits=4),
            "train_size": len(X_train_text),
            "test_size": len(X_test_text),
        }
        return metrics

    def predict(self, raw_text: str) -> dict:
        """Predict spam/ham and class probabilities for a single raw email."""
        if not self.is_trained:
            raise RuntimeError("Model must be trained before calling predict().")

        cleaned = clean_text(raw_text, self.stop_words)
        X = self.vectorizer.transform([cleaned])
        pred_label = self.model.predict(X)[0]
        probs = self.model.predict_proba(X)[0]
        classes = list(self.model.classes_)

        return {
            "label": pred_label,
            "cleaned_text": cleaned,
            "probabilities": {cls: float(prob) for cls, prob in zip(classes, probs)},
        }