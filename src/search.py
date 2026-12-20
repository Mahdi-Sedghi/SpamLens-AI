import heapq
import math
from dataclasses import dataclass

from src.classifier import SpamNaiveBayesClassifier
from src.preprocessing import clean_text


@dataclass
class KeywordResult:
    word: str
    llr: float               # log(P(w|spam) / P(w|ham))
    likelihood_ratio: float  # P(w|spam) / P(w|ham)
    direction: str           # "spam" or "ham"
    aligned_weight: float    # positive if it supports the predicted class


class KeywordBestFirstSearcher:
    """Finds the most influential keywords using Likelihood Ratio + Best-First Search."""

    def __init__(self, classifier: SpamNaiveBayesClassifier):
        if not classifier.is_trained:
            raise RuntimeError("Classifier must be trained before initializing searcher.")
        self.clf = classifier
        self.vocab = classifier.vectorizer.vocabulary_

        classes = list(classifier.model.classes_)
        self.spam_idx = classes.index("spam")
        self.ham_idx = classes.index("ham")
        # Laplace-smoothed log conditional probabilities from MultinomialNB
        self.log_prob_spam = classifier.model.feature_log_prob_[self.spam_idx]
        self.log_prob_ham = classifier.model.feature_log_prob_[self.ham_idx]

    def word_llr(self, word: str) -> float:
        """Compute Log-Likelihood Ratio: log(P(w|spam) / P(w|ham))."""
        idx = self.vocab[word]
        return float(self.log_prob_spam[idx] - self.log_prob_ham[idx])

    def search(self, raw_text: str, top_k: int = 5) -> dict:
        """
        Best-First Search from initial_state (full email words)
        to goal_state (optimal top_k subset with highest average aligned weight).
        """
        prediction = self.clf.predict(raw_text)
        pred_label = prediction["label"]
        cleaned = prediction["cleaned_text"]

        # Initial state: unique words present in the trained vocabulary
        unique_words = sorted({w for w in cleaned.split() if w in self.vocab})
        if not unique_words:
            return {
                "prediction": prediction,
                "keywords": [],
                "states_expanded": 0,
                "search_path": [],
            }

        # Weight aligned with the predicted class
        sign = 1.0 if pred_label == "spam" else -1.0
        weights = {w: sign * self.word_llr(w) for w in unique_words}

        def heuristic(state: tuple[str, ...]) -> float:
            return sum(weights[w] for w in state) / len(state)

        initial_state = tuple(unique_words)
        target_size = min(top_k, len(initial_state))

        # Priority queue stores: (-heuristic, state_size, state, pruned_history)
        frontier: list[tuple[float, int, tuple[str, ...], list[str]]] = []
        heapq.heappush(frontier, (-heuristic(initial_state), len(initial_state), initial_state, []))
        visited: set[tuple[str, ...]] = {initial_state}

        states_expanded = 0
        goal_state = initial_state
        pruned_history: list[str] = []

        while frontier:
            neg_h, size, current_state, history = heapq.heappop(frontier)
            states_expanded += 1

            # Goal test: reached optimal subset of size target_size
            if size <= target_size:
                goal_state = current_state
                pruned_history = history
                break

            # Generate successors by removing one word at a time
            for i, removed_word in enumerate(current_state):
                next_state = current_state[:i] + current_state[i + 1 :]
                if next_state not in visited:
                    visited.add(next_state)
                    h_val = heuristic(next_state)
                    heapq.heappush(
                        frontier,
                        (-h_val, len(next_state), next_state, history + [removed_word]),
                    )

        # Build ranked keyword objects from the goal state
        keywords: list[KeywordResult] = []
        for w in goal_state:
            llr = self.word_llr(w)
            keywords.append(
                KeywordResult(
                    word=w,
                    llr=llr,
                    likelihood_ratio=math.exp(llr),
                    direction="spam" if llr >= 0 else "ham",
                    aligned_weight=weights[w],
                )
            )
        keywords.sort(key=lambda k: k.aligned_weight, reverse=True)

        return {
            "prediction": prediction,
            "keywords": keywords,
            "states_expanded": states_expanded,
            "initial_word_count": len(initial_state),
            "pruned_words": pruned_history,
        }