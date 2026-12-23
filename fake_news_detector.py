# fake_news_detector.py

from pathlib import Path
import sys

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

DEFAULT_DATASET_PATH = Path(__file__).resolve().parent / "news.csv"

LABEL_MAP = {
    "1": 1,
    "1.0": 1,
    "fake": 1,
    "false": 1,
    "0": 0,
    "0.0": 0,
    "real": 0,
    "true": 0,
}


def _normalize_label(value: object) -> int | None:
    """Normalize numeric or string labels into 1 (Fake) or 0 (Real)."""
    if pd.isna(value):
        return None
    key = str(value).strip().lower()
    return LABEL_MAP.get(key)


def load_dataset(csv_path: Path = DEFAULT_DATASET_PATH) -> pd.DataFrame:
    """Load and validate the labeled news dataset from a CSV file."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {csv_path}")
    if csv_path.stat().st_size == 0:
        raise ValueError(f"Dataset file is empty: {csv_path}")

    try:
        data = pd.read_csv(csv_path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Dataset file contains no data: {csv_path}") from exc

    required_columns = {"text", "label"}
    missing_columns = required_columns - set(data.columns)
    if missing_columns:
        missing_list = ", ".join(sorted(missing_columns))
        raise ValueError(f"Dataset is missing required column(s): {missing_list}")

    cleaned = data[["text", "label"]].dropna().copy()
    cleaned["text"] = cleaned["text"].astype(str).str.strip()
    cleaned = cleaned[cleaned["text"] != ""]

    cleaned["label"] = cleaned["label"].map(_normalize_label)
    cleaned = cleaned.dropna(subset=["label"])
    cleaned["label"] = cleaned["label"].astype(int)

    if len(cleaned) < 5:
        raise ValueError("Dataset must contain at least 5 valid labeled rows.")
    if cleaned["label"].nunique() < 2:
        raise ValueError("Dataset must contain both Real (0) and Fake (1) examples.")

    return cleaned


def train_model(
    data: pd.DataFrame,
) -> tuple[TfidfVectorizer, LogisticRegression, float]:
    """Split data, vectorize text with TF-IDF, train LogisticRegression, and score it."""
    X = data["text"]
    y = data["label"]

    test_count = max(1, int(len(data) * 0.2))
    can_stratify = y.value_counts().min() >= 2 and test_count >= y.nunique()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y if can_stratify else None,
    )

    vectorizer = TfidfVectorizer(stop_words="english", max_df=0.7)
    X_train_vectorized = vectorizer.fit_transform(X_train)
    X_test_vectorized = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_vectorized, y_train)

    y_pred = model.predict(X_test_vectorized)
    accuracy = accuracy_score(y_test, y_pred)

    return vectorizer, model, accuracy


def predict_news(
    text: str,
    vectorizer: TfidfVectorizer,
    model: LogisticRegression,
) -> tuple[int, float]:
    """Predict whether a news text is Fake (1) or Real (0) along with confidence."""
    input_data = vectorizer.transform([text])
    prediction = int(model.predict(input_data)[0])
    probabilities = model.predict_proba(input_data)[0]
    class_index = list(model.classes_).index(prediction)
    confidence = float(probabilities[class_index])
    return prediction, confidence


def run_cli(vectorizer: TfidfVectorizer, model: LogisticRegression) -> None:
    """Run the interactive command-line prediction loop."""
    while True:
        print("\n=========================")
        print(" FAKE NEWS DETECTOR")
        print("=========================")

        try:
            user_input = input("\nEnter news text (or type 'exit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if user_input.lower() == "exit":
            print("Goodbye!")
            break

        if not user_input:
            print("\nPlease enter some news text to analyze.")
            continue

        prediction, confidence = predict_news(user_input, vectorizer, model)
        label_text = "FAKE NEWS" if prediction == 1 else "REAL NEWS"
        print(f"\nPrediction: {label_text} (Confidence: {confidence * 100:.1f}%)")


def main() -> int:
    """Entry point for training the model and starting the CLI."""
    try:
        data = load_dataset(DEFAULT_DATASET_PATH)
        vectorizer, model, accuracy = train_model(data)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(f"\nModel Accuracy: {round(accuracy * 100, 2)} %")
    run_cli(vectorizer, model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
