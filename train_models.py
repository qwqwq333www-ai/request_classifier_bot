import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score, f1_score

from text_utils import clean_text


def build_pipeline():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            sublinear_tf=True
        )),
        ("clf", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ])


def evaluate_model(name, model, X_test, y_test):
    preds = model.predict(X_test)

    print(f"\n=== {name} ===")
    print("Accuracy:", round(accuracy_score(y_test, preds), 4))
    print("F1-macro:", round(f1_score(y_test, preds, average="macro"), 4))
    print("\nClassification report:")
    print(classification_report(y_test, preds))


def main():
    df = pd.read_csv("training_data.csv", encoding="utf-8-sig")

    X = df["text"]

    # category
    y_category = df["category"]
    X_train_cat, X_test_cat, y_train_cat, y_test_cat = train_test_split(
        X, y_category,
        test_size=0.2,
        random_state=42,
        stratify=y_category
    )

    model_category = build_pipeline()
    model_category.fit(X_train_cat, y_train_cat)
    evaluate_model("CATEGORY MODEL", model_category, X_test_cat, y_test_cat)
    joblib.dump(model_category, "model_category.pkl")
    print("\nСохранено: model_category.pkl")

    # priority
    y_priority = df["priority"]
    X_train_pr, X_test_pr, y_train_pr, y_test_pr = train_test_split(
        X, y_priority,
        test_size=0.2,
        random_state=42,
        stratify=y_priority
    )

    model_priority = build_pipeline()
    model_priority.fit(X_train_pr, y_train_pr)
    evaluate_model("PRIORITY MODEL", model_priority, X_test_pr, y_test_pr)
    joblib.dump(model_priority, "model_priority.pkl")
    print("\nСохранено: model_priority.pkl")


if __name__ == "__main__":
    main()