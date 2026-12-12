from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

from dataset import train, test


pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(
        C=10,
        max_iter=1000
    ))
])

pipeline.fit(train["log"], train["category"])

predictions = pipeline.predict(test["log"])

accuracy = accuracy_score(test["category"], predictions)

print(f"Accuracy v2: {accuracy:.2%}")

print(classification_report(
    test["category"],
    predictions,
    zero_division=0
))

artifact_path = Path("artifacts/ci-log-assistant-v2.joblib")
artifact_path.parent.mkdir(exist_ok=True)

joblib.dump(pipeline, artifact_path)

print(f"Modelo guardado en {artifact_path}")