from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline
from vectorizer import vectorizer

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from vectorizer import X_train, X_test, y_train, y_test
from dataset import test


model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy ML: {accuracy:.2%}")
print("Accuracy baseline: 40%")

print("\n--- PREDICCIONES ---")

for log, real, pred in zip(test["log"], y_test, y_pred):

    print(f"\nLog: {log}")
    print(f"Real: {real}")
    print(f"Predicción: {pred}")
    print(f"Correcto: {real == pred}")

from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred, digits=2, zero_division=0))

pipeline = Pipeline([
    ("tfidf", vectorizer),
    ("classifier", model),
])

artifact_path = Path("artifacts/ci-log-assistant-v1.joblib")
artifact_path.parent.mkdir(exist_ok=True)
joblib.dump(pipeline, artifact_path)

print(f"Modelo guardado en {artifact_path}")