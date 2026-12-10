from dataset import test
from main import classify_log
from sklearn.metrics import accuracy_score

y_true = test["category"].tolist()
y_pred = []

for log in test["log"]:
    result = classify_log(log)
    y_pred.append(result.category)

accuracy = accuracy_score(y_true, y_pred)

print(f"Accuracy: {accuracy:.2%}")

print("\n--- ERRORES ---")

for log, real, pred in zip(test["log"], y_true, y_pred):
    if real != pred:
        print(f"\nLog: {log}")
        print(f"Real: {real}")
        print(f"Predicción: {pred}")