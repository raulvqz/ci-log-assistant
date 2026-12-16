"""Compara los modelos guardados. Ejecutar desde la raíz del proyecto."""

import argparse
from pathlib import Path

import joblib
from sklearn.metrics import classification_report

from train_v3 import load_data


MIN_IMAGE_PRECISION = 0.60


def evaluate(version, test):
    path = Path("artifacts") / f"ci-log-assistant-{version}.joblib"
    pipeline = joblib.load(path)
    predictions = pipeline.predict(test["log"])
    return classification_report(
        test["category"], predictions, output_dict=True, zero_division=0
    )


def check_quality(current, candidate, test, version, reference_label="v1"):
    checks = [
        ("Accuracy", current["accuracy"], candidate["accuracy"], ">="),
        ("F1 macro", current["macro avg"]["f1-score"],
         candidate["macro avg"]["f1-score"], ">"),
    ]
    for category in sorted(test["category"].unique()):
        checks.append((
            f"Recall {category}",
            current[category]["recall"],
            candidate[category]["recall"],
            ">=",
        ))

    passed = True
    print(f"{'Métrica':<36} {reference_label:>8} {version:>8}   Criterio")
    for name, reference, value, comparison in checks:
        ok = value > reference if comparison == ">" else value >= reference
        print(f"{name:<36} {reference:>8.2%} {value:>8.2%}   "
              f"{comparison} {reference_label}  {'OK' if ok else 'FALLO'}")
        passed = passed and ok

    image = "container_image_not_found"
    precision = candidate[image]["precision"]
    ok = precision >= MIN_IMAGE_PRECISION
    print(f"{'Precisión imagen inexistente':<36} "
          f"{current[image]['precision']:>8.2%} {precision:>8.2%}   "
          f">= {MIN_IMAGE_PRECISION:.0%} {'OK' if ok else 'FALLO'}")
    return passed and ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", choices=["v2", "v3"], default="v2")
    version = parser.parse_args().candidate
    if version == "v3":
        _, test = load_data()
    else:
        from dataset import test

    current = evaluate("v1", test)
    candidate = evaluate(version, test)
    print(f"Logs de prueba: {len(test)}")
    if check_quality(current, candidate, test, version, reference_label="v1"):
        print(f"APROBADA: {version} cumple todos los criterios.")
        return 0
    print(f"BLOQUEADA: {version} incumple al menos un criterio.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
