import argparse
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline


def load_data():
    original = pd.read_csv("data/logs.csv").assign(split="train")
    extra = pd.read_csv("data/extra.csv")
    data = pd.concat([original, extra], ignore_index=True)
    if data.isna().any().any() or set(data["split"]) != {"train", "test"}:
        raise ValueError("Datos incompletos o partición inválida")
    if data["log"].str.strip().str.lower().duplicated().any():
        raise ValueError("Hay mensajes duplicados")
    groups = data.groupby("group")
    if groups["split"].nunique().max() > 1 or groups["category"].nunique().max() > 1:
        raise ValueError("Un grupo mezcla particiones o categorías")
    train = data[data["split"] == "train"].reset_index(drop=True)
    test = data[data["split"] == "test"].reset_index(drop=True)
    if set(train["category"]) != set(test["category"]):
        raise ValueError("Faltan categorías en entrenamiento o prueba")
    return train, test


def group_folds(train):
    # Cada grupo es una pareja de logs de la misma categoría.
    groups = train.drop_duplicates("group")
    splitter = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)
    for _, validation in splitter.split(groups, groups["category"]):
        held_out = groups.iloc[validation]["group"]
        mask = train["group"].isin(held_out)
        yield train.index[~mask], train.index[mask]


def train_model(train):
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])
    grid = {
        "tfidf__ngram_range": [(1, 1), (1, 2)],
        "classifier__C": [0.1, 1, 10, 100],
    }
    search = GridSearchCV(
        pipeline, grid, cv=list(group_folds(train)), scoring="f1_macro",
        refit=True, error_score="raise",
    )
    search.fit(train["log"], train["category"])
    for score, params in zip(search.cv_results_["mean_test_score"], search.cv_results_["params"]):
        print(f"F1 macro validación: {score:.2%} {params}")
    print("Configuración elegida:", search.best_params_)
    path = Path("artifacts/ci-log-assistant-v3.joblib")
    path.parent.mkdir(exist_ok=True)
    joblib.dump(search.best_estimator_, path)
    return search, path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--track", action="store_true", help="Registrar el entrenamiento en MLflow")
    args = parser.parse_args()
    train, test = load_data()
    if not args.track:
        train_model(train)
        return

    import mlflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001"))
    mlflow.set_experiment("ci-log-assistant")
    with mlflow.start_run(run_name="train-v3", tags={"model_version": "v3"}) as run:
        search, path = train_model(train)
        mlflow.log_params({
            "C": search.best_params_["classifier__C"],
            "ngram_range": str(search.best_params_["tfidf__ngram_range"]),
            "folds": search.n_splits_,
            "train_size": len(train),
            "test_size": len(test),
        })
        predictions = search.predict(test["log"])
        mlflow.log_metrics({
            "cv_f1_macro": search.best_score_,
            "test_accuracy": accuracy_score(test["category"], predictions),
            "test_f1_macro": f1_score(test["category"], predictions, average="macro"),
        })
        mlflow.log_artifact(str(path))
        mlflow.log_table(pd.DataFrame(search.cv_results_)[
            ["param_classifier__C", "param_tfidf__ngram_range", "mean_test_score", "rank_test_score"]
        ], "cv_results.json")
        print("Run ID:", run.info.run_id)


if __name__ == "__main__":
    main()
