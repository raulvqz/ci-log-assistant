"""Ejecutar desde la raíz de ci-log-assistant con MLflow activo."""
import argparse
import os
import sys
from pathlib import Path

import mlflow
from sklearn.metrics import classification_report

NAME = "ci-log-assistant"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["status", "evaluate", "promote", "rollback", "demo"])
    action = parser.parse_args().action
    uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5001")
    mlflow.set_tracking_uri(uri)
    client = mlflow.MlflowClient()

    def aliases():
        return client.get_registered_model(NAME).aliases

    before = aliases()
    print(before)
    if action == "status":
        return
    source = "previous" if action == "rollback" else "challenger"
    if source not in before or before[source] == before["champion"]:
        raise SystemExit(f"Se necesita un {source} diferente de champion")
    sys.path.insert(0, str(Path.cwd()))
    if action in ("evaluate", "promote"):
        from evaluate import check_quality, load_data
        _, test = load_data()

        def report(version):
            model = mlflow.sklearn.load_model(f"models:/{NAME}/{version}")
            return classification_report(test["category"], model.predict(test["log"]),
                                         output_dict=True, zero_division=0)

        current, candidate = before["champion"], before[source]
        passed = check_quality(
            report(current), report(candidate), test,
            f"reg-{candidate}", reference_label=f"reg-{current}",
        )
        if not passed:
            raise SystemExit("Promoción bloqueada. Se mantiene champion.")
        if action == "evaluate":
            print("Candidato apto. Los alias se mantienen sin cambios.")
            return
    if action == "demo":
        # Simula la promoción solo en memoria, sin cambiar el registro.
        from unittest.mock import patch
        from fastapi.testclient import TestClient
        from serve_model import app
        os.environ["MODEL_ALIAS"] = "champion"
        selected = client.get_model_version(NAME, before[source])

        def check(api, version):
            response = api.post("/predecir", json={"log": "No space left on device"})
            response.raise_for_status()
            print(response.json())
            assert response.json()["model_version"] == f"registry-{version}"

        with TestClient(app) as api:
            check(api, before["champion"])
            with patch.object(mlflow.MlflowClient, "get_model_version_by_alias", return_value=selected):
                check(api, before["champion"])
        with patch.object(mlflow.MlflowClient, "get_model_version_by_alias", return_value=selected):
            with TestClient(app) as api:
                check(api, before[source])
        with TestClient(app) as api:
            check(api, before["champion"])
        return
    if aliases() != before:
        raise SystemExit("Los alias han cambiado. Repite la operación.")
    if action == "promote":
        client.set_registered_model_alias(NAME, "previous", before["champion"])
    client.set_registered_model_alias(NAME, "champion", before[source])
    client.delete_registered_model_alias(NAME, source)
    print(aliases())


if __name__ == "__main__":
    main()
