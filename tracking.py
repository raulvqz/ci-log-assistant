import mlflow

mlflow.set_tracking_uri("http://127.0.0.1:5001")

mlflow.set_experiment("ci-log-assistant")

with mlflow.start_run(run_name="primera-prueba"):

    mlflow.log_param("C", 0.1)
    mlflow.log_param("ngram_range", "(1,1)")

    mlflow.log_metric("accuracy", 0.975)
    mlflow.log_metric("f1_macro", 0.9749)

    mlflow.set_tag("model_version", "v3")
    mlflow.set_tag("example", "true")

    print("Experimento registrado correctamente")