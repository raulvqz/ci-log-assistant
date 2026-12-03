# CI Log Assistant

API en Python y FastAPI que analiza un log de CI línea a línea. Devuelve la categoría del primer fallo reconocido, el texto original de esa línea y su posición, contando desde 1.

## Instalación

Desde la carpeta que contiene `main.py`, con Python 3.10 o superior, ejecuta en macOS o Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install fastapi pydantic uvicorn pytest httpx
```

## Arrancar la API

```bash
python -m uvicorn main:app --reload
```

Abre [Swagger UI](http://127.0.0.1:8000/docs) para probar la API desde el navegador.

## Diagnosticar un log

Con el servidor en marcha, ejecuta en otra terminal:

```bash
curl -sS http://127.0.0.1:8000/diagnosticar \
  -H 'Content-Type: application/json' \
  -d '{"log":"Starting pipeline\nNo space left on device"}'
```

Respuesta esperada (HTTP 200):

```json
{"category":"disk_full","evidence":"No space left on device","line_number":2}
```

El servidor también escribe un registro JSON con el evento `log_diagnosed`, la categoría y el número de línea.

## Reglas

La búsqueda admite coincidencias parciales e ignora mayúsculas y minúsculas.

| Texto detectado | Categoría |
| --- | --- |
| `AccessDenied` | `aws_access_denied` |
| `manifest unknown` | `container_image_not_found` |
| `context deadline exceeded` | `timeout` |
| `No space left on device` | `disk_full` |

Si ninguna línea coincide, la API devuelve HTTP 200 con `{"category":"unknown","evidence":null,"line_number":null}`. Si falta el campo `log` o su valor es una cadena vacía, devuelve HTTP 422.

## Ejecutar los tests

Desde la raíz del proyecto y con el entorno virtual activo:

```bash
python -m pytest -q
```

Los seis casos cubren los cuatro fallos reconocidos, un mensaje desconocido y un log vacío. Los tests usan `TestClient` y se pueden ejecutar con el servidor apagado.
