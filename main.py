from fastapi import FastAPI
from pydantic import BaseModel, Field
import json
import logging

app = FastAPI(title="CI Log Assistant")
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


class LogRequest(BaseModel):
    log: str = Field(min_length=1)


class Diagnosis(BaseModel):
    category: str
    evidence: str | None
    line_number: int | None


RULES = {
    "accessdenied": "aws_access_denied",
    "manifest unknown": "container_image_not_found",
    "context deadline exceeded": "timeout",
    "no space left on device": "disk_full",
}


def classify_log(log: str) -> Diagnosis:
    for number, line in enumerate(log.splitlines(), start=1):
        for pattern, category in RULES.items():
            if pattern in line.lower():
                return Diagnosis(category=category, evidence=line, line_number=number)

    return Diagnosis(category="unknown", evidence=None, line_number=None)


@app.post("/diagnosticar")
def diagnose(request: LogRequest) -> Diagnosis:
    result = classify_log(request.log)

    logger.info(json.dumps({
        "event": "log_diagnosed",
        "category": result.category,
        "line_number": result.line_number,
    }))

    return result