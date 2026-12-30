"""The web service. Run: python -m uvicorn ripple.app:app"""
import math, os
from pathlib import Path
from typing import Annotated
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, StringConstraints
from ripple.core import Ripple
from ripple.llm import ROOT, LimitReached
from ripple.text import embedder

app = FastAPI(title="Ripple")
ripple = Ripple(os.environ.get("RIPPLE_DB", ROOT / "ripple.db"), embedder(ROOT / "model/onnx", threads=os.cpu_count() // 2),
                check=os.environ.get("RIPPLE_CHECK") == "1")


class Question(BaseModel):
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=500)]


class Documents(BaseModel):
    documents: dict[Annotated[str, StringConstraints(min_length=1, max_length=300)],
                    Annotated[str, StringConstraints(max_length=500_000)] | None]


def run(action, value):
    try:
        return action(value)
    except LimitReached as e:
        raise HTTPException(503, str(e), {"Retry-After": str(math.ceil(e.seconds))})
    except RuntimeError as e:
        raise HTTPException(502, str(e))


@app.post("/ask")
def ask(body: Question):
    return run(ripple.ask, body.question)


@app.put("/documents")
def documents(body: Documents):
    return run(ripple.update, body.documents)


@app.get("/stats")
def stats():
    return ripple.stats()


@app.get("/")
def dashboard():
    return FileResponse(Path(__file__).with_name("dashboard.html"))
