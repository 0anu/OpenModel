"""Versioned local API for immutable model architecture snapshots."""
import importlib
import inspect
import json
import os
import sqlite3
import subprocess
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path
from threading import BoundedSemaphore

import psutil
from fastapi import FastAPI, HTTPException, Query
from huggingface_hub import HfApi
from pydantic import BaseModel, Field

app = FastAPI(title="OpenModel Lab", version="0.1.0")
DATA = Path(os.getenv("OPENMODEL_DATA", ".lab"))
IMPORT_SLOT = BoundedSemaphore(1)


class ModelImport(BaseModel):
    repo: str = Field(max_length=96, pattern=r"^[a-zA-Z0-9_][a-zA-Z0-9_.-]*(/[a-zA-Z0-9_][a-zA-Z0-9_.-]*)?$")
    revision: str = Field(default="main", min_length=1, max_length=160, pattern=r"^[A-Za-z0-9_.\-/]+$")


@contextmanager
def database():
    DATA.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATA / "registry.sqlite")
    try:
        with connection:
            connection.execute("CREATE TABLE IF NOT EXISTS models (id TEXT PRIMARY KEY, snapshot TEXT NOT NULL)")
            yield connection
    finally:
        connection.close()


def read_model(model_id):
    with database() as connection:
        row = connection.execute("SELECT snapshot FROM models WHERE id = ?", (model_id,)).fetchone()
    if row is None:
        raise HTTPException(404, "Model not found")
    return json.loads(row[0])


def summary(snapshot):
    return {key: value for key, value in snapshot.items() if key not in {"graph", "config"}}


@app.get("/api/v1/models")
def models():
    with database() as connection:
        rows = connection.execute("SELECT snapshot FROM models ORDER BY rowid DESC").fetchall()
    return [summary(json.loads(row[0])) for row in rows]


@app.get("/api/v1/hub/search")
def search(q: str = Query(default="", max_length=100), all_tasks: bool = False):
    try:
        models = HfApi().list_models(
            search=q.strip() or None, pipeline_tag=None if all_tasks else "text-generation",
            sort="downloads", limit=30, token=False,
            expand=["gated", "tags", "pipeline_tag"],
        )
        return [
            {
                "repo": model.id,
                "gated": bool(model.gated),
                "task": model.pipeline_tag,
                "license": next((tag.removeprefix("license:") for tag in model.tags or []
                                 if tag.startswith("license:")), None),
            }
            for model in models
        ]
    except Exception:
        raise HTTPException(502, "Hugging Face search unavailable") from None


@app.post("/api/v1/models/import")
def import_model(request: ModelImport):
    if not IMPORT_SLOT.acquire(blocking=False):
        raise HTTPException(409, "An architecture import is already running")
    try:
        process = subprocess.run(
            [sys.executable, "-m", "backend.architecture", request.repo, request.revision],
            capture_output=True, text=True, timeout=120, check=True,
        )
        snapshot = json.loads(process.stdout)
    except subprocess.TimeoutExpired:
        raise HTTPException(504, "Architecture import timed out") from None
    except (subprocess.CalledProcessError, ValueError):
        raise HTTPException(422, "The architecture worker could not construct the model") from None
    finally:
        IMPORT_SLOT.release()
    if "error" in snapshot:
        raise HTTPException(422, snapshot["error"])
    model_id = uuid.uuid5(uuid.NAMESPACE_URL, f'huggingface.co/{snapshot["repo"]}@{snapshot["revision"]}').hex
    snapshot["id"] = model_id
    with database() as connection:
        connection.execute("INSERT OR REPLACE INTO models VALUES (?, ?)", (model_id, json.dumps(snapshot)))
    return summary(snapshot)


@app.get("/api/v1/models/{model_id}")
def get_model(model_id: str):
    return summary(read_model(model_id))


@app.get("/api/v1/models/{model_id}/config")
def config(model_id: str):
    return read_model(model_id)["config"]


@app.get("/api/v1/models/{model_id}/architecture")
def architecture(model_id: str):
    return read_model(model_id)["graph"]


def find_node(model_id, node_id):
    node = read_model(model_id)["graph"]["nodes"].get(node_id)
    if node is None:
        raise HTTPException(404, "Component not found")
    return node


@app.get("/api/v1/models/{model_id}/nodes/{node_id}")
def get_node(model_id: str, node_id: str):
    return find_node(model_id, node_id)


@app.get("/api/v1/models/{model_id}/nodes/{node_id}/source")
def source(model_id: str, node_id: str):
    reference = find_node(model_id, node_id)["source"]
    module_name = reference["module"]
    if not module_name.startswith(("torch.nn.", "transformers.models.")):
        raise HTTPException(404, "Source unavailable for this component")
    try:
        cls = getattr(importlib.import_module(module_name), reference["class_name"])
        lines, start = inspect.getsourcelines(cls)
        return dict(**reference, file=inspect.getsourcefile(cls), line=start,
                    text="".join(lines[:500]), truncated=len(lines) > 500)
    except (ImportError, AttributeError, OSError, TypeError):
        raise HTTPException(404, "Installed source unavailable") from None


@app.get("/api/v1/system/resources")
def resources():
    memory = psutil.virtual_memory()
    disk = psutil.disk_usage(".")
    return dict(cpu_count=psutil.cpu_count(), memory_total=memory.total, memory_available=memory.available,
                disk_available=disk.free)


@app.get("/api/v1/system/devices")
def devices():
    import torch

    return dict(architecture="meta", cpu=True, cuda=torch.cuda.is_available(), mps=torch.backends.mps.is_available())
