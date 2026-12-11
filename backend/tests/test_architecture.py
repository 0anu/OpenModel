import json
import os

import pytest
import torch
from fastapi.testclient import TestClient
from transformers import AutoModelForCausalLM, GPT2Config

from backend import api
from backend.architecture import extract


@pytest.fixture
def graph():
    config = GPT2Config(vocab_size=32, n_embd=16, n_layer=2, n_head=2, n_positions=8)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config)
    representation = extract(model)
    assert representation["nodes"]["$"]["parameter_count"] == sum(p.numel() for p in model.parameters())
    return representation


def test_extraction_preserves_tied_weights_and_containment(graph):
    nodes = graph["nodes"]
    embedding = nodes["transformer.wte"]["parameters"][0]
    assert embedding["aliases"] == ["transformer.wte.weight", "lm_head.weight"]
    assert embedding["shape"] == [32, 16]
    assert embedding["device"] == "meta"
    assert nodes["transformer.h.0"]["role"] == "Transformer block"
    assert nodes["transformer.h.0"]["execution_order"] is None
    assert len(graph["edges"]) == len(nodes) - 1
    assert all(edge["dependency_type"] == "containment" for edge in graph["edges"])
    assert json.loads(json.dumps(graph)) == graph


def test_persisted_graph_and_source(graph, monkeypatch, tmp_path):
    monkeypatch.setattr(api, "DATA", tmp_path)
    with api.database() as connection:
        connection.execute("INSERT INTO models VALUES (?, ?)", (
            "test", json.dumps({"id": "test", "graph": graph, "config": {"n_embd": 16}}),
        ))
    client = TestClient(api.app)
    assert client.get("/api/v1/models/test/architecture").json() == graph
    assert client.get("/api/v1/models/test/config").json() == {"n_embd": 16}
    assert "class GPT2Block" in client.get("/api/v1/models/test/nodes/transformer.h.0/source").json()["text"]
    assert client.get("/api/v1/models/test/nodes/unknown").status_code == 404
    assert client.post("/api/v1/models/import", json={"repo": "../model"}).status_code == 422


@pytest.mark.skipif(os.getenv("OPENMODEL_HUB_TEST") != "1", reason="Requires network access")
def test_public_hub_import(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "DATA", tmp_path)
    client = TestClient(api.app)
    payload = {"repo": "HuggingFaceTB/SmolLM2-135M", "revision": "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"}
    response = client.post("/api/v1/models/import", json=payload)
    assert response.status_code == 200, response.text
    model = response.json()
    assert model["revision"] == payload["revision"]
    assert model["parameter_count"] == 134_515_008
    graph = client.get(f'/api/v1/models/{model["id"]}/architecture').json()
    assert len(graph["nodes"]) == 397
    assert graph["nodes"]["model.layers.0.self_attn.q_proj"]["role"] == "Query projection"
    assert client.get("/api/v1/models").json() == [model]
