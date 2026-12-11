"""Extract containment and metadata from a Transformers model on the meta device."""
import json
import sys

import torch
from huggingface_hub import HfApi
from transformers import AutoConfig, AutoModelForCausalLM

ROLES = {
    "embed_tokens": "Token embedding", "wte": "Token embedding",
    "wpe": "Position embedding", "self_attn": "Self-attention",
    "attn": "Self-attention", "mlp": "Feed-forward network",
    "q_proj": "Query projection", "k_proj": "Key projection",
    "v_proj": "Value projection", "o_proj": "Attention output projection",
    "c_attn": "Combined QKV projection", "lm_head": "Language model head",
    "gate_proj": "Gate projection", "up_proj": "Up projection",
    "down_proj": "Down projection", "rotary_emb": "Rotary position encoding",
}


def semantic_role(path, module):
    name = path.rsplit(".", 1)[-1]
    kind = type(module).__name__
    if not path:
        return "Causal language model"
    if kind.endswith(("DecoderLayer", "GPT2Block")):
        return "Transformer block"
    if "Norm" in kind:
        return "RMS normalization" if "RMS" in kind else "Layer normalization"
    return ROLES.get(name, kind)


def tensor_spec(name, tensor):
    return dict(name=name, shape=list(tensor.shape), dtype=str(tensor.dtype).removeprefix("torch."),
                device=str(tensor.device), elements=tensor.numel(), bytes=tensor.numel() * tensor.element_size())


def extract(model):
    aliases = {}
    for path, parameter in model.named_parameters(remove_duplicate=False):
        aliases.setdefault(id(parameter), []).append(path)
    nodes, edges = {}, []
    for path, module in model.named_modules():
        node_id = path or "$"
        parent = (path.rpartition(".")[0] or "$") if path else None
        cls = type(module)
        parameters = [
            dict(tensor_spec(name, parameter), aliases=aliases[id(parameter)], trainable=parameter.requires_grad)
            for name, parameter in module.named_parameters(recurse=False, remove_duplicate=False)
        ]
        nodes[node_id] = dict(
            id=node_id, name=path.rsplit(".", 1)[-1] or cls.__name__,
            type=cls.__name__, role=semantic_role(path, module), parent=parent, children=[],
            parameter_count=sum(p.numel() for p in module.parameters()), parameters=parameters,
            buffers=[tensor_spec(name, b) for name, b in module.named_buffers(recurse=False)],
            source=dict(module=cls.__module__, class_name=cls.__name__),
            inputs=[], outputs=[], execution_order=None, interventions=[], equation=None,
            extraction="pytorch_introspection", verification="observed_structure", device="meta",
        )
        if parent:
            nodes[parent]["children"].append(node_id)
            edges.append(dict(source=parent, target=node_id, dependency_type="containment",
                              tensor_id=None, shape=None, dtype=None, execution_context=None))
    return dict(version=1, root="$", nodes=nodes, edges=edges)


def load_architecture(repo, revision):
    info = HfApi().model_info(repo, revision=revision)
    config = AutoConfig.from_pretrained(repo, revision=info.sha, trust_remote_code=False)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=False)
    graph = extract(model)
    all_parameters = list(model.parameters())
    return dict(
        repo=info.id, revision=info.sha, gated=bool(info.gated),
        license=(info.card_data.get("license") if info.card_data else None),
        architecture=type(model).__name__, family=config.model_type, config=config.to_dict(),
        parameter_count=graph["nodes"]["$"]["parameter_count"], graph=graph,
        fp32_bytes=sum(p.numel() * 4 for p in all_parameters), mode="architecture",
    )


if __name__ == "__main__":
    try:
        result = load_architecture(*sys.argv[1:])
        print(json.dumps(result))
    except Exception as error:
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError, RevisionNotFoundError

        if isinstance(error, GatedRepoError):
            message = "Access is gated. Request access on Hugging Face and configure server-side authentication."
        elif isinstance(error, (RepositoryNotFoundError, RevisionNotFoundError)):
            message = "Repository or revision unavailable. Check the identifier and your access."
        elif isinstance(error, (ValueError, KeyError, TypeError, ImportError)):
            message = "The installed Transformers version could not construct this architecture without repository code."
        else:
            message = "Architecture import failed. Check the network, Hub access and local resources."
        print(json.dumps({"error": message}))
