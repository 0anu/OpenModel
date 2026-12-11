# Model compatibility

| Family | Architecture-only verification | Semantic roles | Checkpoint execution |
| --- | --- | --- | --- |
| SmolLM2 | Public `HuggingFaceTB/SmolLM2-135M` pinned revision | Llama modules and projection roles verified | Pending |
| GPT-2 | Tiny local Transformers config and tied embeddings | GPT-2 block and common roles | Pending |
| Llama | SmolLM2 exercises the Llama implementation | Common role heuristics | Pending |
| Qwen2 | Pending public model verification | Common role heuristics | Pending |
| Gemma 2 | Pending public model verification | Common role heuristics | Pending |
| Other causal models | Available when the installed Transformers class constructs successfully | Module types and common role heuristics | Pending |

Gated repositories require granted access and a server-side Hugging Face token.
