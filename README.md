# OpenModel Lab

A local research workspace for exploring the real PyTorch module hierarchy of Hugging Face causal language models. The current milestone is the **Phase 1 architecture explorer**.

## Run locally

Install [uv](https://docs.astral.sh/uv/), Python 3.12, and Node.js 22. From the project directory run:

```sh
./scripts/setup.sh
./scripts/dev.sh
```

Open [OpenModel Lab](http://127.0.0.1:5173/) and select **Import model**. Search the live public Hugging Face catalog and pick a model from the dropdown, or enter an exact repository ID. The dropdown starts with popular text-generation models and shows up to 30 matches per search. Enable **Show all model tasks** to discover other repositories. Architecture import requires a compatible causal language model. Use the suggested `HuggingFaceTB/SmolLM2-135M` repository for the verified workflow. To reproduce the tested snapshot, enter revision `93efa2f097d58c2a74874c7e644dbc9b0cee75a2`.

For GPT-2, Llama (including SmolLM2), Qwen2/2.5, and dense Qwen3 text models, **Diagram** opens by default. Read from the prompt at the bottom toward next-token selection at the top. Select a node to highlight upstream and downstream paths. The node panel lets you follow an adjacent tensor connection. Double-click the transformer stack to select a numbered block, and double-click self-attention for the projection, scores, mask and value mixing operations. Module nodes also populate the component inspector. The diagram illustrates the source-defined forward computation with symbolic tensor shapes for an uncached prompt. The Llama **Walkthrough** also presents the path as an ordered list.

Switch to **Module hierarchy** to browse ownership. Double-click `model`, then `layers`, then a numbered block. Open `self_attn` and select `q_proj` to inspect the projection's shape, dtype and Python source. The sidebar searches across the full model. Parameter counts are deduplicated within each subtree. The FP32 estimate covers weights only.

The development launcher binds both processes to localhost and puts Hugging Face files in `.cache/huggingface` by default. Imported graphs live in `.lab/registry.sqlite`. For a gated model, request access in Hugging Face and set `HF_TOKEN` in the terminal before launching, or use credentials available through the configured `HF_HOME`.

## Study workspace

Open **Study** to search the concept library. Each lesson has a tutorial with selectable computation stages and a playground that recomputes as you edit its inputs. The attention lesson exposes queries, keys, values, scaled scores, the causal mask, attention weights, and the weighted output.

The lesson catalog also covers decoder blocks, feed-forward networks, embeddings, residuals, LayerNorm, RMSNorm, linear projections, softmax, cross-entropy, and gradient descent. Examples use toy data and work without a model import. With a supported model selected, relevant lessons link directly to a diagram node. Select **Study this concept** on diagram nodes, **Learn about this block** on a numbered block, or **Learn about this component** in the inspector. The tutorial lists the selected component’s actual child modules and links related concepts. **Back to component** restores the selected block or module.

## Tests and API

```sh
.venv/bin/python -m pytest backend/tests -q
HF_HOME="$PWD/.cache/huggingface" OPENMODEL_HUB_TEST=1 .venv/bin/python -m pytest backend/tests -q
npm --prefix frontend run build
npm --prefix frontend exec -- playwright install chromium
npm --prefix frontend test
```

Run the browser test with the development servers already running. Set `OPENMODEL_BROWSER_CHANNEL=chrome` to use an installed Google Chrome. Hub integration and browser import tests require outbound Hugging Face access. FastAPI serves [Swagger UI](http://127.0.0.1:8765/docs) and [OpenAPI JSON](http://127.0.0.1:8765/openapi.json).

## Troubleshooting

- **Repository or revision unavailable.** Check the repository identifier, revision, and gated-model access.
- **Could not construct the architecture.** Select a model supported by the pinned Transformers build with remote code disabled. See the [compatibility matrix](docs/MODEL_COMPATIBILITY.md).
- **Port already in use.** Free TCP ports 5173 and 8765 before starting the launcher.
- **Hub request timed out.** Check network access and retry the import.
- **Need a GPU?** Architecture-only import uses PyTorch's meta device. See the [hardware guide](docs/HARDWARE.md).

See [progress](docs/PROGRESS.md), [known issues](docs/KNOWN_ISSUES.md), and the [system architecture](docs/SYSTEM_ARCHITECTURE.md).
