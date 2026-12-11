# Development progress

| Feature | Status | Backend | Frontend | Test evidence | Remaining |
| --- | --- | --- | --- | --- | --- |
| Discovery and architecture decisions | Verified | Python and dependency install | Node and dependency install | macOS arm64 with 16 GiB RAM, verified installed versions and Hub availability | Build a multi-platform matrix |
| Public Hub import and revision registry | Verified | Subprocess, exact SHA and SQLite | Import dialog and model selector | Public API test imported pinned SmolLM2 revision and reloaded the stored record | Gated-model verification, cached checkpoint management |
| Dynamic hierarchy and semantic roles | Verified | Versioned IR from actual PyTorch modules | React Flow | SmolLM2 has 397 modules and 134,515,008 unique parameters. GPT-2 fixture exercises tied weights | Runtime operation and dependency extraction |
| Component metadata and source | Verified | Config, direct tensors, source endpoints | Inspector tabs | Backend tests cover config and installed source; browser workflow in explorer.spec.ts | Actual values and runtime activation views |
| Resource reporting | Verified | RAM, CPU, disk and backend device flags | Local workspace status | psutil and PyTorch queried on macOS arm64 | Execution-time memory tracking |
| Mathematics and pretrained tensor inspection | Not started | Pending | Pending | Pending | Phase 2 |
| Inference and activation capture | Not started | Pending | Pending | Pending | Phase 3 |
| Interventions and experiment history | Not started | Pending | Pending | Pending | Phase 4 |
| Advanced research and architecture builder | Not started | Pending | Pending | Pending | Phases 5–6 |

## Phase 1 verification run

- Pytest with `OPENMODEL_HUB_TEST=1` passed all three tests.
- Chrome via Playwright passed a live Hugging Face search and pinned import, graph drill-down from model to attention, bfloat16 projection metadata, installed Python source, config, component search and registry reload.
- TypeScript checking and the Vite build passed. Vite emitted a React Flow module directive warning. Pytest emitted an AnyIO deprecation warning through Starlette's test client.
- The local Hugging Face cache for the verified model contained its config and no checkpoint weights.

## Interactive architecture diagrams

The Diagram view adds directed tensor edges, residual paths, clickable upstream and downstream connections, and block and attention drill-down. It draws the GPT-2 and Llama text generation paths from the installed implementations and links module nodes to the imported graph. Symbolic tensor shapes describe an uncached forward pass.

Qwen2/2.5 and dense Qwen3 text models open the Diagram view automatically. Browser coverage imports Qwen2.5-0.5B and Qwen3-0.6B and checks that the Qwen3 query normalization appears before RoPE. Qwen variants with different module classes, such as MoE and multimodal models, still use the hierarchy when architecture import succeeds.

## Study workspace

Eight structured lessons cover scaled dot-product attention, embeddings, residuals, RMSNorm, linear projections, softmax, cross-entropy, and gradient descent. Tutorial steps and numerical playgrounds work without an imported model. The attention sandbox computes each displayed value using editable toy tensors. Compatible architecture diagrams and related lessons link in both directions.

Contextual Study links open the tutorial for a selected numbered block, attention node, or recognized inspector module. The tutorial shows its actual child modules, links matching concepts, and returns to the originating architecture location. Decoder block, feed-forward and LayerNorm lessons extend the context links.
