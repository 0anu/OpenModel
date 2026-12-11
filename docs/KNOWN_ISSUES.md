# Known issues and limitations

- The GPT-2, Llama, Qwen2/2.5, and dense Qwen3 text diagrams document the source-defined text-generation path, including residual additions and symbolic shapes. Attention operations describe the mathematical computation, which optimized kernels can fuse. The module hierarchy is available across compatible models. Runtime capture and execution traces remain pending.
- The canvas draws containment edges for scopes with up to 12 children. Larger scopes show the child grid with parent context supplied by the breadcrumbs and sidebar.
- Imported tensors describe shapes and configured dtypes on the meta device. Checkpoint values, runtime dtypes, tokenizers, quantitative memory overhead and inference remain pending.
- Layout changes are session-local. Annotations, saved canvas layouts, multi-model comparisons, the equation playground and experiments remain pending.
- Only SmolLM2 has been exercised via the public Hub workflow. GPT-2 coverage uses a small local configuration.
- The architecture worker bounds duration and concurrent imports. OS-level memory quotas and a filesystem-isolation boundary are pending.
