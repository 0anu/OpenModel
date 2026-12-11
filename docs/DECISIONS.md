# Decisions

- Construct the actual model class on `torch.device("meta")` using Transformers AutoClasses. This retains the architecture and parameter metadata without allocating checkpoint weights. [Transformers AutoClasses](https://huggingface.co/docs/transformers/en/model_doc/auto), [PyTorch meta device](https://docs.pytorch.org/docs/main/meta.html)
- Use named module, parameter and buffer introspection for the initial graph. Runtime hooks can later add observations. FX and export target operation graphs and need separate compatibility checks per family. [PyTorch Module API](https://docs.pytorch.org/docs/stable/generated/torch.nn.Module.html)
- Use a deterministic grid for sibling modules and place immediate children in drill-down views. React Flow supplies navigation and node interaction.
- Keep immutable revision metadata and the graph together in SQLite for atomic imports.
