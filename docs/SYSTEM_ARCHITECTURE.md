# System architecture

React and React Flow render a versioned intermediate representation from a localhost FastAPI application. SQLite stores immutable model revisions and extracted graphs. An architecture subprocess resolves commits, downloads config, and constructs the installed Transformers model on PyTorch's meta device. The API bounds subprocess concurrency and duration. Source queries inspect installed module classes. Heavy pretrained inference will need a resident model worker.

The IR uses actual module paths and typed containment edges. Runtime tensor dependencies, symbolic shapes and execution order remain unknown until a trace supplies evidence. Semantic roles are identified separately from module types.
