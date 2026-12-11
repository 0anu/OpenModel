# Security

Bind the API and frontend to loopback. Hub identifiers are validated. Transformers remote code is disabled, imported parameter values are absent, and the API never accepts a source file path. Hub authentication uses environment or Hugging Face CLI credentials. Import runs in a subprocess with a deadline and a concurrency limit. This subprocess inherits the local user's filesystem permissions. A public deployment requires authentication and a dedicated sandbox.
