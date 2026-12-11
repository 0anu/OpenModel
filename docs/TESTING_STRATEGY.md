# Testing strategy

Use an actual Transformers GPT-2 instance built from a tiny local config to test extraction and tied parameter aliases. Public Hugging Face import tests resolve SmolLM2-135M and verify the resulting graph. Browser tests cover import, navigation, source and config against the API.
