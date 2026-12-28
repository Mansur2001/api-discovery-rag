"""Ensure the hosted FastAPI entrypoint stays free of heavy local extras."""

import sys


def test_api_import_does_not_load_heavy_packages():
    for name in ("chromadb", "sentence_transformers", "torch", "streamlit"):
        sys.modules.pop(name, None)

    import api

    assert hasattr(api, "app")
    for name in ("chromadb", "sentence_transformers", "torch", "streamlit"):
        assert name not in sys.modules
