"""Reusable source package for this project.

Layout:
    data.py       — loaders, synthetic data generators
    features.py   — feature transformers (sklearn-compatible)
    models.py     — model classes and train/predict functions
    serve.py      — inference helpers used by the FastAPI app

Imported by notebooks in `../notebooks` and by `api/main.py`.
"""
__version__ = "0.1.0"
