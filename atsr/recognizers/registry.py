"""Supported adapters; each loader validates the actual checkpoint and the native input."""
from .composer import Composer
from .mpgcn import MPGcnVolleyball

RECOGNIZERS = {"mpgcn_volleyball": MPGcnVolleyball, "composer_volleyball": Composer.load}
