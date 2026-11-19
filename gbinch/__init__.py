"""Generalized (variable density/viscosity/yield stress) Cahn-Hilliard-Bingham solver."""
from .params import Params
from .scheme import Scheme
from .meshes import rectangle, disk
from .io import run, summarize, base_parser, apply_overrides
