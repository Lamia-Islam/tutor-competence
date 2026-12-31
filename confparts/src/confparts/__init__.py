"""What is a confidence rating made of?"""
from .core import DAYS, TRIALS, Result, Scale, decompose
from .reading import reading
from .simulate import simulate

__all__ = ["DAYS", "TRIALS", "Result", "Scale", "decompose", "reading", "simulate"]
__version__ = "0.1.0"
