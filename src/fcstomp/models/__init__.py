"""
Models Module

Expectation models for options and actions.
"""

from fcstomp.models.expectation import (
    ExpectationModel,
    create_models_for_options,
)

__all__ = [
    "ExpectationModel",
    "create_models_for_options",
]
