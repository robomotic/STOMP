"""
Options Framework

Options are temporally extended actions consisting of:
- A policy π (how to behave)
- A stopping function β (when to stop)

From Sutton, Precup & Singh (1999).
"""

from fcstomp.options.option import (
    Option,
    PrimitiveOption,
    LearnedOption,
)
from fcstomp.options.subtasks import (
    create_feature_attainment_subtask,
    create_shortest_path_subtask,
    create_subtasks_for_hallways,
)

__all__ = [
    "Option",
    "PrimitiveOption",
    "LearnedOption",
    "create_feature_attainment_subtask",
    "create_shortest_path_subtask",
    "create_subtasks_for_hallways",
]
