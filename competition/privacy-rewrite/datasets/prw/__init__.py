"""prw - build dataset3: clean clinical passages with fake PII woven in.

The target of every row is the source passage, byte-identical. The model only
inserts text; the code checks that the model output differs from the passage by
insertions alone (word-token diff). That check proves the prose survived. It
does not prove the result reads well, and nothing here claims that it does.
"""

__all__ = [
    "config",
    "download",
    "passages",
    "values",
    "contradict",
    "budget",
    "text",
    "model",
    "writer",
    "build",
]
