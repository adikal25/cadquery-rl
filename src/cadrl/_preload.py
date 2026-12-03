"""Imported once inside the sandbox forkserver so every forked child starts with cadquery loaded."""

from cadrl.sandbox import _preload

_preload()
