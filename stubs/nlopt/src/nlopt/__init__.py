"""Stub for nlopt. The real package has no macOS arm64 wheel that works with numpy<2.

CadQuery imports nlopt at module load for its constraint solvers, which generated
programs and the verifier never use. Any attribute access fails loudly.
"""


def __getattr__(name: str):
    raise ImportError(f"nlopt is stubbed in this environment; nlopt.{name} is unavailable")
