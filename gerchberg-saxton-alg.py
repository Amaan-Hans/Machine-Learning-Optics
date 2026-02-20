"""Compatibility entry point.

Use this script exactly like `Gerchberg-saxton.py`.
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path


def _load_main():
    target = Path(__file__).with_name("Gerchberg-saxton.py")
    spec = spec_from_file_location("gerchberg_entry", target)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load script: {target}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.main


if __name__ == "__main__":
    _load_main()()
