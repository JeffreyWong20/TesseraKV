"""Load the dependency-free kernels without importing the full serving stack."""
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = ROOT / 'python/sglang/srt/layers/attention/pagekv'
spec = importlib.util.spec_from_file_location('pagekv_port', PACKAGE / '__init__.py',
                                            submodule_search_locations=[str(PACKAGE)])
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
