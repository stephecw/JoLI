"""Resolve the checkout's setuptools package mapping without installing into a shared venv."""
import importlib.util
from pathlib import Path
import sys


def configure_ltx_imports(root):
    root = Path(root).resolve()
    paths = [root/'LTX-Video-Trainer/src', root/'joli_pipeline', root/'joli_pipeline/scripts']
    for path in reversed(paths):
        value = str(path)
        if value in sys.path:
            sys.path.remove(value)
        sys.path.insert(0, value)
    # pyproject.toml maps joli_pipeline to src; adding joli_pipeline to sys.path alone
    # exposes only `src`. Editable installations on another cluster are not portable.
    source = root/'joli_pipeline/src'
    name = 'joli_pipeline'
    existing = sys.modules.get(name)
    if existing is not None:
        if Path(existing.__file__).resolve() != source/'__init__.py':
            raise RuntimeError(f'{name} already imported from another checkout: {existing.__file__}')
        return existing
    spec = importlib.util.spec_from_file_location(
        name, source/'__init__.py', submodule_search_locations=[str(source)])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module
