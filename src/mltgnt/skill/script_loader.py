"""
mltgnt.skill.script_loader — import a skill script without module name clashes.

Public API: load_script
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import os
import sys
import types
from pathlib import Path

from mltgnt.skill.models import SkillLoadError

__all__ = ["load_script"]

_MISSING = object()

# resolved scripts dir -> {module name: module}
_CACHE: dict[Path, dict[str, types.ModuleType]] = {}


def _sibling_names(scripts_dir: Path) -> set[str]:
    names: set[str] = set()
    for child in scripts_dir.iterdir():
        if child.is_file() and child.suffix == ".py":
            names.add(child.stem)
        elif child.is_dir() and (child / "__init__.py").is_file():
            names.add(child.name)
    return names


def _is_sibling_key(key: str, names: set[str]) -> bool:
    return key in names or key.split(".", 1)[0] in names


def load_script(path: str | os.PathLike[str]) -> types.ModuleType:
    """Import the skill script at ``path`` and return the module.

    Sibling modules in the script's ``scripts/`` directory (for example
    ``_host``) are resolved against that directory only. Their ``sys.modules``
    entries and ``sys.path`` are restored after the call, so scripts of
    different skills never see each other's ``_host``. Scripts of the same
    skill share one module object per sibling name.

    The script stays registered in ``sys.modules`` under a unique name
    (``_mltgnt_skill_script_<hash of path>``).

    Imports that run later, inside a function of the script after
    ``load_script`` returns, are not covered: they see the normal
    ``sys.path`` and ``sys.modules``. A script that needs a sibling module
    must import it at module level.

    Raises:
        SkillLoadError: ``SKILL_SCRIPT_NOT_FOUND`` when the file does not exist;
            ``SKILL_SCRIPT_OUTSIDE_SCRIPTS`` when no ancestor directory is named
            ``scripts``. Exceptions raised by the script propagate unchanged.
    """
    file = Path(path).resolve()
    if not file.is_file():
        raise SkillLoadError(
            f"script not found: {file}",
            code="SKILL_SCRIPT_NOT_FOUND",
            hint=(
                f"{file} is not an existing file; pass the path of an existing "
                ".py file under a skill's scripts/ directory"
            ),
        )
    scripts_dir = next((p for p in file.parents if p.name == "scripts"), None)
    if scripts_dir is None:
        raise SkillLoadError(
            f"script is not below a scripts/ directory: {file}",
            code="SKILL_SCRIPT_OUTSIDE_SCRIPTS",
            hint="expected layout: <skill>/scripts/<name>.py",
        )

    cached = _CACHE.get(scripts_dir, {})
    names = _sibling_names(scripts_dir) | {k.split(".", 1)[0] for k in cached}
    unique_name = "_mltgnt_skill_script_" + hashlib.sha1(
        str(file).encode("utf-8")
    ).hexdigest()[:16]

    saved_path = list(sys.path)
    saved_modules: dict[str, object] = {}
    for key in list(sys.modules):
        if _is_sibling_key(key, names):
            saved_modules[key] = sys.modules.pop(key)
    for name in names:
        saved_modules.setdefault(name, _MISSING)
    sys.modules.update(cached)
    sys.path.insert(0, str(scripts_dir))
    importlib.invalidate_caches()

    try:
        spec = importlib.util.spec_from_file_location(unique_name, file)
        if spec is None or spec.loader is None:
            raise SkillLoadError(
                f"cannot load script: {file}",
                code="SKILL_SCRIPT_NOT_FOUND",
                hint="pass the path of an existing .py file under a skill's scripts/ directory",
            )
        module = importlib.util.module_from_spec(spec)
        sys.modules[unique_name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            sys.modules.pop(unique_name, None)
            raise
        new_cache: dict[str, types.ModuleType] = {}
        for key, mod in sys.modules.items():
            if not _is_sibling_key(key, names) or mod is None:
                continue
            mod_file = getattr(mod, "__file__", None)
            if not mod_file:
                continue
            try:
                inside = Path(mod_file).resolve().is_relative_to(scripts_dir)
            except (OSError, ValueError):
                inside = False
            if inside:
                new_cache[key] = mod
        _CACHE[scripts_dir] = new_cache
        return module
    finally:
        sys.path[:] = saved_path
        for key in list(sys.modules):
            if _is_sibling_key(key, names):
                del sys.modules[key]
        for key, old in saved_modules.items():
            if old is not _MISSING:
                sys.modules[key] = old  # type: ignore[assignment]
