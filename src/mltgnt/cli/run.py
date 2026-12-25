import argparse
import importlib
from collections.abc import Callable
from pathlib import Path
from typing import cast

from mltgnt.daemon import DaemonComponent, DaemonRunner
from mltgnt.exceptions import ConfigError

_FACTORY_USAGE_HINT = (
    "Use MODULE:FUNCTION, for example host.components:build."
)


def resolve_factory(spec: str, flag: str = "--components") -> Callable[[], object]:
    if ":" not in spec:
        raise ConfigError(
            f"{flag} must be in 'module:function' format, got: {spec!r}",
            hint=_FACTORY_USAGE_HINT,
        )

    module_path, func_name = spec.rsplit(":", 1)

    if not module_path or not func_name:
        raise ConfigError(
            f"{flag} must be in 'module:function' format, got: {spec!r}",
            hint=_FACTORY_USAGE_HINT,
        )

    try:
        module = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        raise ConfigError(
            f"{flag}: module not found: {module_path}",
            hint=_FACTORY_USAGE_HINT,
        ) from exc

    try:
        factory: object = getattr(module, func_name)
    except AttributeError as exc:
        raise ConfigError(
            f"{flag}: function {func_name!r} not found in module {module_path!r}",
            hint=_FACTORY_USAGE_HINT,
        ) from exc

    if not callable(factory):
        raise ConfigError(
            f"{flag}: '{func_name}' in module '{module_path}' is not callable",
            hint=_FACTORY_USAGE_HINT,
        )

    return factory


def execute(args: argparse.Namespace) -> None:
    pid_file = Path(args.pid_file)
    factory = resolve_factory(args.components)
    components = cast(list[DaemonComponent], factory())
    runner = DaemonRunner(pid_file=pid_file, components=components)
    runner.run()
