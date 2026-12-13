"""Small backend-neutral command dispatcher."""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from . import _watch
from .motor import create_repository

PRESETS = Path(__file__).parent / "presets"


def _value(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # MEDS-DEV and Hydra-style commands pass unquoted lists such as splits=[held_out].
        if text.startswith("[") and text.endswith("]"):
            return [_value(item.strip()) for item in text[1:-1].split(",") if item.strip()]
        return text


def _configure_logging() -> None:
    """Stream step progress to stderr, one flushed line per record, so it reaches the step log while running.

    Core sends a step's stdout and stderr to ``logs/<step>.log`` (and, under SLURM, the job's output files) as they
    are written. Python block-buffers ``print`` to a file, whereas a logging handler flushes every record.
    ``LOG_LEVEL`` (default ``INFO``) sets the level. An existing configuration is kept.
    """
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )


def main() -> None:
    repository = create_repository()
    if len(sys.argv) > 1 and sys.argv[1] == "run":
        try:
            from meds_algorithm.orchestration.cli import main as run_profile
        except ImportError as error:
            raise SystemExit('Install the runner with: pip install "meds-algorithm-motor[orchestration]" (or uv sync --extra orchestration in a checkout)') from error
        arguments = sys.argv[2:]
        explicit_directory = any(arg == "--config-dir" or arg.startswith("--config-dir=") for arg in arguments)
        if not explicit_directory and not (Path.cwd() / "configs" / "runs").is_dir():
            arguments = ["--config-dir", str(Path(__file__).parent / "resources" / "runs"), *arguments]
        run_profile(repository, module="motor", argv=arguments)
        return
    parser = argparse.ArgumentParser(description="Run one declared MEDS algorithm profile")
    parser.add_argument("command", help="run (prototype), profiles, commands, preset <name>, or a step name")
    parser.add_argument("--profile", choices=repository.profiles)
    parser.add_argument("arguments", nargs="*", metavar="key=value")
    args = parser.parse_intermixed_args()
    if args.command == "preset":
        # Prints a packaged config_file path, e.g. `config_file=$(motor preset demo_{demo})` in MEDS-DEV.
        preset = PRESETS / f"{args.arguments[0] if len(args.arguments) == 1 else ''}.yaml"
        if len(args.arguments) != 1 or not preset.is_file():
            parser.error(f"preset takes one of {sorted(p.stem for p in PRESETS.glob('*.yaml'))}")
        print(preset)
        return
    if args.command == "profiles":
        if args.arguments:
            parser.error("profiles does not accept key=value arguments")
        print("\n".join(repository.profiles))
        return
    try:
        profile = repository.select_profile(args.profile)
        if args.command == "commands":
            if args.arguments:
                parser.error("commands does not accept key=value arguments")
            print("\n".join(repository.profile_commands(profile)))
            return
        arguments = {}
        for item in args.arguments:
            if "=" not in item:
                parser.error(f"Expected key=value, got {item!r}")
            key, value = item.split("=", 1)
            if not key or key in arguments:
                parser.error(f"Empty or duplicate argument {key!r}")
            arguments[key] = _value(value)
        _configure_logging()
        _watch.enable_crash_stacks()
        _watch.start(args.command)
        try:
            repository.run(args.command, arguments, profile=profile)
        except BaseException as error:
            _watch.mark(f"failed: {type(error).__name__}")
            raise
        finally:
            _watch.stop()
    except (ValueError, TypeError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
