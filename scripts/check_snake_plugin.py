#!/usr/bin/env python3
"""Run the first-party SDL bindings without a display or source-tree caches."""

import argparse
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile


ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lamina", required=True, type=Path)
    parser.add_argument("--plugin-dir", required=True, type=Path)
    parser.add_argument("--sdl-dir", type=Path)
    args = parser.parse_args()
    executable = args.lamina.resolve()
    plugin = args.plugin_dir.resolve()
    system = platform.system()
    filename = {"Windows": "snake_sdl.dll", "Darwin": "libsnake_sdl.dylib"}.get(system, "libsnake_sdl.so")
    if not (plugin / filename).is_file():
        raise ValueError("Missing rebuilt plugin: " + str(plugin / filename))
    env = os.environ.copy()
    env.update(SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy", SDL_RENDER_DRIVER="software")
    env.pop("LMX_DEBUG_DUMP", None)
    paths = [str(plugin)]
    if args.sdl_dir:
        paths.append(str(args.sdl_dir.resolve()))
    variable = {"Windows": "PATH", "Darwin": "DYLD_LIBRARY_PATH"}.get(system, "LD_LIBRARY_PATH")
    env[variable] = os.pathsep.join([*paths, *([env[variable]] if env.get(variable) else [])])
    with tempfile.TemporaryDirectory(prefix="lamina-snake-") as directory:
        work = Path(directory)
        for name in ("snake_headless.lm", "snake_abi.lm", "sdl_native.lm"):
            shutil.copy2(ROOT / "examples" / name, work / name)
        shutil.copytree(ROOT / "modules/std", work / "modules/std", ignore=shutil.ignore_patterns("_lm_cache"))
        result = subprocess.run([str(executable), str(work / "snake_headless.lm")],
                                cwd=work, env=env, text=True, capture_output=True)
        if result.returncode or result.stdout != "snake-headless-ok":
            raise ValueError(f"SDL language consumer failed ({result.returncode}):\n{result.stdout}{result.stderr}")
        print(result.stdout)


if __name__ == "__main__":
    main()
