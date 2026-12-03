"""Run the contest input directory through the shared Bridge protocol."""

import argparse
import asyncio
import json
import os
from pathlib import Path
from uuid import uuid4

from interfaces.bridge_process import BridgeChannel, BridgeProcess


async def receive(channel: BridgeChannel, kinds: set[str]) -> dict[str, object]:
    while (message := await channel.read()) is not None:
        kind = message["type"]
        if kind in {"fatal", "session_open_failed"}:
            raise RuntimeError(str(message["error"]))
        if kind in kinds:
            return message
    raise RuntimeError("Bridge channel closed before the requested operation finished")


async def run_batch(config_directory: Path, modes: tuple[str, ...],
                    input_directory: Path, output_directory: Path) -> int:
    bridge = await BridgeProcess.spawn(
        config_directory, input_directory=input_directory, output_directory=output_directory,
    )
    failures = 0
    try:
        channel = bridge.open_channel("contest")
        channel.send({"type": "open_session", "session_id": None})
        await receive(channel, {"session_ready"})
        channel.send({"type": "list_input_scenes"})
        listing = await receive(channel, {"input_scenes_listed"})
        if listing.get("error"):
            raise RuntimeError(str(listing["error"]))
        filenames = listing["filenames"]
        if not filenames:
            raise ValueError("No scene<S>_<I>_<N>_<M>.json inputs found (S=1..2, I=0..4)")
        terminal = {f"scene_task_{status}" for status in ("completed", "failed", "timed_out", "cancelled")}
        for filename in filenames:
            for mode in modes:
                # Each run gets a fresh conversation; verified knowledge stays shared.
                channel.send({"type": "open_session", "session_id": None})
                await receive(channel, {"session_ready"})
                channel.send({"type": "scene_task_start", "turn_id": uuid4().hex,
                              "scene_input": filename, "mode": mode})
                message = await receive(channel, terminal)
                print(json.dumps(message["task"], ensure_ascii=False), flush=True)
                failures += message["type"] != "scene_task_completed"
    finally:
        await bridge.close()
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-directory", type=Path, default=Path.cwd() / ".RADE")
    parser.add_argument("--mode", choices=("both", "norethink", "rethink"), default="both")
    parser.add_argument("--task", default="all", help="Process every input scene")
    parser.add_argument("--test", action="store_true", help="Official template test flag")
    parser.add_argument("--out-dir", type=Path, default=Path(os.environ.get("OUTPUT_DIR", "/output")))
    args = parser.parse_args(argv)
    modes = ("norethink", "rethink") if args.mode == "both" else (args.mode,)
    try:
        code = asyncio.run(run_batch(
            args.config_directory.resolve(), modes,
            Path(os.environ.get("DATA_ROOT", "/input")).resolve(), args.out_dir.resolve(),
        ))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Contest run interrupted\n")
    raise SystemExit(code)


if __name__ == "__main__":
    main()
