"""``python -m modelrate``: check, pilot, price, run and build a rating set.

Only ``pilot`` and ``submit`` cost money, and both need ``--cap-usd``: the most
this spec version may cost in all, counting what it has already spent.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from filmfeatures.provenance import VALIDATION
from labels.spec import SpecError

from .run import Run, RunError, read_key


def _client(key_file: str):
    import anthropic  # only the commands that call the API need it

    return anthropic.Anthropic(api_key=read_key(key_file))


def main(argv: list[str] | None = None, client=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m modelrate", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    cmds = {name: sub.add_parser(name, help=text) for name, text in {
        "check": "validate a spec; free",
        "pilot": "send a few random calls",
        "fetch": "keep the responses that have come back; free",
        "estimate": "price the calls that are left, from the ones that came back; free",
        "submit": "send every call that is left",
        "build": "write the ratings table; free",
    }.items()}
    for p in cmds.values():
        p.add_argument("spec_dir")
        p.add_argument("--root", help="default: [paths] film_features_dir")
        p.add_argument("--registry", help="default: the films' table in the stimulus registry")
    for name in ("pilot", "submit"):
        cmds[name].add_argument("--cap-usd", type=float, required=True, help="most this spec version may cost in all")
    for name in ("pilot", "submit", "fetch"):
        cmds[name].add_argument("--key-file", required=client is None, help="file holding an API key, mode 600")
    cmds["pilot"].add_argument("--n", type=int, default=50, help="calls to send (default 50)")
    cmds["build"].add_argument("--validation", choices=VALIDATION, default="none")
    cmds["build"].add_argument("--validation-note", default="", help="what was checked, against what, with what result")
    args = ap.parse_args(argv)

    try:
        if args.root is None or args.registry is None:
            from core.config import load_config

            paths = load_config()["paths"]
            args.root = args.root or paths["film_features_dir"]
            args.registry = args.registry or str(
                Path(paths["bids_project_dir"]) / "stimuli" / "stimulus_registry" / "movies.tsv")
        run = Run(args.spec_dir, args.root, args.registry)
        s = run.spec
        if args.command in ("pilot", "submit", "fetch"):
            client = client or _client(args.key_file)
        if args.command == "check":
            run.check_frozen()
            print(f"{s.set_id} {s.version}: valid ({len(s.units)} units x {s.repeats} = {len(s.calls())} calls to {s.model})")
        elif args.command == "pilot":
            print("sent:", ", ".join(run.pilot(client, args.n, args.cap_usd)) or "nothing left to send")
        elif args.command == "submit":
            print("sent:", ", ".join(run.submit(client, args.cap_usd)) or "nothing left to send")
        elif args.command == "fetch":
            fetched, running = run.fetch(client)
            print(f"fetched {len(fetched)}, still running {len(running)}; {_state(run)}")
        elif args.command == "estimate":
            est, _ = run.estimate()
            print(f"{_state(run)}\nthe {est.calls} calls left: ${est.expected:.2f} expected, up to ${est.upper:.2f} "
                  f"({est.basis})\nsmallest cap that lets submit run: ${run.spent() + est.upper + 0.005:.2f}")
        else:
            print(run.build(args.validation, args.validation_note))
    except (SpecError, RunError, ValueError, OSError) as e:
        print(e, file=sys.stderr)
        return 2
    return 0


def _state(run: Run) -> str:
    left, given_up = run.todo()
    text = f"{len(run.answers())} valid, {len(left)} to send, ${run.spent():.2f} spent"
    for call, why in given_up.items():
        text += f"\n  given up: {call}: {why[-1]}"
    return text


if __name__ == "__main__":
    os.umask(0o002)  # the film features directory is shared by the lab group
    sys.exit(main())
