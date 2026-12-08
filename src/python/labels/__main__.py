"""``python -m labels``: check or publish a task spec, or ingest an export.

Exit status: 0 when every row was accepted, 1 when the ingest ran but refused
rows, 2 when nothing could be done (a bad spec, a bad export).
"""

from __future__ import annotations

import argparse
import os
import sys

from .ingest import IngestError, ingest, labels_paths
from .publish import publish
from .spec import SpecError, load_task


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m labels", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check", help="validate a task spec against the stimulus registry")
    c.add_argument("task_dir")
    b = sub.add_parser("publish", help="freeze a task spec and write the file its form is drawn from")
    b.add_argument("task_dir")
    i = sub.add_parser("ingest", help="check an export and write its tasks' tables")
    i.add_argument("export")
    i.add_argument("--dry-run", action="store_true", help="report, write nothing")
    i.add_argument("--allow-removals", action="store_true",
                   help="accept that rows of the last export were deleted on purpose")
    for p in (c, b, i):
        p.add_argument("--registry-dir", help="default: stimuli/stimulus_registry under the BIDS root")
    for p in (b, i):
        p.add_argument("--labels-dir", help="default: [paths] labels_dir")
    args = ap.parse_args(argv)

    try:
        if args.command == "check":
            t = load_task(args.task_dir, args.registry_dir or labels_paths()[1])
            print(f"{t.task_id} {t.spec_version}: valid ({t.shape}, {len(t.items)} items from {t.stimulus_set})")
            return 0
        if args.command == "publish":
            t, out = publish(args.task_dir, args.labels_dir, args.registry_dir)
            print(f"{t.task_id} {t.spec_version} is frozen. Upload its form to the collection site:\n{out}")
            return 0
        report = ingest(args.export, args.labels_dir, args.registry_dir, args.dry_run, args.allow_removals)
    except (SpecError, IngestError, OSError) as e:
        print(f"nothing written: {e}" if args.command == "ingest" else e, file=sys.stderr)
        return 2

    for task_id, n in report.tasks.items():
        refused = {r["entry_id"] for r in report.refused if r["task_id"] == task_id}
        print(f"{task_id}: {n} accepted, {len(refused)} refused, {len(report.notes[task_id])} note(s)")
        for x in report.notes[task_id]:
            print("  note   ", x["rater_id"], x["stimulus_id"], x["level"], "-", x["note"])
    for r in report.refused:
        print(f"  refused {r['task_id']} row {r['entry_id']} ({r['rater_id']}): {r['problem']}")
    if report.held_back:
        print(f"{report.held_back} row(s) were held back before export: their authors have no valid rater ID")
    print("dry run: nothing written" if args.dry_run else f"wrote {len(report.written)} files")
    return 1 if report.refused else 0


if __name__ == "__main__":
    os.umask(0o002)  # the labels directory is shared by the lab group
    sys.exit(main())
