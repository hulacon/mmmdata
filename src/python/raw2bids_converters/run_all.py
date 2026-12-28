#!/usr/bin/env python3
"""Orchestrator: read file_inventory.csv and run all converters.

Reads the inventory, groups files by conversion_type, and dispatches each
to the appropriate converter module. Supports dry-run, subject filtering,
and task filtering.

Usage:
    python run_all.py [--dry-run] [--subjects sub-03,sub-04] [--tasks encoding,math]
    python run_all.py --subjects sub-06 --sessions ses-10,ses-11
    python run_all.py --eye-sidecars-only [--dry-run]  # refresh eye-tracking JSONs, keep the TSVs
    python run_all.py --validate [--subjects sub-##]   # convert, then validate
    python validate.py [--subjects sub-##]              # validate only
"""

import argparse
import csv
import os
import sys
import traceback
from functools import partial

from common import BIDS_ROOT, SOURCE_DIR

# Import converters
import timed_events
import psychopy_encoding
import psychopy_retrieval
import localizer_events
import behavioral_to_beh
import edf_to_physio
import physio_dcm
import validate

INVENTORY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "file_inventory.csv")


def load_inventory():
    """Load and return all rows from file_inventory.csv.

    Generated data, so it is not tracked in git; regenerate it rather than
    expecting a checkout to carry it.
    """
    if not os.path.isfile(INVENTORY):
        raise FileNotFoundError(
            f"No conversion manifest at {INVENTORY}. It is generated, not "
            "tracked in git -- rebuild it with `python generate_inventory.py "
            f"--output {INVENTORY}`."
        )
    with open(INVENTORY, newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def filter_rows(rows, subjects=None, conversion_types=None, sessions=None):
    """Filter inventory rows by subject, conversion type and/or session.

    Sessions match on the BIDS destination, not the source path: every
    converter overwrites its output, so the filter has to say exactly which
    BIDS sessions get written. Rows without a BIDS destination drop out.
    """
    if subjects:
        sub_patterns = []
        for s in subjects:
            num = s.replace("sub-", "").replace("sub_", "")
            sub_patterns.extend([f"sub_{num}", f"sub-{num}", f"sub-0{num}",
                                  f"sub_{num.zfill(2)}", f"sub-{num.zfill(2)}"])
        rows = [r for r in rows if any(p in r["source_file"] for p in sub_patterns)]

    if conversion_types:
        rows = [r for r in rows if r.get("conversion_type") in conversion_types]

    if sessions:
        wanted = {"ses-" + s.replace("ses-", "").zfill(2) for s in sessions}
        rows = [r for r in rows
                if r["bids_destination"].startswith("sub-")
                and r["bids_destination"].split("/")[1] in wanted]

    return rows


def process_timed_events(row, dry_run=False):
    """Process a timed_events file (behavioral + timing -> events.tsv)."""
    src = row["source_file"]
    dest = row["bids_destination"]

    # Skip non-BIDS destinations
    if not dest.startswith("sub-"):
        return True

    full_src = os.path.join(SOURCE_DIR, src)
    full_dest = os.path.join(BIDS_ROOT, dest)

    timing_csv = timed_events.find_timing_csv(full_src)
    return timed_events.convert_file(full_src, timing_csv, full_dest, dry_run=dry_run)


def process_psychopy_encoding(row, dry_run=False):
    """Process a psychopy_encoding file."""
    src = row["source_file"]
    dest = row["bids_destination"]
    if not dest.startswith("sub-"):
        return True

    full_src = os.path.join(SOURCE_DIR, src)
    full_dest = os.path.join(BIDS_ROOT, dest)
    return psychopy_encoding.convert_file(full_src, full_dest, dry_run=dry_run)


def process_psychopy_retrieval(row, dry_run=False):
    """Process a psychopy_retrieval file."""
    src = row["source_file"]
    dest = row["bids_destination"]
    if not dest.startswith("sub-"):
        return True

    full_src = os.path.join(SOURCE_DIR, src)
    full_dest = os.path.join(BIDS_ROOT, dest)
    return psychopy_retrieval.convert_file(full_src, full_dest, dry_run=dry_run)


def process_localizer(row, dry_run=False):
    """Process a localizer_events file."""
    src = row["source_file"]
    dest = row["bids_destination"]
    if not dest.startswith("sub-"):
        return True

    full_src = os.path.join(SOURCE_DIR, src)
    full_dest = os.path.join(BIDS_ROOT, dest)
    return localizer_events.convert_file(full_src, full_dest, dry_run=dry_run)


def process_behavioral(row, dry_run=False):
    """Process a behavioral_to_beh file."""
    src = row["source_file"]
    dest = row["bids_destination"]
    if not dest.startswith("sub-"):
        return True

    full_src = os.path.join(SOURCE_DIR, src)
    full_dest = os.path.join(BIDS_ROOT, dest)
    return behavioral_to_beh.convert_file(full_src, full_dest, dry_run=dry_run)


def process_edf(row, dry_run=False, sidecar_only=False):
    """Process an edf_to_physio file."""
    src = row["source_file"]
    dest = row["bids_destination"]
    if not dest.startswith("sub-"):
        return True

    full_src = os.path.join(SOURCE_DIR, src)
    full_dest = os.path.join(BIDS_ROOT, dest)
    return edf_to_physio.convert_file(full_src, full_dest, dry_run=dry_run,
                                      sidecar_only=sidecar_only)


def process_physio_dcm(row, dry_run=False):
    """Process a physio_dcm file (PhysioLog DICOM -> BIDS physio)."""
    src = row["source_file"]
    dest = row["bids_destination"]
    if not dest.startswith("sub-"):
        return True

    # src is a directory path relative to sourcedata
    full_src = os.path.join(SOURCE_DIR, src)
    # dest is a BIDS base path (without _recording-*_physio suffix)
    full_dest = os.path.join(BIDS_ROOT, dest)
    return physio_dcm.convert_file(full_src, full_dest, dry_run=dry_run)


PROCESSORS = {
    "timed_events": process_timed_events,
    "psychopy_encoding": process_psychopy_encoding,
    "psychopy_retrieval": process_psychopy_retrieval,
    "localizer_events": process_localizer,
    "behavioral_to_beh": process_behavioral,
    "edf_to_physio": process_edf,
    "physio_dcm": process_physio_dcm,
}

# Types that don't produce output
SKIP_TYPES = {"timing_input", "supplementary", "no_conversion", "edf_excluded"}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run all BIDS converters")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print actions without writing files")
    parser.add_argument("--subjects", default=None,
                        help="Comma-separated subject list (e.g. sub-03,sub-04)")
    parser.add_argument("--sessions", default=None,
                        help="Comma-separated BIDS sessions to write (e.g. ses-10,ses-11); "
                             "matched on the destination, so other sessions are left untouched")
    parser.add_argument("--tasks", default=None,
                        help="Comma-separated conversion types to run")
    parser.add_argument("--eye-sidecars-only", action="store_true",
                        help="Only rewrite the eye-tracking JSON sidecars; no TSV and no "
                             "other conversion type is touched")
    parser.add_argument("--validate", action="store_true",
                        help="Run validation against metainformation after conversion")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    rows = load_inventory()
    subjects = args.subjects.split(",") if args.subjects else None
    conv_types = args.tasks.split(",") if args.tasks else None
    sessions = args.sessions.split(",") if args.sessions else None

    processors = dict(PROCESSORS)
    if args.eye_sidecars_only:
        if conv_types not in (None, ["edf_to_physio"]):
            parser.error("--eye-sidecars-only cannot be combined with other --tasks")
        conv_types = ["edf_to_physio"]
        processors["edf_to_physio"] = partial(process_edf, sidecar_only=True)
    if conv_types is None:
        conv_types = list(PROCESSORS.keys())

    rows = filter_rows(rows, subjects=subjects, conversion_types=conv_types,
                       sessions=sessions)

    print(f"Processing {len(rows)} files")
    if args.dry_run:
        print("[DRY RUN MODE]")
    print()

    # Group by conversion type
    from collections import Counter, defaultdict
    by_type = defaultdict(list)
    for row in rows:
        ct = row.get("conversion_type", "")
        if ct in PROCESSORS:
            by_type[ct].append(row)
        elif ct in SKIP_TYPES:
            pass  # silently skip
        elif ct:
            print(f"WARNING: Unknown conversion_type '{ct}' for {row['source_file']}")

    success = 0
    failure = 0

    for ct in conv_types:
        type_rows = by_type.get(ct, [])
        if not type_rows:
            continue

        print(f"\n{'='*60}")
        print(f"Converting {ct} ({len(type_rows)} files)")
        print(f"{'='*60}")

        processor = processors[ct]
        for row in type_rows:
            try:
                ok = processor(row, dry_run=args.dry_run)
                if ok:
                    success += 1
                else:
                    failure += 1
            except Exception as e:
                failure += 1
                print(f"ERROR processing {row['source_file']}: {e}", file=sys.stderr)
                if args.verbose:
                    traceback.print_exc()

    print(f"\n{'='*60}")
    print(f"SUMMARY: {success} succeeded, {failure} failed, {success + failure} total")
    print(f"{'='*60}")

    rc = 0 if failure == 0 else 1
    if args.validate:
        # validate.py has its own parser: pass only the flags it accepts.
        validate_argv = ["--subjects", args.subjects] if args.subjects else []
        if args.verbose:
            validate_argv.append("--verbose")
        rc = max(rc, validate.main(validate_argv))
    return rc


if __name__ == "__main__":
    sys.exit(main())
