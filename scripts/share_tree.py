#!/usr/bin/env python3
"""
share_tree.py — build and check the collaborator share tree.

The share tree is an allowlisted hard-link copy of the BIDS root that a
Globus collection serves to collaborators outside the lab. What goes in is
set by ``[share]`` in config/base.toml; see ``release.share`` for the rules.

Usage:
  share_tree.py plan   [--share-dir DIR]                  what a sync would do; writes nothing
  share_tree.py sync   [--share-dir DIR] [--report OUT.json]
  share_tree.py check  [--share-dir DIR]                  transcripts + audio/video in the tree

A full refresh is ``sync``, ``check``, then ``release_export.py faces DIR``
(scripts/share_tree.sbatch runs all three). Share only a tree whose three
steps all exit 0.

Exit codes: 0 success / clean, 1 check findings, 2 refused or failed (a
sync that could not link a file, refused a symlink, or found an `include`
pattern matching nothing exits 2 after doing everything else).
"""

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src" / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src" / "python"))

from release import share  # noqa: E402
from release.stage import StageError, check_private_output, load_release_config  # noqa: E402


def _print_report(rep):
    for rel, why in rep.failed:
        print(f"FAILED\t{rel}\t{why}")
    for rel, why in rep.refused:
        print(f"REFUSED\t{rel}\t{why}")
    for pat in rep.unmatched:
        print(f"UNMATCHED\t{pat}\tinclude pattern matches nothing in the BIDS root")
    print(json.dumps(rep.summary()), file=sys.stderr)
    return 2 if (rep.failed or rep.refused or rep.unmatched) else 0


def cmd_plan(args, cfg, scfg):
    return _print_report(share.sync(args.share_dir or scfg.share_dir, cfg, scfg, dry_run=True))


def cmd_sync(args, cfg, scfg):
    share_root = Path(args.share_dir or scfg.share_dir)
    report = check_private_output(args.report, share_root, cfg) if args.report else None
    rep = share.sync(share_root, cfg, scfg)
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(dict(rep.summary(), linked_paths=rep.linked,
                                          relinked_paths=rep.relinked, pruned_paths=rep.pruned,
                                          failed_paths=rep.failed, refused_paths=rep.refused,
                                          excluded_paths=rep.excluded), indent=1))
    return _print_report(rep)


def cmd_check(args, cfg, scfg):
    root = Path(args.share_dir or scfg.share_dir)
    if not (root / share.MARKER).is_file():
        print(f"{root} is not a share tree (no {share.MARKER}); run sync first", file=sys.stderr)
        return 2
    findings = share.find_transcripts(root) + share.find_participant_media(root, scfg)
    print("path\tkind\twhy")
    for f in findings:
        print(f"{f.path}\t{f.kind}\t{f.match}")
    status = "CLEAN" if not findings else f"{len(findings)} finding(s)"
    print(f"transcript + media check of {root}: {status}", file=sys.stderr)
    return 1 if findings else 0


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip(),
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config-dir", help="config directory (default: the repo's config/)")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, func, hlp in (("plan", cmd_plan, "what a sync would do; writes nothing"),
                            ("sync", cmd_sync, "make the share tree match the allowlist"),
                            ("check", cmd_check, "transcripts + audio/video (exit 1 if any)")):
        s = sub.add_parser(name, help=hlp)
        s.add_argument("--share-dir", help="default: [share] share_dir")
        if name == "sync":
            s.add_argument("--report", type=Path,
                           help="private JSON of every path touched (outside the share and BIDS root)")
        s.set_defaults(func=func)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        cfg = load_release_config(args.config_dir)
        scfg = share.load_share_config(args.config_dir)
        return args.func(args, cfg, scfg)
    except StageError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
