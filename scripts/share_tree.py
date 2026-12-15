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
  share_tree.py diff   OLD NEW                            files added, removed, changed between two
                                                          SHARE_MANIFEST.tsv.gz
  share_tree.py docs   DOCS_DIR [--share-dir DIR]         do the dataset docs match the share?

A full refresh is ``sync``, ``check``, then ``release_export.py faces DIR``
(scripts/share_tree.sbatch runs all three). Share only a tree whose three
steps all exit 0.

A sync also writes SHARE_VERSION.json and SHARE_MANIFEST.tsv.gz into the tree
(a copy of both goes beside --report), and says so when the contents changed
but the newest CHANGES entry did not.

Exit codes: 0 success / clean, 1 check findings, 2 refused or failed. A sync
that could not link a file or refused a symlink exits 2 after doing everything
else. A sync with an `include` pattern that matches nothing changes nothing:
it would prune all that was shared from there. `plan` shows what that is.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src" / "python") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src" / "python"))

from release import share  # noqa: E402
from release.docs_check import check_docs  # noqa: E402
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


def _code_version():
    def git(*args):
        return subprocess.run(["git", "-C", str(_REPO_ROOT), *args], capture_output=True,
                              text=True, check=True).stdout.strip()
    try:
        return git("rev-parse", "--short", "HEAD") + ("-dirty" if git("status", "--porcelain", "-uno") else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def cmd_plan(args, cfg, scfg):
    return _print_report(share.sync(args.share_dir or scfg.share_dir, cfg, scfg, dry_run=True))


def cmd_sync(args, cfg, scfg):
    share_root = Path(args.share_dir or scfg.share_dir)
    report = check_private_output(args.report, share_root, cfg) if args.report else None
    share.dataset_version(cfg.bids_root)  # refuse before touching the tree
    rep = share.sync(share_root, cfg, scfg)
    ver = share.write_version(share_root, _code_version(), report.parent if report else None)
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(dict(rep.summary(), linked_paths=rep.linked,
                                          relinked_paths=rep.relinked, pruned_paths=rep.pruned,
                                          failed_paths=rep.failed, refused_paths=rep.refused,
                                          excluded_paths=rep.excluded, version=ver), indent=1))
    print(f"share version {ver['dataset_version']}, synced {ver['synced']}, {ver['files']} files, "
          f"manifest {ver['manifest_sha256'][:12]}")
    if ver["changes"] is not None:
        print("since the last sync: " + ", ".join(f"{len(v)} {k}" for k, v in ver["changes"].items()))
    if ver["same_version"]:
        print(f"NOTE\tthe contents changed but CHANGES is still at {ver['dataset_version']}; add an entry")
    return _print_report(rep)


def cmd_diff(args, cfg, scfg):
    d = share.diff_manifests(share.read_manifest(args.old), share.read_manifest(args.new))
    for kind, paths in d.items():
        for rel in paths:
            print(f"{kind}\t{rel}")
    print(", ".join(f"{len(v)} {k}" for k, v in d.items()), file=sys.stderr)
    return 0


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


def cmd_docs(args, cfg, scfg):
    root = Path(args.share_dir or scfg.share_dir)
    if not (root / share.VERSION_NAME).is_file():
        print(f"{root} has no {share.VERSION_NAME}; run sync first", file=sys.stderr)
        return 2
    version = json.loads((root / share.VERSION_NAME).read_text())["dataset_version"]
    try:
        findings = check_docs(args.docs, share.read_manifest(root / share.MANIFEST_NAME), version, scfg.withheld)
    except FileNotFoundError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print("page\tline\tkind\twhat")
    for f in findings:
        print(f"{f.path or '-'}\t{f.line or '-'}\t{f.kind}\t{f.match}")
    status = "MATCH" if not findings else f"{len(findings)} finding(s)"
    print(f"docs {args.docs} against share version {version}: {status}", file=sys.stderr)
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
    s = sub.add_parser("docs", help="do the dataset docs match the share? (exit 1 if not)")
    s.add_argument("docs", type=Path, help="an mmmdata-docs checkout")
    s.add_argument("--share-dir", help="default: [share] share_dir")
    s.set_defaults(func=cmd_docs)
    s = sub.add_parser("diff", help="what changed between two SHARE_MANIFEST.tsv.gz")
    s.add_argument("old", type=Path)
    s.add_argument("new", type=Path)
    s.set_defaults(func=cmd_diff)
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
