"""Write the page for one dataset folder, or for one table in it.

``folder_page(path, site)`` and ``table_page(path, start, site)`` return HTML.
``Site`` says where the dataset is and how to address things; mmmview supplies
its ``view`` functions, so this module never imports mmmview.

Two rules. A page never reads imaging data: what a link offers is decided from
names and headers. And two files never share one cell of the runs table, because
the second would be hidden without a trace.
"""

import collections
import csv
import functools
import gzip
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from html import escape as E
from pathlib import Path
from typing import Callable

from mmmget._lib.constants import default_mriqc, default_variant

from .describe import DOCS, describe

csv.field_size_limit(1 << 28)          # captions and embeddings overflow 128 kB

IMAGES = (".png", ".jpg", ".jpeg", ".gif")
AUDIO = (".mp3", ".wav", ".m4a")
VIDEO = (".mp4", ".mov", ".webm")
TABLES = (".tsv", ".csv", ".tsv.gz", ".csv.gz")
#: what a browser shows rather than downloads
OPENABLE = IMAGES + AUDIO + VIDEO + (".svg", ".json", ".html", ".txt", ".md", ".log",
                                     ".toml", ".bval", ".bvec", ".pdf")
HIDDEN = {".DS_Store", "viz", "mmmsourcedata"}
#: tables with a row per participant, or about one participant: rows need a click
PEOPLE = re.compile(r"(participants\.tsv|phenotype/.*|sub-[^/]+/[^/]+_(sessions|scans)\.tsv"
                    r"|sub-[^/]+/ses-[^/]+/[^/]+_scans\.tsv)")
ROWS_PER_PAGE = 200
MANY = 500                             # files a page will open one by one
LONG = 60                              # rows of the runs table before it folds
SHOWN = {"image": 24, "recording": 12, "video": 12}
COUNT_ROWS_BELOW = 5_000_000           # bytes; counting rows reads the whole file
WALK_BUDGET = 2.0                      # seconds to count files without a manifest


@dataclass
class Site:
    """The served tree. Each function takes a Path and returns a URL, or ""."""
    root: Path                          # top of the served tree
    roots: object                       # mmmview.Roots
    url: Callable                       # the file or folder itself
    table: Callable                     # the page of a table's rows
    view: Callable = lambda p: ""       # an interactive view of one file
    folder_views: Callable = lambda p: []    # [(label, URL)] for the folder as a whole
    totals: object = None               # Totals
    lacking: Callable = lambda: ""      # after the page is drawn: views it could not offer, and why

    def rel(self, p):
        r = os.path.relpath(p, self.root)
        return r if not r.startswith("..") else str(p)


class Totals:
    """Files and bytes below each folder. A shared copy lists every file in
    SHARE_MANIFEST.tsv.gz, so its totals are complete and immediate; any other
    tree is counted by walking, for at most WALK_BUDGET seconds per page."""

    def __init__(self, root):
        self.root = Path(root)
        self.manifest = self.root / "SHARE_MANIFEST.tsv.gz"
        self._lock = threading.Lock()
        self._read = None                # (mtime, files, bytes, tasks)

    def _load(self):
        with self._lock:
            mtime = self.manifest.stat().st_mtime_ns
            if self._read is None or self._read[0] != mtime:
                n, size = collections.Counter(), collections.Counter()
                with gzip.open(self.manifest, "rt") as f:
                    rows = csv.DictReader(f, delimiter="\t")
                    for row in rows:
                        d, b = row["path"], int(row["size"])
                        while "/" in d:
                            d = d.rsplit("/", 1)[0]
                            n[d] += 1
                            size[d] += b
                self._read = (mtime, n, size)
            return self._read[1:]

    def warm(self):
        """Read the manifest in the background, so the first page is quick."""
        if self.manifest.is_file():
            threading.Thread(target=self._load, daemon=True).start()

    def below(self, folders):
        """{folder: (files, bytes, complete)}"""
        if self.manifest.is_file():
            n, size = self._load()
            rels = {d: os.path.relpath(d, self.root) for d in folders}
            return {d: (n[r], size[r], True) for d, r in rels.items()}
        # an equal share each, so one large folder cannot use up the rest's
        out, stop = {}, time.monotonic() + WALK_BUDGET
        for i, d in enumerate(folders):
            now = time.monotonic()
            out[d] = _walk(d, now + max(0.0, stop - now) / (len(folders) - i))
        return out


def _walk(folder, stop):
    n = size = 0
    todo = [folder]
    while todo:
        if n and time.monotonic() > stop:
            return n, size, False
        try:
            with os.scandir(todo.pop()) as it:
                for e in it:
                    if e.is_dir(follow_symlinks=False):
                        todo.append(e.path)
                    else:
                        n += 1
                        size += e.stat(follow_symlinks=False).st_size
        except OSError:
            continue
    return n, size, True


# ------------------------------------------------------------ small things

def human(n):
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1000 or u == "TB":
            return f"{n:.0f} {u}" if u in ("B", "KB") or n >= 100 else f"{n:.1f} {u}"
        n /= 1000


def num(n, word):
    return f"{n:,} {word}" + ("" if n == 1 else "s")


def has(name, exts):
    return name.lower().endswith(exts)


def split(name):
    """(entities, suffix, extension) of a BIDS name. The extension is
    everything from the first dot, so ``_physio.tsv.gz`` has suffix physio."""
    stem, dot, ext = name.partition(".")
    ents, suffix = {}, None
    for part in stem.split("_"):
        k, dash, v = part.partition("-")
        if dash and k.isalnum() and v:
            ents[k] = v
        else:
            suffix = part
    return ents, suffix, dot + ext


def load_json(p):
    try:
        d = json.loads(Path(p).read_text())
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def a(url, text, cls="", tip=""):
    if not url:
        return f'<span class="{cls}">{text}</span>' if cls else text
    return (f'<a href="{E(url)}"' + (f' class="{cls}"' if cls else "")
            + (f' title="{E(tip)}"' if tip else "") + f">{text}</a>")


def sec(title, body, note=""):
    n = f'<p class="note">{note}</p>' if note else ""
    return f"<section><h2>{title}</h2>{n}{body}</section>" if body else ""


# ------------------------------------------------------------ tables on disk

def opener(p):
    if p.name.endswith(".gz"):
        return gzip.open(p, "rt", errors="replace", newline="")
    return open(p, errors="replace", newline="")


def sidecar(p, site):
    """A table's column descriptions: its own JSON, or the one at the root
    that BIDS inheritance points to."""
    stem = p.name.split(".")[0]
    shared = re.sub(r"^sub-[^_]+_(ses-[^_]+_)?(?=task-)", "", stem)
    names = [p.with_name(stem + ".json"), site.root / f"{shared}.json"]
    names += [site.root / f"{re.sub(r'_run-[^_]+', '', shared)}.json"]
    for kind in ("sessions", "scans"):
        if stem.endswith("_" + kind):
            names.append(site.root / f"{kind}.json")
    for c in names:
        d = load_json(c)
        if d:
            return d
    return {}


def read_table(p, site, start=0, limit=5, count=False):
    """(columns, rows, total or None, more). Physiological recordings have no
    header row: BIDS puts their column names in the sidecar."""
    cols = None
    if split(p.name)[1] in ("physio", "stim"):
        cols = sidecar(p, site).get("Columns")
    rows, n = [], 0
    with opener(p) as f:
        rd = csv.reader(f, delimiter="," if ".csv" in p.name else "\t")
        head = cols or next(rd, [])
        for r in rd:
            n += 1
            if start < n <= start + limit:
                rows.append(r)
            elif n > start + limit and not count:
                return head, rows, None, True
    return head, rows, n, n > start + limit


def rows_html(head, rows, wide=None, cut=None):
    cols = head[:wide] if wide else head
    more = len(head) > len(cols)
    return ('<div class="wide"><table class="data"><thead><tr>'
            + "".join(f"<th>{E(c)}</th>" for c in cols) + ("<th>…</th>" if more else "")
            + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join(f"<td>{E(v[:cut] if cut else v)}</td>" for v in r[:wide])
                      + ("<td>…</td>" if more else "") + "</tr>" for r in rows)
            + "</tbody></table></div>")


def columns_html(head, meta, most=60):
    out = []
    for c in head[:most]:
        m = meta.get(c) if isinstance(meta.get(c), dict) else {}
        lv = m.get("Levels")
        lv = "; ".join(f"{k} = {v}" for k, v in lv.items()) if isinstance(lv, dict) else ""
        units = f' <span class="unit">{E(str(m["Units"]))}</span>' if m.get("Units") else ""
        out.append(f"<tr><th scope='row'>{E(c)}{units}</th><td>{E(str(m.get('Description', '')))}"
                   + (f'<div class="sub">{E(lv)}</div>' if lv else "") + "</td></tr>")
    known = any(isinstance(meta.get(c), dict) and meta[c].get("Description") for c in head)
    return (f'<details><summary>What the columns mean{"" if known else " (no descriptions provided)"}</summary>'
            f'<div class="wide"><table class="cols"><tbody>{"".join(out)}</tbody></table></div>'
            + (f'<p class="sub">{len(head) - most} more columns not shown.</p>' if len(head) > most else "")
            + "</details>")


# ------------------------------------------------------------ sections

def about(p, site):
    """(one line, docs page) for a folder."""
    r = site.rel(p)
    m = re.fullmatch(r"(?:derivatives/([^/]+)/)?(sub-\w+)/(ses-\w+)", r)
    if m and (not m[1] or not m[1].startswith("stimuli")):
        text = session_line(m[2], m[3], site)
        if text:
            return text, "session-schedule"
    return describe(r)


@functools.lru_cache(maxsize=256)
def _sessions(path, mtime):
    with open(path, newline="") as f:
        return {r["session_id"]: r.get("session_type", "") for r in csv.DictReader(f, delimiter="\t")
                if r.get("session_id")}


def session_line(sub, ses, site):
    """What a session was, from sub-##_sessions.tsv and sessions.json."""
    t = site.root / sub / f"{sub}_sessions.tsv"
    try:
        kind = _sessions(str(t), t.stat().st_mtime_ns).get(ses)
    except (OSError, csv.Error):
        return ""
    levels = (load_json(site.root / "sessions.json").get("session_type") or {}).get("Levels") or {}
    text = levels.get(kind, "")
    return text.rstrip(".") + "." if text else ""


def bold_tasks(session):
    tasks = collections.Counter()
    try:
        for e in os.scandir(session / "func"):
            m = re.search(r"_task-([A-Za-z0-9]+)_(?:.*_)?bold\.nii(\.gz)?$", e.name)
            if m:
                tasks[m[1]] += 1
    except OSError:
        pass
    return ", ".join(f"{t} ×{c}" if c > 1 else t for t, c in tasks.most_common(6))


def subfolders(p, dirs, site):
    if not dirs:
        return ""
    totals = site.totals.below(dirs) if site.totals else {}
    rows, last = [], None
    for d in dirs:
        n, b, whole = totals.get(d, (0, 0, False))
        more = "" if whole else "over "
        text, _ = about(d, site)
        r = site.rel(d)
        if re.fullmatch(r"sub-\w+", r):
            text = f"Raw data, {num(sum(1 for _ in d.glob('ses-*')), 'session')}."
        what = bold_tasks(d) if re.fullmatch(r"sub-\w+/ses-\w+", r) else ""
        says = E(text)
        if text and text == last and "ses-" not in d.name:
            says = '<span class="sub">as above</span>'
        last = text
        rows.append(f'<tr><td class="name">{a(site.url(d), E(d.name) + "/")}</td><td>{says}'
                    + (f'<div class="sub">{E(what)}</div>' if what else "")
                    + f'</td><td class="n">{more}{n:,}</td><td class="n">{more}{human(b)}</td></tr>')
    note = ""
    ver = load_json(site.root / "SHARE_VERSION.json").get("dataset_version")
    if ver and site.totals and site.totals.manifest.is_file():
        note = f"File counts and sizes are those of release {E(str(ver))}."
    table = ('<div class="wide"><table class="list"><thead><tr><th>Folder</th><th>What it is</th>'
             '<th class="n">Files</th><th class="n">Size</th></tr></thead>'
             f'<tbody>{"".join(rows)}</tbody></table></div>')
    return sec("Folders", _filterable(table, len(dirs)), note)


def _filterable(table, n):
    if n <= 40:
        return table
    return ('<div><input class="filter" type="search" placeholder="Filter by name" '
            f'aria-label="Filter by name">{table}</div>')


NICE = {"bold": "BOLD", "sbref": "single-band reference", "events": "events", "epi": "field map",
        "beh": "responses", "mask": "mask", "boldref": "reference image", "timeseries": "time series",
        "xfm": "transform", "dseg": "segmentation", "probseg": "tissue probability"}
STATS = {"z": "z", "t": "t", "effect": "effect size", "variance": "variance"}
PLAIN_EXTS = (".nii", ".nii.gz", ".gii", ".shape.gii", ".func.gii", ".surf.gii", ".label.gii", ".tsv",
              ".tsv.gz", ".csv")


def kind_of(ents, sx, ext):
    """The column a file belongs in: what it is, apart from which run."""
    bits = []
    if sx == "physio":
        bits.append("physio: " + ents.get("recording", ""))
    elif sx == "timeseries" and ents.get("desc") == "confounds":
        bits.append("confounds")
    elif sx == "xfm":
        to = "field map" if str(ents.get("to")).startswith("B0map") else ents.get("to")
        bits.append(f"transform, {ents.get('from')} to {to}")
    else:
        bits.append(NICE.get(sx, sx))
    if ents.get("space"):
        bits.append(ents["space"] + (f" res-{ents['res']}" if ents.get("res") else ""))
    elif sx in ("bold", "mask", "boldref") and ents.get("desc") in ("preproc", "brain", "coreg", "hmc"):
        bits.append("native space")
    if ents.get("hemi"):
        bits.append({"L": "left", "R": "right"}.get(ents["hemi"], ents["hemi"]))
    if ents.get("label"):
        bits.append(ents["label"])
    if ents.get("desc") and sx not in ("timeseries", "xfm") and ents["desc"] not in ("preproc", "brain"):
        bits.append(ents["desc"])
    if ext == ".json":
        bits.append("metrics" if sx in ("bold", "T1w", "T2w", "dwi") else "JSON")
    elif ext == ".html":
        bits.append("report")
    elif ext not in PLAIN_EXTS:
        bits.append(ext.lstrip("."))
    return ", ".join(b for b in bits if b)


def action(f, site, size=None):
    """The one thing to do with a file from the page, as a link, or ""."""
    tip = f"{f.name}  ({human(f.stat().st_size if size is None else size)})"
    view = site.view(f)
    if view:
        return a(view, "view", "view build", tip)
    if has(f.name, TABLES):
        return a(site.table(f), "table", "view quiet", tip)
    if has(f.name, OPENABLE):
        return a(site.url(f), "open", "view quiet", tip)
    return ""


def _told_apart(fs):
    """What to add to each file's label so that no two in one cell read the
    same: the entities that differ between them, else the whole name."""
    if len(fs) == 1:
        return [""]
    ents = [split(f.name)[0] for f in fs]
    differ = [k for k in dict.fromkeys(k for e in ents for k in e) if len({e.get(k) for e in ents}) > 1]
    extra = [" ".join(f"{k}-{e[k]}" for k in differ if k in e) for e in ents]
    if len(set(extra)) < len(fs):
        extra = [f.name for f in fs]
    return [f" ({x})" if x else "" for x in extra]


def matrix(files, site):
    """Runs (or contrast maps) against kinds of file, for BIDS-named files."""
    names = {f.name for f in files}
    maps = any("_statmap." in n for n in names)     # one row per map, one column per statistic
    keys = (("ses", "task", "run", "contrast", "space", "hemi", "desc") if maps
            else ("sub", "ses", "task", "acq", "dir", "run", "arm", "contrast"))
    stems = collections.Counter(n.split(".")[0] for n in names)
    images = {n.split(".")[0] for n in names if has(n, (".nii", ".nii.gz", ".gii"))}
    groups = collections.defaultdict(list)           # (row, kind) -> files
    for f in files:
        ents, sx, ext = split(f.name)
        if "sub" not in ents or not sx or (maps and sx != "statmap"):
            continue
        if ext == ".json" and stems[f.name.split(".")[0]] > 1:
            continue                                 # a sidecar goes with its file
        key = tuple(ents.get(k, "") for k in keys)
        kind = (STATS.get(ents.get("stat"), ents.get("stat", "map")) if maps else kind_of(ents, sx, ext))
        if maps and ext == ".json":
            kind += ", JSON"
        elif ext in TABLES and f.name.split(".")[0] in images:
            kind += ", table"                        # the table that goes with an image
        groups[key, kind].append(f)
    cells = {}
    for (key, kind), fs in groups.items():
        for f, extra in zip(fs, _told_apart(fs)):
            cells[key, kind + extra] = f
    rows, kinds = {k for k, _ in cells}, {k for _, k in cells}
    if len(cells) < 2:
        return ""
    varies = {k for i, k in enumerate(keys) if len({r[i] for r in rows}) > 1}

    def label(key):
        e = dict(zip(keys, key))
        if maps:
            hemi = {"L": "left", "R": "right"}.get(e["hemi"], e["hemi"])
            lead = " ".join(x for x in (e["ses"] and "ses" in varies and f"ses-{e['ses']}", e["task"],
                                        e["run"] and f"run-{e['run']}", e["contrast"]) if x)
            return ", ".join(x for x in (lead, f"{e['space']} {hemi}".strip(), e["desc"]) if x)
        out = [v if k in ("task", "contrast") else f"{k}-{v}" for k, v in e.items()
               if v and (k in varies or k in ("task", "contrast"))]
        return " ".join(out) or "this folder"

    def cell(key, kind):
        f = cells.get((key, kind))
        if f is None:
            return '<td class="c none" title="No such file">–</td>'
        do = action(f, site)
        if do:
            return f'<td class="c">{do}</td>'
        return f'<td class="c has" title="{E(f.name)}  ({human(f.stat().st_size)})"><span aria-label="present">●</span></td>'

    rk = sorted(rows)
    kk = sorted(kinds, key=lambda k: (k.split(",")[0] != "BOLD", k))
    flip = len(kk) > 9 and len(rk) < len(kk)
    heads, sides = (rk, kk) if flip else (kk, rk)
    top, side = (label, str) if flip else (str, label)
    body = "".join(f'<tr><th scope="row">{E(side(s))}</th>'
                   + "".join(cell(h, s) if flip else cell(s, h) for h in heads) + "</tr>" for s in sides)
    table = (f'<div class="wide fit"><table class="matrix"><thead><tr><th></th>'
             f'{"".join(f"<th>{E(top(h))}</th>" for h in heads)}</tr></thead><tbody>{body}</tbody></table></div>')
    table = _filterable(table, len(sides))
    if len(sides) > LONG:
        table = f"<details><summary>Show all {len(sides):,} rows</summary>{table}</details>"
    return sec("Contrast maps" if maps else "Runs and files", table,
               "Hover for the file name and size. A dash means that file does not exist. "
               "A dot is a file this page cannot show.")


SETTINGS = [("RepetitionTime", "TR", lambda v: f"{v:g} s"), ("EchoTime", "TE", lambda v: f"{v * 1000:g} ms"),
            ("SliceThickness", "Slice thickness", lambda v: f"{v:g} mm"),
            ("MultibandAccelerationFactor", "Multiband", lambda v: f"{v}×"),
            ("FlipAngle", "Flip angle", lambda v: f"{v:g}°"), ("PhaseEncodingDirection", "Phase encoding", str)]


def settings(files):
    js = [load_json(f) for f in files if re.search(r"_bold\.json$", f.name)
          and not re.search(r"_(space|desc)-", f.name)]
    js = [j for j in js if "RepetitionTime" in j]
    out = []
    for k, lab, fmt in SETTINGS:
        vals = {json.dumps(j.get(k)) for j in js} - {"null"}
        if not vals:
            continue
        try:
            v = fmt(json.loads(vals.pop())) if len(vals) == 1 else "varies by run"
        except (TypeError, ValueError):
            continue
        out.append(f"<div><dt>{lab}</dt><dd>{E(v)}</dd></div>")
    return sec("Scan settings", f'<dl class="facts">{"".join(out)}</dl>' if out else "",
               f"The same in all {len(js)} runs unless marked." if len(js) > 1 else "")


def tables(files, site, most=6):
    groups = {}
    # hidden files (a tool's working copy) stay in the file list only
    found = [f for f in files if has(f.name, (".tsv", ".csv")) and not f.name.startswith(".")]
    for f in found[:MANY]:               # each is opened for its header
        ents, sx, _ = split(f.name)
        try:
            with opener(f) as fh:
                head = fh.readline()
        except OSError:
            continue
        # confounds tables differ by a column or two between runs
        same = "" if "confounds" in f.name else head
        groups.setdefault((sx if ents else f.name, same), []).append(f)
    out = []
    for fs in list(groups.values())[:most]:
        f = fs[0]
        try:
            small = f.stat().st_size < COUNT_ROWS_BELOW
            head, rows, n, _ = read_table(f, site, count=small)
        except (OSError, csv.Error):
            continue
        private = PEOPLE.fullmatch(site.rel(f))
        like = "like it" if "confounds" in f.name else "with the same columns"
        title = a(site.table(f), E(f.name)) + (
            f' <span class="sub">and {len(fs) - 1} more {like}</span>' if len(fs) > 1 else "")
        label = "Show participants’ rows" if private else f"First {num(len(rows), 'row')}"
        facts = [num(n, "row")] if n is not None else []
        out.append(f'<article class="tbl"><h3>{title}</h3><p class="sub">{", ".join(facts + [num(len(head), "column")])}</p>'
                   f'<details{"" if private else " open"}><summary>{label}</summary>'
                   f"{rows_html(head, rows, 14, 60)}</details>{columns_html(head, sidecar(f, site))}</article>")
    if len(found) > MANY:
        out.append(f'<p class="sub">From the first {MANY} of {len(found):,} tables here. '
                   "The file list below has them all.</p>")
    elif len(groups) > most:
        out.append(f'<p class="sub">{num(len(groups) - most, "more kind")} of table in the file list below.</p>')
    return sec("Tables", "".join(out))


@functools.lru_cache(maxsize=4096)
def _codecs(path, mtime):
    """The codec tags in an MP4 or QuickTime header. Steps over the film data
    without reading it, whichever end of the file the header is at."""
    with open(path, "rb") as f:
        end = f.seek(0, os.SEEK_END)
        at = 0
        while at + 8 <= end:
            f.seek(at)
            head = f.read(16)
            size, kind = int.from_bytes(head[:4], "big"), head[4:8]
            if size == 1:
                size = int.from_bytes(head[8:16], "big")
            if kind == b"moov":
                f.seek(at)
                data = f.read(min(size or end - at, 1 << 26))
                return frozenset(re.findall(rb"avc1|avc3|vp09|av01|hvc1|hev1|apc[hnso]|ap4[hx]|mp4v", data))
            if size < 8:
                break
            at += size
    return frozenset()


def plays(f):
    """Can a browser play this video? ProRes, an editing format, never does."""
    if not has(f.name, (".mp4", ".mov")):
        return True
    try:
        return bool(_codecs(str(f), f.stat().st_mtime_ns) & {b"avc1", b"avc3", b"vp09", b"av01"})
    except OSError:
        return False


def media(files, site):
    out = ""
    silent = [f for f in files if has(f.name, VIDEO) and not plays(f)]
    files = [f for f in files if f not in silent]
    for word, exts, cls in (("image", IMAGES, "grid"), ("recording", AUDIO, "audio"), ("video", VIDEO, "audio")):
        fs = [f for f in files if has(f.name, exts)]
        if not fs:
            continue
        items = [_media_item(word, f, site.url(f)) for f in fs]
        tag = "div" if word == "image" else "ul"

        def block(xs):
            return f'<{tag} class="{cls}">{"".join(xs)}</{tag}>'

        k = SHOWN[word]
        rest = (f'<details><summary>Show the other {len(items) - k:,}</summary>{block(items[k:])}</details>'
                if len(items) > k else "")
        out += sec(num(len(fs), word), block(items[:k]) + rest)
    if silent:
        out += sec(num(len(silent), "video") + " for a desktop player",
                   '<p class="note">Browsers cannot play this format (usually ProRes). Open the files in a '
                   "player such as VLC or QuickTime.</p>")
    return out


def _media_item(word, f, url):
    name, src = E(f.name.rsplit(".", 1)[0]), E(url)
    if word == "image":
        return (f'<figure><a href="{src}"><img loading="lazy" alt="{name}" src="{src}"></a>'
                f"<figcaption>{name}</figcaption></figure>")
    tag = "audio" if word == "recording" else "video"
    return f'<li><span>{name}</span><{tag} controls preload="none" src="{src}"></{tag}></li>'


TREES = {"fmriprep": "Preprocessed", "fmriprep_v1": "Preprocessed", "glmsingle_tb": "Single-trial betas",
         "mriqc": "Quality metrics", "mriqc_v1": "Quality metrics", "nilearn_glm": "Contrast maps",
         "prf": "pRF maps"}


def related(p, site):
    """The same participant, session and data type in the other trees."""
    m = re.fullmatch(r"(?:derivatives/([^/]+)/)?(sub-\w+)(?:/(ses-\w+))?(?:/(\w+))?", site.rel(p))
    if not m:
        return ""
    tree, sub, ses, dt = m.groups()
    tail = "/".join(x for x in (sub, ses, dt) if x)
    deriv, out = Path(site.roots.deriv), []
    if tree and (site.root / tail).is_dir():
        out.append(("Raw data", a(site.url(site.root / tail), E(tail))))
    trees = sorted(d for d in deriv.iterdir() if d.is_dir()) if deriv.is_dir() else []
    for d in trees:
        c = d / tail
        if d.name != tree and c.is_dir() and site.url(c):
            out.append((TREES.get(d.name, d.name), a(site.url(c), E(tail))))
    if ses and dt in (None, "func"):
        q = sorted((deriv / default_mriqc(deriv)).glob(f"{sub}_{ses}_*_bold.html"))
        if q:
            short = [re.sub(r"^sub-[^_]+_ses-[^_]+_task-|_bold\.html$", "", x.name).replace("_", " ") for x in q]
            out.append(("MRIQC reports", " ".join(a(site.url(x), E(s), "view quiet", x.name)
                                                  for x, s in zip(q, short))))
    fp = deriv / default_variant(deriv)
    for name, lab in ((f"{sub}_{ses}_func.html", "fMRIPrep report"), (f"{sub}.html", "fMRIPrep report")):
        if (fp / name).is_file():
            out.append((lab, a(site.url(fp / name), "open report", "view quiet", name)))
            break
    return sec("The same scans elsewhere", '<dl class="rel">' + "".join(
        f"<div><dt>{E(k)}</dt><dd>{v}</dd></div>" for k, v in out) + "</dl>" if out else "")


def snippet(p, files, site):
    """Python that loads what is here. mmmget needs a catalog, so without one
    the code opens a file by its path, which always works."""
    r = site.rel(p)
    if site.roots.catalog_db and Path(site.roots.catalog_db).is_file():
        code = _mmmget_code(r, files)
        if code:
            return code
    for exts, imp, call in (((".nii", ".nii.gz"), "import nibabel as nib", "img = nib.load({})"),
                            ((".gii",), "import nibabel as nib", "img = nib.load({})"),
                            ((".tsv",), "import pandas as pd", 'df = pd.read_csv({}, sep="\\t")'),
                            ((".csv",), "import pandas as pd", "df = pd.read_csv({})"),
                            ((".parquet",), "import pandas as pd", "df = pd.read_parquet({})")):
        for f in files:
            if has(f.name, exts):
                return f"{imp}\n\n" + call.format(json.dumps(str(f), ensure_ascii=False))
    return ""


def _mmmget_code(r, files):
    m = re.fullmatch(r"(?:derivatives/([^/]+)/)?sub-(\w+)(?:/ses-(\w+))?(?:/(\w+))?", r)
    if not m:
        return ""
    tree, sub, ses, dt = m.groups()
    who = f'subject="{sub}"' + (f', session="{ses}"' if ses else "")
    if (not tree or tree.startswith("fmriprep")) and dt in (None, "func"):
        code = (f"import mmmget\n\nruns = mmmget.runs({who})                # preprocessed runs\n"
                'design = mmmget.confounds(runs[0], regime="base")   # nuisance regressors\n')
        return code if tree else code + f'raw = mmmget.files(dataset="raw", {who}, suffix="bold", ext=".nii.gz")'
    for f in files:
        ents, sx, ext = split(f.name)
        if "sub" in ents and ext in (".nii.gz", ".tsv"):
            extra = "".join(f', {k}="{ents[k]}"' for k in ("task", "stat", "desc") if k in ents)
            return (f'import mmmget\n\nmmmget.files(dataset="{tree or "raw"}", {who}{extra}, '
                    f'suffix="{sx}", ext="{ext}")')
    return ""


def readme(files):
    for f in files:
        if f.name in ("README", "README.md", "README.txt"):
            return sec("README", f'<details><summary>Read it here ({human(f.stat().st_size)})</summary>'
                       f'<pre class="readme">{E(f.read_text(errors="replace"))}</pre></details>')
    return ""


def listing(files, site):
    if not files:
        return ""
    rows = []
    if len(files) > 2 * MANY:            # a view link costs opening the sidecar
        site = replace(site, view=lambda p: "")
    for f in files:
        size = f.stat().st_size
        name = a(site.url(f), E(f.name)) if has(f.name, OPENABLE) or "." not in f.name else E(f.name)
        do = action(f, site, size) if has(f.name, TABLES) or not has(f.name, OPENABLE) else ""
        rows.append(f'<tr><td class="name">{name}</td><td class="c">{do}</td><td class="n">{human(size)}</td></tr>')
    body = (f'<details{" open" if len(files) <= 12 else ""}><summary>{"List it" if len(files) == 1 else "List them"}</summary>'
            + _filterable(f'<div class="wide"><table class="list files"><tbody>{"".join(rows)}</tbody></table></div>',
                          len(files) if len(files) > 12 else 0) + "</details>")
    return sec(f"All {num(len(files), 'file')}" if len(files) > 1 else "1 file", body)


# ------------------------------------------------------------ pages

def crumbs(p, site, last_links=False):
    r = site.rel(p)
    parts = [] if r == "." else r.split("/")
    out = [a(site.url(site.root), E(site.root.name)) if parts else E(site.root.name)]
    for i, x in enumerate(parts):
        end = i == len(parts) - 1 and not last_links
        out.append(E(x) if end else a(site.url(site.root / "/".join(parts[:i + 1])), E(x)))
    return " <i>/</i> ".join(out)


def contents(p):
    """(folders, files) shown for a folder."""
    def kind(c):                         # a broken link is neither
        return "d" if c.is_dir() else "f" if c.is_file() else ""

    found = sorted(c for c in p.iterdir() if c.name not in HIDDEN)
    if len(found) > 50:                  # each is a wait on the file system
        with ThreadPoolExecutor(16) as pool:
            kinds = list(pool.map(kind, found))
    else:
        kinds = [kind(c) for c in found]
    return tuple([c for c, k in zip(found, kinds) if k == want] for want in "df")


def folder_page(p, site, signature=""):
    p = Path(p)
    dirs, files = contents(p)
    r = site.rel(p)
    text, doc = about(p, site)
    meta, facts = load_json(p / "dataset_description.json"), []
    ver = load_json(p / "SHARE_VERSION.json").get("dataset_version")
    if ver:
        facts.append(f"Version {ver}")
    elif r != "." and meta.get("GeneratedBy"):
        g = meta["GeneratedBy"][0]
        facts.append(f"Made by {g.get('Name', '?')} {g.get('Version', '')}".strip())
    if dirs:
        facts.append(num(len(dirs), "folder"))
    if files:
        facts.append(f"{num(len(files), 'file')} here, {human(sum(f.stat().st_size for f in files))}")
    if not dirs and not files:
        facts.append("This folder is empty")
    views = site.folder_views(p)
    buttons = "".join(a(u, E(label), "view build") for label, u in views)
    body = [f'<p class="views">{buttons}</p>' if buttons else ""]
    for make in (lambda: subfolders(p, dirs, site), lambda: matrix(files, site), lambda: settings(files),
                 lambda: media(files, site), lambda: related(p, site), lambda: tables(files, site)):
        body.append(_safely(make))
    code = snippet(p, files, site)
    body += [sec("Load it in Python", f"<pre><code>{E(code)}</code></pre>" if code else ""),
             readme(files), listing(files, site)]
    lacking = site.lacking()             # known once every link above is drawn
    if lacking:
        body.insert(1, f'<p class="note lacking">{E(lacking)}</p>')
    title = meta.get("Name") if r == "." and meta.get("Name") else p.name
    head = (f'<header><nav aria-label="Folder path">{crumbs(p, site)}</nav><h1>{E(title)}</h1>'
            + (f'<p class="lead">{E(text)}</p>' if text else "")
            + f'<p class="meta">{E("  ·  ".join(facts))}'
            + (f'  ·  <a href="{DOCS}{doc}">Documentation</a>' if doc else "")
            + f'</p><p class="meta path">{E(str(p))}</p></header>')
    return _document(title, head + "".join(body), signature)


def _safely(make):
    """One malformed file must not take the whole page with it; say so instead."""
    try:
        return make()
    except Exception as exc:
        print(f"mmmview: a section of this page failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return sec("Something here could not be read", f'<p class="note">{E(type(exc).__name__)}: {E(str(exc))}</p>')


def table_page(p, start, site, signature=""):
    """One table's rows, ROWS_PER_PAGE at a time."""
    p = Path(p)
    start = max(0, start)
    size = p.stat().st_size
    head, rows, n, more = read_table(p, site, start, ROWS_PER_PAGE, count=size < COUNT_ROWS_BELOW)
    of = f" of {n:,}" if n is not None else ""
    nav = []
    if start:
        nav.append(a(f"{site.table(p)}&start={max(0, start - ROWS_PER_PAGE)}", "Earlier rows", "view"))
    if more:
        nav.append(a(f"{site.table(p)}&start={start + ROWS_PER_PAGE}", "Later rows", "view"))
    nav.append(a(site.url(p), "Download", "view quiet"))
    span = f"Rows {start + 1:,} to {start + len(rows):,}{of}" if rows else "No rows here"
    body = (f'<header><nav aria-label="Folder path">{crumbs(p, site)}</nav><h1>{E(p.name)}</h1>'
            f'<p class="meta">{span}  ·  {num(len(head), "column")}  ·  {human(size)}</p></header>'
            f'<p class="views">{"".join(nav)}</p>{columns_html(head, sidecar(p, site), 2000)}'
            f"<section>{rows_html(head, rows)}</section>")
    return _document(p.name, body, signature)


def message_page(title, text, back=""):
    """A plain answer in place of a server error."""
    link = f"<p>{a(back, 'Back to the folder')}</p>" if back else ""
    return _document(title, f'<header><h1>{E(title)}</h1><p class="lead">{E(text)}</p></header>{link}')


def _document(title, body, signature=""):
    return ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f"<title>{E(title)} · mmmview</title>{signature}<style>{CSS}</style></head>"
            f'<body><main class="page">{body}</main><script>{JS}</script></body></html>')


CSS = """
:root{--bg:#fafaf8;--card:#fff;--ink:#1b2024;--dim:#5d666e;--line:#dfe2e1;--acc:#0a6470;--tint:#e4f0f0;color-scheme:light dark}
@media(prefers-color-scheme:dark){:root{--bg:#14181a;--card:#1b2023;--ink:#e6e9ea;--dim:#9aa5ab;--line:#2e3538;--acc:#78c9d3;--tint:#1d3336}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,sans-serif}
.page{max-width:1120px;margin:0 auto;padding:24px 24px 80px}
nav{font-size:14px;color:var(--dim)}nav i{font-style:normal;opacity:.6}
h1{font-size:28px;line-height:1.2;margin:10px 0 6px;overflow-wrap:anywhere}
.lead{font-size:17px;max-width:68ch;margin:0 0 6px}.meta{color:var(--dim);margin:0;font-size:14px;white-space:pre-wrap}
section{margin-top:34px}h2{font-size:17px;margin:0 0 8px}h3{font-size:14px;margin:0;font-family:ui-monospace,monospace;font-weight:600;overflow-wrap:anywhere}
a{color:var(--acc)}.note,.sub{color:var(--dim);font-size:13px;margin:0 0 8px;font-family:system-ui,sans-serif;font-weight:400}
td .sub{margin:2px 0 0}
.wide{overflow-x:auto;border:1px solid var(--line);border-radius:6px;background:var(--card)}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:7px 12px;text-align:left;vertical-align:top;border-bottom:1px solid var(--line)}
tbody tr:last-child>*{border-bottom:0}thead th{font-size:13px;color:var(--dim);font-weight:500}
.name{font-family:ui-monospace,monospace;font-size:13px;white-space:nowrap}.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.fit{width:fit-content;max-width:100%}.matrix{width:auto}.matrix th{white-space:nowrap;font-weight:500}.matrix tbody th{position:sticky;left:0;background:var(--card);font-size:13px}
.matrix .c{text-align:center}.has span{color:var(--acc);font-size:11px}.none{color:var(--dim);opacity:.7}
.view{display:inline-block;font-size:13px;line-height:1.5;text-decoration:none;white-space:nowrap;border-radius:4px;border:1px solid var(--acc);background:var(--tint);color:var(--acc);padding:1px 9px}
.view:hover{background:var(--acc);color:var(--bg)}.view.quiet:not(:hover){background:none;border-color:var(--line)}.view.busy{opacity:.6;cursor:progress}
.views{display:flex;flex-wrap:wrap;gap:8px;margin:18px 0 0}.views .view{padding:5px 14px;font-size:14px}
.path{font:12px ui-monospace,monospace;overflow-wrap:anywhere;margin-top:4px}.files .c{width:1%}
:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.facts{display:flex;flex-wrap:wrap;gap:12px 32px;margin:0}.facts dt{color:var(--dim);font-size:13px}.facts dd{margin:0;font-size:16px}
.rel{margin:0}.rel>div{display:flex;gap:16px;padding:6px 0;border-bottom:1px solid var(--line)}.rel dt{flex:0 0 150px;color:var(--dim);font-size:14px}
.rel dd{margin:0;display:flex;flex-wrap:wrap;gap:6px;font-size:14px;min-width:0}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(130px,1fr));gap:10px}figure{margin:0}img{width:100%;aspect-ratio:1;object-fit:cover;border-radius:4px;display:block}
figcaption{font:11px ui-monospace,monospace;color:var(--dim);overflow-wrap:anywhere;margin-top:3px}
.audio{list-style:none;margin:0;padding:0;display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:6px 24px}
.audio li{display:flex;align-items:center;gap:10px}.audio li>span:first-child{flex:1;min-width:0;overflow-wrap:anywhere;font-size:14px}audio{height:32px;width:210px}video{width:260px;max-width:60%;border-radius:4px;background:#000}
.tbl{margin-bottom:22px}details{margin-top:6px}summary{cursor:pointer;color:var(--acc);font-size:14px;margin-bottom:6px}
.data{font-size:13px}.data td,.data th{white-space:nowrap;padding:5px 10px}.cols th{font:13px ui-monospace,monospace;white-space:nowrap}.unit{color:var(--dim)}
pre{margin:0;padding:14px 16px;background:var(--card);border:1px solid var(--line);border-radius:6px;overflow-x:auto;font:13px/1.55 ui-monospace,monospace}
.readme{white-space:pre-wrap}.filter{font:inherit;font-size:14px;padding:6px 10px;margin:4px 0 8px;width:min(360px,100%);border:1px solid var(--line);border-radius:4px;background:var(--card);color:var(--ink)}
@media(max-width:600px){.page{padding:16px 14px 60px}.rel>div{flex-direction:column;gap:2px}.rel dt{flex:none}.list .name{white-space:normal;overflow-wrap:anywhere}}
"""
JS = """
document.addEventListener('input',e=>{if(!e.target.matches('.filter'))return;const q=e.target.value.toLowerCase();
e.target.parentNode.querySelectorAll('tbody tr').forEach(r=>{r.hidden=!r.textContent.toLowerCase().includes(q)})});
document.addEventListener('click',e=>{const v=e.target.closest('a.build');if(!v||e.ctrlKey||e.metaKey||e.shiftKey)return;
if(v.classList.contains('busy')){e.preventDefault();return}v.dataset.label=v.textContent;v.textContent='building…';v.classList.add('busy')});
addEventListener('pageshow',()=>document.querySelectorAll('a.busy').forEach(v=>{v.textContent=v.dataset.label;v.classList.remove('busy')}));
"""
