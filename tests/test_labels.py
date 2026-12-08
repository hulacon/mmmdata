"""labels: task specs and ingest, on invented tasks, stimuli and raters.

The specs and the export are the examples in docs/repo/human-labels.md, so the
guide cannot drift from the code.
"""

import copy
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from labels import IngestError, SpecError, ingest, load_task, publish, read_ratings
from labels.__main__ import main

REPO = Path(__file__).resolve().parents[1]
GUIDE = (REPO / "docs" / "repo" / "human-labels.md").read_text(encoding="utf-8")
RATE, SEGMENT = re.findall(r"```toml\n(.*?)```", GUIDE, re.S)
EXPORT = json.loads(re.search(r"```json\n(.*?)```", GUIDE, re.S).group(1))
SEG, RAT = "example-segmentation", "example-rating"


@pytest.fixture
def site(tmp_path):
    """A labels directory holding both example tasks, and a registry."""
    reg = tmp_path / "registry"
    reg.mkdir()
    (reg / "movies.tsv").write_text("stimulus_id\tfile_s\nfilm-a\t100.4\nfilm-b\t60\nfilm-c\t\n")
    (reg / "shared1000.tsv").write_text("stimulus_id\npic-1\npic-2\n")
    labels = tmp_path / "labels"
    for task_id, toml, items in ((SEG, SEGMENT, "film-a\nfilm-b"), (RAT, RATE, "pic-1\npic-2")):
        d = labels / "tasks" / task_id / "0.1.0"
        d.mkdir(parents=True)
        (d / "task.toml").write_text(toml)
        (d / "items.tsv").write_text(f"stimulus_id\n{items}\n")
    return Site(tmp_path, labels, reg)


class Site:
    def __init__(self, tmp, labels, reg):
        self.tmp, self.labels, self.reg = tmp, labels, reg

    def spec(self, task_id, version="0.1.0"):
        return self.labels / "tasks" / task_id / version

    def edit(self, task_id, old, new):
        p = self.spec(task_id) / "task.toml"
        text = p.read_text()
        assert text.count(old) == 1
        p.write_text(text.replace(old, new))

    def load(self, task_id):
        return load_task(self.spec(task_id), self.reg)

    def export(self, rows, tasks=(SEG,), at="2000-01-02T00:00:00Z", **extra):
        p = self.tmp / "export.json"
        p.write_text(json.dumps({**EXPORT, "rows": rows, "tasks": list(tasks), "exported_at": at, **extra}))
        return p

    def ingest(self, rows, tasks=(SEG,), at="2000-01-02T00:00:00Z", extra=None, **kw):
        path = self.export(rows, tasks, at)
        path.write_text(json.dumps(json.loads(path.read_text()) | (extra or {})))
        return ingest(path, self.labels, self.reg, **kw)

    def read(self, task_id, **kw):
        return read_ratings(task_id, labels_dir=self.labels, **kw)

    def files(self):
        return sorted(str(p.relative_to(self.labels)) for p in self.labels.rglob("*")
                      if p.is_file() and "tasks" not in p.parts)


def seg(row_id, start, end, level="B", film="film-a", rater="r01", **answers):
    row = copy.deepcopy(EXPORT["rows"][0])
    text = {"label": "x"} if level == "B" else {"description": "x"}
    return row | dict(row_id=row_id, level=level, stimulus_id=film, rater_id=rater,
                      answers={"start": start, "end": end, **text, **answers})


def rate(row_id, pic="pic-1", rater="r01", **answers):
    row = copy.deepcopy(EXPORT["rows"][0])
    return row | dict(row_id=row_id, task_id=RAT, level="", stimulus_id=pic, rater_id=rater,
                      answers={"pleasant": 4, "setting": "indoors", **answers})


def problems(report):
    return {r["entry_id"]: r["problem"] for r in report.refused}


# --- specs -----------------------------------------------------------------

def test_guide_examples_are_valid(site):
    t = site.load(SEG)
    assert list(t.levels) == ["B", "C"] and t.levels["C"].within == "B"
    assert t.items == {"film-a": 100.4, "film-b": 60.0}
    assert site.load(RAT).levels[""].questions["comment"].required is False


@pytest.mark.parametrize("task_id, old, new, says", [
    (RAT, "required = false", "requird = false", "'requird' does not apply"),
    (RAT, 'tier         = "deid"', 'tier         = "identifiable"', "only deid"),
    (RAT, 'spec_version = "0.1.0"', 'spec_version = "1"', "major.minor.patch"),
    (RAT, 'task_id      = "example-rating"', 'task_id      = "../x"', "task_id"),
    (RAT, 'items        = "items.tsv"', 'items        = "../items.tsv"', "bare name"),
    (RAT, 'stimulus_set = "shared1000"', 'stimulus_set = "nope"', "no registry table"),
    (RAT, "min    = 1", "min    = 9", "min must be below max"),
    (RAT, 'type   = "int"', 'type   = "stars"', "type must be one of"),
    (RAT, '"outdoors", "can\'t tell"]', '"indoors"]', "different"),
    (RAT, "[questions.comment]", "[questions.rater_id]", "already has a column"),
    (SEG, 'within = "B"', 'within = "C"', "declared above"),
    (SEG, "[levels.B.questions.label]", "[levels.B.questions.start]", "built in"),
    (SEG, "\nmax_s = 45", "\nmax_s = -1", "positive"),
    (SEG, 'name   = "Steps"\n', "", "needs a name"),
    (RAT, 'title        = "Rating pictures"\n', "", "title"),
])
def test_bad_spec_is_refused(site, task_id, old, new, says):
    site.edit(task_id, old, new)
    with pytest.raises(SpecError, match=re.escape(says)):
        site.load(task_id)


def test_every_spec_problem_is_reported_at_once(site):
    site.edit(RAT, "min    = 1", "min    = 9")
    site.edit(RAT, 'spec_version = "0.1.0"', 'spec_version = "1"')
    with pytest.raises(SpecError) as e:
        site.load(RAT)
    assert str(e.value).count("\n  - ") == 2


@pytest.mark.parametrize("items, says", [
    ("film-z", "not a stimulus_id"), ("film-a\nfilm-a", "listed twice"), ("film-c", "no file_s"), ("", "no items")])
def test_items_must_be_registered_once_with_a_length(site, items, says):
    (site.spec(SEG) / "items.tsv").write_text(f"stimulus_id\n{items}\n")
    with pytest.raises(SpecError, match=says):
        site.load(SEG)


# --- publishing ------------------------------------------------------------

@pytest.fixture
def draft(site):
    d = site.tmp / "draft"
    d.mkdir()
    (d / "task.toml").write_text(SEGMENT.replace('"0.1.0"', '"0.2.0"'))
    (d / "items.tsv").write_text("stimulus_id\tmedia\nfilm-a\tfilms/a.mp4\nfilm-b\tfilms/b.webm\n")
    return d


def test_publish_freezes_the_spec_and_writes_the_form(site, draft):
    task, out = publish(draft, site.labels, site.reg)
    frozen = site.spec(SEG, "0.2.0")
    assert load_task(frozen, site.reg).sha256 == task.sha256
    assert (frozen / "task.toml").stat().st_mode & 0o222 == 0
    form = json.loads(out.read_text())
    assert [lv["name"] for lv in form["levels"]] == ["Events", "Steps"]
    assert form["items"][0] == {"stimulus_id": "film-a", "media": "films/a.mp4", "kind": "video", "length_s": 100.4}
    assert "held_out_for" not in form and "will test" not in out.read_text()


def test_published_version_is_final(site, draft):
    publish(draft, site.labels, site.reg)
    publish(draft, site.labels, site.reg)           # the same files: fine
    (draft / "items.tsv").write_text("stimulus_id\tmedia\nfilm-a\tfilms/a.mp4\n")
    with pytest.raises(SpecError, match="already published"):
        publish(draft, site.labels, site.reg)


@pytest.mark.parametrize("media, says", [
    ("", "no media file"), ("a.png", "no time to segment"), ("a.mov", "relative path"), ("../a.mp4", "relative path"),
    ("/a.mp4", "relative path"), ("https://example.org/a.mp4", "relative path")])
def test_publish_needs_playable_media_on_the_site(site, draft, media, says):
    (draft / "items.tsv").write_text(f"stimulus_id\tmedia\nfilm-a\t{media}\n")
    with pytest.raises(SpecError, match=says):
        publish(draft, site.labels, site.reg)
    assert not site.spec(SEG, "0.2.0").exists()


def test_answers_to_a_published_task_ingest(site, draft):
    assert main(["publish", str(draft), "--registry-dir", str(site.reg), "--labels-dir", str(site.labels)]) == 0
    assert not site.ingest([seg(1, 0, 9) | {"spec_version": "0.2.0"}]).refused


# --- rows ------------------------------------------------------------------

def test_guide_export_ingests(site):
    report = site.ingest(EXPORT["rows"])
    assert report.tasks == {SEG: 1} and not report.refused
    df = site.read(SEG)
    assert df.loc[0, ["rater_id", "stimulus_id", "start", "end", "label"]].tolist() == ["r01", "film-a", 0, 41, "Arrives"]
    assert df.loc[0, "recorded_at"] == "2000-01-01T10:00:00Z"


@pytest.mark.parametrize("row, says", [
    (seg(1, 5, 5), "before end"),
    (seg(1, -1, 5), "0 or later"),
    (seg(1, "0:05", 9), "numbers of seconds"),
    (seg(1, None, 9), "numbers of seconds"),
    (seg(1, True, 9), "numbers of seconds"),
    (seg(1, float("nan"), 9), "numbers of seconds"),
    (seg(1, 90, 102), "past the stimulus"),
    (seg(1, 0, 9, level="Z"), "levels"),
    (seg(1, 0, 9, film="film-c"), "items"),
    (seg(1, 0, 9, label="  "), "blank"),
    (seg(1, 0, 9, label="x" * 121), "over 120"),
    (seg(1, 0, 9, mood="calm"), "does not ask"),
    (seg(1, 0, 9) | {"spec_version": "9.9.9"}, "no spec with this version"),
    (seg(1, 0, 9) | {"spec_version": "../0.1.0"}, "no spec with this version"),
])
def test_bad_segment_is_refused_and_the_rest_go_in(site, row, says):
    report = site.ingest([row, seg(2, 10, 20)])
    assert says in problems(report)["1"]
    assert site.read(SEG)["entry_id"].tolist() == ["2"]
    assert says in (site.labels / "ratings" / SEG / "refused.tsv").read_text()


def test_last_segment_may_round_up_past_the_film(site):
    assert not site.ingest([seg(1, 0, 101)]).refused      # film-a is 100.4 s


@pytest.mark.parametrize("answers, says", [
    ({"pleasant": 0}, "below 1"), ({"pleasant": 8}, "above 7"), ({"pleasant": 4.5}, "whole number"),
    ({"pleasant": "4"}, "whole number"), ({"pleasant": True}, "whole number"), ({"pleasant": None}, "blank"),
    ({"setting": "Indoors"}, "choices"), ({"setting": ["indoors"]}, "choices"), ({"comment": 3}, "not text")])
def test_bad_rating_is_refused(site, answers, says):
    assert says in problems(site.ingest([rate(1, **answers)], [RAT]))["1"]


def test_answering_an_item_twice_refuses_both(site):
    report = site.ingest([rate(1), rate(2, pleasant=7), rate(3, pic="pic-2"), rate(4, rater="r02")], [RAT])
    assert set(problems(report)) == {"1", "2"}
    assert site.read(RAT)["entry_id"].tolist() == ["3", "4"]


def test_blanks_stay_blank_and_types_follow_the_spec(site):
    rows = [rate(1, comment="12"), rate(2, pic="pic-2"), rate(3, rater="r02", comment="NA")]
    site.ingest(rows, [RAT])
    df = site.read(RAT)
    assert df["pleasant"].tolist() == [4, 4, 4]
    assert df["comment"].isna().tolist() == [False, True, False]
    assert df["comment"].dropna().tolist() == ["12", "NA"]


@pytest.mark.parametrize("text", ['tab\there', 'line\nbreak', 'win\r\nbreak', 'lone\rreturn', 'a "quote"', '"', 'é ∆'])
def test_free_text_survives_the_table(site, text):
    site.ingest([rate(1, comment=text), rate(2, pic="pic-2", comment="after")], [RAT])
    assert site.read(RAT)["comment"].tolist() == [text, "after"]


# --- notes on whole segmentations ------------------------------------------

def notes(site, rows):
    return {(n["level"], n["note"]) for n in site.ingest(rows).notes[SEG]}


def test_complete_segmentation_has_no_notes(site):
    rows = [seg(1, 0, 40), seg(2, 40, 60), seg(3, 60, 100)]
    rows += [seg(10 + i, a, a + 10, level="C") for i, a in enumerate(range(0, 100, 10))]
    assert notes(site, rows) == set()


def test_odd_segmentations_are_noted_not_refused(site):
    rows = [seg(1, 5, 55), seg(2, 60, 80), seg(3, 75, 90), seg(4, 50, 62, level="C")]
    got = notes(site, rows)
    assert {("B", "starts at 5 s"), ("B", "gap 55-60 s"), ("B", "overlap 75-80 s"), ("B", "stops at 90 of 100.4 s"),
            ("B", "5-55 s is longer than 45 s"), ("C", "50-62 s is not inside one B segment")} <= got
    assert len(site.read(SEG, level="B")) == 3


def test_raters_and_films_are_noted_apart(site):
    # r02 and film-b each cover exactly what r01 left out of film-a.
    rows = [seg(1, 0, 20), seg(2, 40, 100), seg(3, 20, 40, rater="r02"), seg(4, 20, 40, film="film-b")]
    got = {(n["rater_id"], n["stimulus_id"]) for n in site.ingest(rows).notes[SEG] if n["note"] == "gap 20-40 s"}
    assert got == {("r01", "film-a")}


# --- the file as a whole ---------------------------------------------------

@pytest.mark.parametrize("change", [
    {"rater_id": "Jo Doe"}, {"rater_id": "jo@example.org"}, {"rater_id": "r01 "}, {"rater_id": None},
    {"email": "jo@example.org"}, {"row_id": "1"}, {"created_at": "1/2/2000 10:00 AM"},
    {"created_at": "2000-01-01T10:00:00"}, {"task_id": "other-task"}, {"answers": "{}"}, {"level": None}])
def test_malformed_row_stops_everything_without_echoing_it(site, change):
    with pytest.raises(IngestError) as e:
        site.ingest([seg(1, 0, 9) | change, seg(2, 10, 20)])
    assert "example.org" not in str(e.value) and "Doe" not in str(e.value)
    assert site.files() == []


@pytest.mark.parametrize("extra", [
    {"format": "x"}, {"format_version": 2}, {"exported_at": "yesterday"}, {"held_back": None},
    {"tasks": []}, {"tasks": ["../../x"]}, {"tasks": ["no-such-task"]}, {"exported_by": "Jo"}])
def test_malformed_export_stops_everything(site, extra):
    with pytest.raises(IngestError):
        site.ingest([], extra=extra)
    assert site.files() == []


def test_repeated_row_id_stops_everything(site):
    with pytest.raises(IngestError, match="appears 2 times"):
        site.ingest([seg(1, 0, 9), seg(1, 9, 20)])


def test_missing_labels_dir_is_an_error_not_a_new_directory(site):
    with pytest.raises(IngestError, match="labels_dir"):
        ingest(site.export([]), site.tmp / "typo", site.reg)
    assert not (site.tmp / "typo").exists()


def test_dry_run_writes_nothing(site):
    report = site.ingest([seg(1, 0, 9)], dry_run=True)
    assert report.tasks == {SEG: 1} and site.files() == []


# --- successive exports ----------------------------------------------------

def test_an_edit_replaces_and_every_export_is_kept(site):
    site.ingest([seg(1, 0, 9)])
    site.ingest([seg(1, 0, 12), seg(2, 12, 20)], at="2000-01-03T00:00:00Z")
    assert site.read(SEG)["end"].tolist() == [12, 20]
    assert len(list((site.labels / "exports").iterdir())) == 2


def test_same_export_twice_changes_nothing(site):
    site.ingest([seg(1, 0, 9)])
    before = {f: (site.labels / f).read_bytes() for f in site.files()}
    site.ingest([seg(1, 0, 9)])
    assert {f: (site.labels / f).read_bytes() for f in site.files()} == before


def test_vanished_rows_stop_the_ingest_unless_allowed(site):
    site.ingest([seg(1, 0, 9), seg(2, 9, 20)])
    with pytest.raises(IngestError, match=r"missing from this one \(2\)"):
        site.ingest([seg(1, 0, 9)], at="2000-01-03T00:00:00Z")
    assert len(site.read(SEG)) == 2
    site.ingest([seg(1, 0, 9)], at="2000-01-03T00:00:00Z", allow_removals=True)
    assert len(site.read(SEG)) == 1


def test_older_export_and_clashing_times_are_refused(site):
    site.ingest([seg(1, 0, 9)], at="2000-01-03T00:00:00Z")
    with pytest.raises(IngestError, match="later export"):
        site.ingest([seg(1, 0, 8)], at="2000-01-02T00:00:00Z")
    with pytest.raises(IngestError, match="same time"):
        site.ingest([seg(1, 0, 8)], at="2000-01-03T00:00:00Z")


def test_editing_a_used_spec_is_refused(site):
    site.ingest([seg(1, 0, 9)])
    site.edit(SEG, "max_length = 120", "max_length = 12")
    with pytest.raises(IngestError, match="changed after answers"):
        site.ingest([seg(1, 0, 9)], at="2000-01-03T00:00:00Z")


def test_one_bad_task_leaves_the_other_unwritten(site):
    site.edit(SEG, "\nmax_s = 45", "\nmax_s = -1")
    with pytest.raises(IngestError):
        site.ingest([seg(1, 0, 9), rate(2)], [RAT, SEG])
    assert site.files() == []


# --- reading ---------------------------------------------------------------

def test_versions_and_levels_are_never_pooled(site):
    new = site.spec(SEG, "0.2.0")
    new.mkdir()
    (new / "task.toml").write_text(SEGMENT.replace('"0.1.0"', '"0.2.0"'))
    (new / "items.tsv").write_text("stimulus_id\nfilm-a\n")
    site.ingest([seg(1, 0, 9), seg(2, 0, 9, level="C"), seg(3, 0, 9) | {"spec_version": "0.2.0"}])
    with pytest.raises(ValueError, match="more than one spec_version"):
        site.read(SEG)
    with pytest.raises(ValueError, match="more than one level"):
        site.read(SEG, spec_version="0.1.0")
    assert site.read(SEG, spec_version="0.1.0", level="C")["entry_id"].tolist() == ["2"]
    with pytest.raises(FileNotFoundError):
        site.read("never-run")


# --- command line ----------------------------------------------------------

def test_exit_status_says_what_happened(site, capsys):
    where = ["--registry-dir", str(site.reg)]
    both = where + ["--labels-dir", str(site.labels)]
    assert main(["check", str(site.spec(SEG)), *where]) == 0
    assert main(["ingest", str(site.export([seg(1, 0, 9)], held_back=3)), *both]) == 0
    assert "3 row(s) were held back" in capsys.readouterr().out
    later = dict(at="2000-01-03T00:00:00Z")
    assert main(["ingest", str(site.export([seg(1, 9, 9)], **later)), *both, "--dry-run"]) == 1
    assert main(["ingest", str(site.export([], **later)), *both]) == 2
    assert "nothing written" in capsys.readouterr().err
    site.edit(SEG, "\nmax_s = 45", "\nmax_s = -1")
    assert main(["check", str(site.spec(SEG)), *where]) == 2


def test_runs_as_a_module():
    r = subprocess.run([sys.executable, "-m", "labels", "--help"], cwd=REPO / "src" / "python",
                       capture_output=True, text=True)
    assert r.returncode == 0 and "ingest" in r.stdout
