"""Live folder pages (mmmview/folder/, and mmmview's server around them).

What must hold: no file is missing from its folder's page, nobody gets in
without the link, and nothing is written into raw data or a shared copy.
"""

import dataclasses
import gzip
import http.client
import json
import os
import re
import threading
import urllib.parse
from pathlib import Path

import numpy as np
import pytest

nib = pytest.importorskip("nibabel")

import mmmview  # noqa: E402
from mmmview.folder import page  # noqa: E402
from mmmview.folder.describe import DESCRIBE, describe  # noqa: E402
from mmmview.folder.server import Access  # noqa: E402
from mmmview import Opts, Roots, classify, resolve  # noqa: E402


def touch(path, text=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def image(path, shape=(4, 4, 3)):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.ones(shape, np.float32), np.eye(4)), path)
    return path


RUN = "sub-01_ses-01_task-x_run-01"


@pytest.fixture(autouse=True)
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv("MMMVIEW_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("BROWSER", "true")
    return tmp_path / "cache"


@pytest.fixture
def tree(tmp_path):
    """A small dataset: one raw session, its fMRIPrep output, a contrast map."""
    t = tmp_path / "ds"
    touch(t / "dataset_description.json", json.dumps({"Name": "A study"}))
    touch(t / "participants.tsv", "participant_id\tage\nsub-01\t99\n")
    touch(t / "sessions.json", json.dumps(
        {"session_type": {"Levels": {"loc": "Localizer tasks"}}}))
    touch(t / "sub-01" / "sub-01_sessions.tsv", "session_id\tsession_type\nses-01\tloc\n")
    f = t / "sub-01" / "ses-01" / "func"
    image(f / f"{RUN}_bold.nii.gz", (4, 4, 3, 5))
    touch(f / f"{RUN}_bold.json", json.dumps({"RepetitionTime": 1.5, "Columns": []}))
    image(f / f"{RUN}_sbref.nii.gz")
    touch(f / f"{RUN}_events.tsv", "onset\tduration\n0\t1\n2\t1\n")
    touch(t / "task-x_events.json", json.dumps({"onset": {"Description": "when it began"}}))
    for rec in ("pulse", "respiratory"):
        with gzip.open(f / f"{RUN}_recording-{rec}_physio.tsv.gz", "wt") as fh:
            fh.write("11\n12\n")
        touch(f / f"{RUN}_recording-{rec}_physio.json", json.dumps({"Columns": [rec]}))
    fp = t / "derivatives" / "fmriprep"
    image(fp / "sub-01" / "anat" / "sub-01_desc-preproc_T1w.nii.gz")
    image(fp / "sub-01" / "ses-01" / "func" / f"{RUN}_desc-coreg_boldref.nii.gz")
    image(t / "derivatives" / "glm" / "sub-01" / "sub-01_space-T1w_contrast-aVsB_stat-z_statmap.nii.gz")
    return t


@pytest.fixture
def roots(tree):
    return Roots(deriv=tree / "derivatives", bids=tree)


@pytest.fixture
def serve(roots):
    """start(access=None) -> port, for a server over the tree."""
    started = []

    def start(access=None, root=None, rts=None):
        rts = rts or roots
        srv = mmmview.make_server(root or rts.bids, rts, Opts(), port=0, access=access)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        started.append(srv)
        return srv.server_address[1]
    yield start
    for srv in started:
        srv.shutdown()
        srv.server_close()


def ask(port, path, method="GET", **headers):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request(method, path, headers=headers)
    r = c.getresponse()
    body = r.read().decode(errors="replace")
    c.close()
    return r.status, dict(r.getheaders()), body


def snapshot(root):
    return sorted((str(p.relative_to(root)), p.stat().st_mtime_ns) for p in root.rglob("*"))


# ------------------------------------------------------------ the page

def test_every_file_is_on_its_folders_page(tree, serve):
    d = tree / "sub-01" / "ses-01" / "func"
    touch(d / "odd one & <b>.txt")
    _, _, html = ask(serve(), "/sub-01/ses-01/func")
    import html as h
    for f in d.iterdir():
        assert h.escape(f.name) in html
    assert "<b>.txt" not in html


def test_runs_table_never_hides_a_file_behind_another(tree, serve):
    _, _, html = ask(serve(), "/sub-01/ses-01/func")
    table = html.split("Runs and files")[1].split("</section>")[0]
    for what in ("recording-pulse_physio.tsv.gz", "recording-respiratory_physio.tsv.gz",
                 "_bold.nii.gz", "_sbref.nii.gz", "_events.tsv"):
        assert what in table


def test_same_kind_twice_gets_two_cells(tree, roots):
    fs = [touch(tree / "x" / f"sub-01_task-x_odd-{i}_bold.nii.gz") for i in (1, 2)]
    site = page.Site(tree, roots, str, str)
    html = page.matrix(fs, site)
    assert all(f.name in html for f in fs)


def test_files_in_one_cell_are_told_apart_by_what_differs(tree, roots):
    d = tree / "y"
    fs = [touch(d / f"sub-01_task-x_run-{i}_space-T1w_desc-B_betas{e}")
          for i in (1, 2) for e in (".nii.gz", ".tsv", ".json")]
    fs += [touch(d / f"sub-01_hemi-L_{n}curv.shape.gii") for n in ("", "desc-preproc_")]
    html = page.matrix(fs, page.Site(tree, roots, str, str))
    heads = re.findall(r"<th>([^<]*)</th>", html)
    assert heads == ["", "betas, T1w, B", "betas, T1w, B, table", "curv, left", "curv, left (desc-preproc)"]


def test_a_long_runs_table_is_folded(tree, roots):
    fs = [touch(tree / "z" / f"sub-01_task-x_run-{i:03}_bold.html") for i in range(page.LONG + 1)]
    assert f"Show all {len(fs)} rows" in page.matrix(fs, page.Site(tree, roots, str, str))


def test_session_folder_says_what_the_session_was(serve):
    _, _, html = ask(serve(), "/sub-01")
    assert "Localizer tasks." in html and "Raw data for one participant" in html


def test_participant_rows_are_behind_a_click(serve):
    _, _, html = ask(serve(), "/")
    tbl = html.split('<article class="tbl">')[1]
    assert "participants.tsv" in tbl and "Show participants" in tbl
    assert "<details open>" not in tbl.split("</article>")[0]


def test_table_page_shows_rows_and_inherited_column_meanings(serve):
    q = urllib.parse.quote(f"sub-01/ses-01/func/{RUN}_events.tsv")
    status, _, html = ask(serve(), f"/__table?path={q}")
    assert status == 200 and "when it began" in html and "Rows 1 to 2 of 2" in html


def test_physio_columns_come_from_the_sidecar(serve):
    q = urllib.parse.quote(f"sub-01/ses-01/func/{RUN}_recording-pulse_physio.tsv.gz")
    _, _, html = ask(serve(), f"/__table?path={q}")
    assert "<th>pulse</th>" in html and "<td>11</td>" in html


def test_table_pages_continue(tree, serve):
    touch(tree / "long.tsv", "n\n" + "\n".join(f"r{i}" for i in range(450)) + "\n")
    port = serve()
    _, _, html = ask(port, "/__table?path=long.tsv&start=200")
    assert "<td>r200</td>" in html and "<td>r399</td>" in html and "<td>r400</td>" not in html
    assert "start=400" in html and "start=0" in html


@pytest.mark.parametrize("path", ["../x.tsv", "/etc/passwd", "dataset_description.json"])
def test_table_page_refuses_other_paths(serve, path):
    assert ask(serve(), "/__table?path=" + urllib.parse.quote(path))[0] in (403, 404)


def test_names_with_url_characters_round_trip(tree, serve):
    name = "a b#c%41&d.tsv"
    touch(tree / "odd dir%" / name, "col\nvalue-here\n")
    port = serve()
    _, _, html = ask(port, "/" + urllib.parse.quote("odd dir%"))
    import html as h
    link = h.unescape(re.search(r'href="(/__table[^"]+)"', html)[1])
    assert "value-here" in ask(port, link)[2]


def test_one_bad_file_does_not_take_the_page(tree, serve):
    touch(tree / "sub-01" / "ses-01" / "func" / f"{RUN}_desc-bad_bold.json", "{not json")
    (tree / "sub-01" / "broken.tsv").symlink_to(tree / "nowhere")
    port = serve()
    assert ask(port, "/sub-01/ses-01/func")[0] == 200
    assert ask(port, "/sub-01")[0] == 200


def test_totals_come_from_the_manifest_else_a_walk(tree):
    d = tree / "sub-01"
    n, size, whole = page.Totals(tree).below([d])[d]
    files = [p for p in d.rglob("*") if p.is_file()]
    assert (n, size, whole) == (len(files), sum(p.stat().st_size for p in files), True)
    with gzip.open(tree / "SHARE_MANIFEST.tsv.gz", "wt") as f:
        f.write("path\tsize\tmodified\nsub-01/a\t5\tx\nsub-01/ses-01/b\t7\tx\nsub-010/c\t9\tx\n")
    assert page.Totals(tree).below([d])[d] == (2, 12, True)


def test_only_videos_a_browser_plays_get_a_player(tree, roots):
    def film(name, tag, moov_last):
        f = tree / "films" / name
        f.parent.mkdir(exist_ok=True)

        def atom(kind, body):
            return (len(body) + 8).to_bytes(4, "big") + kind + body
        parts = [atom(b"ftyp", b"qt  "), atom(b"moov", b"..stsd" + tag), atom(b"mdat", b"\0" * 64)]
        if moov_last:
            parts[1:] = parts[:0:-1]
        f.write_bytes(b"".join(parts))
        return f
    fs = [film("good.mov", b"avc1", True), film("edit.mov", b"apch", False), film("edit2.mov", b"apch", True)]
    touch(tree / "films" / "broken.mp4", "x")
    html = page.media(fs + [tree / "films" / "broken.mp4"], page.Site(tree, roots, str, str))
    assert html.count("<video") == 1 and "good.mov" in html
    assert "3 videos for a desktop player" in html


def test_one_large_folder_does_not_use_up_the_counting_time(tree, monkeypatch):
    for d in "abc":
        touch(tree / "many" / d / "deep" / "x.txt", "12345")
    monkeypatch.setattr(page, "WALK_BUDGET", 0.0)
    ds = sorted((tree / "many").iterdir())
    assert all(v[0] == 1 for v in page.Totals(tree).below(ds).values())


def test_a_folder_of_very_many_tables_says_it_sampled(tree, roots, monkeypatch):
    monkeypatch.setattr(page, "MANY", 2)
    fs = [touch(tree / "w" / f"t{i}.csv", f"c{i}\n1\n") for i in range(5)]
    site = page.Site(tree, roots, str, str, view=lambda p: pytest.fail("opened a sidecar"))
    assert "first 2 of 5 tables" in page.tables(fs, site)
    assert all(f.name in page.listing(fs, site) for f in fs)


def test_every_description_names_a_docs_page_and_a_folder():
    for pattern, text, doc in DESCRIBE:
        assert text.endswith(".") and doc
        re.compile(pattern)
    assert describe("derivatives/fmriprep")[0] == describe("derivatives/fmriprep_v1")[0] != ""
    assert describe("no/such/folder") == ("", None)


# ------------------------------------------------------------ the link

@pytest.mark.parametrize("method,path", [
    ("GET", "/"), ("GET", "/participants.tsv"), ("HEAD", "/participants.tsv"), ("GET", "/sub-01"),
    ("GET", "/__table?path=participants.tsv"), ("GET", "/__build?path=derivatives/glm/sub-01"),
    ("GET", "/__status?page=/x"), ("POST", "/__refresh?page=/x"), ("GET", "/?key=wrong"),
    ("GET", "/?key="), ("GET", "/__cache/x")])
def test_nothing_is_served_without_the_link(serve, method, path):
    status, headers, body = ask(serve(Access()), path, method, **{"X-mmmview": "1"})
    assert status == 403 and "Set-Cookie" not in headers
    assert "99" not in body and "A study" not in body


def test_the_link_sets_a_cookie_and_drops_the_key(serve):
    access = Access()
    port = serve(access)
    status, headers, _ = ask(port, f"/sub-01?key={access.key}&a=b")
    assert (status, headers["Location"]) == (303, "/sub-01?a=b")
    cookie = headers["Set-Cookie"]
    assert "HttpOnly" in cookie and "SameSite=Lax" in cookie and access.key not in cookie
    status, headers, _ = ask(port, "/sub-01", Cookie=cookie.split(";")[0])
    assert status == 200 and headers["Referrer-Policy"] == "no-referrer"


def test_the_link_opened_here_works_once(serve):
    access = Access()
    port = serve(access)
    once = access.link("/", once=True)
    assert access.key not in once
    assert [ask(port, once)[0] for _ in range(2)] == [303, 403]
    assert ask(port, access.link("/"))[0] == 303


def test_the_link_cannot_redirect_to_another_site(serve):
    access = Access()
    _, headers, _ = ask(serve(access), f"//example.org/x?key={access.key}")
    assert headers["Location"] == "/example.org/x"


def test_the_key_stays_out_of_the_log(serve, capsys):
    access = Access()
    ask(serve(access), f"/?key={access.key}")
    err = capsys.readouterr().err
    assert "key=..." in err and access.key not in err


def test_the_commands_always_use_a_key(roots, tree, monkeypatch, capsys):
    seen = []
    monkeypatch.setattr(mmmview, "load_roots", lambda *_: roots)
    monkeypatch.setattr(mmmview._Server, "serve_forever", lambda self: seen.append(self.mmm_access))
    opened = []
    monkeypatch.setattr(mmmview, "open_url", opened.append)
    assert mmmview.serve_main([str(tree), "--port", "0"]) == 0
    assert mmmview.browse_live(tree / "sub-01", roots, Opts()) == 0
    assert len(seen) == 2 and all(isinstance(x, Access) for x in seen)
    out = capsys.readouterr().out
    assert all(x.key in out for x in seen)
    assert "/sub-01?key=" in opened[1] and seen[1].key not in opened[1]


# ------------------------------------------------------------ where views go

def stat_map(tree):
    return next((tree / "derivatives" / "glm").rglob("*statmap.nii.gz"))


def plan_for(path, roots):
    return resolve(classify(path)[0], roots, Opts())


def test_derivatives_keep_their_viz_dir(tree, roots):
    assert plan_for(stat_map(tree), roots).out.parent == tree / "derivatives/glm/sub-01/viz"


def test_raw_data_is_never_written_to(tree, roots, cache):
    plan = plan_for(tree / "sub-01/ses-01/func" / f"{RUN}_sbref.nii.gz", roots)
    assert cache in plan.out.parents


def test_a_read_only_tree_is_not_written_to(tree, roots, cache, monkeypatch):
    monkeypatch.setattr(mmmview.os, "access", lambda *a: False)
    assert cache in plan_for(stat_map(tree), roots).out.parents


@pytest.mark.parametrize("mark", mmmview.SHARE_MARKS)
def test_building_a_view_leaves_a_shared_copy_untouched(tree, roots, serve, cache, mark):
    touch(tree / mark, "{}")
    before = snapshot(tree)
    port = serve()
    rel = urllib.parse.quote(str(stat_map(tree).relative_to(tree)))
    status, headers, _ = ask(port, f"/__build?path={rel}")
    assert status == 303 and headers["Location"].startswith("/__cache/")
    status, _, body = ask(port, headers["Location"])
    assert status == 200 and "aVsB" in body
    assert snapshot(tree) == before
    assert cache.stat().st_mode & 0o077 == 0


def test_the_command_opens_a_shipped_view(tree, roots, monkeypatch, capsys, cache):
    monkeypatch.setattr(mmmview, "load_roots", lambda *_: roots)
    out = touch(plan_for(stat_map(tree), roots).out, "as shipped")
    touch(tree / "SHARE_VERSION.json", "{}")
    before = snapshot(tree)
    assert mmmview.main([str(stat_map(tree)), "--no-open"]) == 0
    assert f"current {out}" in capsys.readouterr().out
    assert snapshot(tree) == before and not cache.exists()


def test_a_served_folder_of_maps_offers_its_own_view(tree, serve):
    port = serve(root=stat_map(tree).parent)
    _, _, html = ask(port, "/")
    button = re.search(r'href="([^"]+)" class="view build">View the map', html)[1]
    assert ask(port, button)[0] == 303


def test_an_existing_cache_folder_keeps_its_permissions(cache):
    cache.mkdir()
    cache.chmod(0o755)
    mmmview.make_cache()
    assert cache.stat().st_mode & 0o777 == 0o755


def test_a_shared_copys_own_view_is_used_as_it_is(tree, roots):
    out = plan_for(stat_map(tree), roots).out
    touch(out, "as shipped")
    touch(tree / "SHARE_VERSION.json", "{}")
    plan = plan_for(stat_map(tree), roots)
    assert mmmview.render(plan) == (out, False)
    assert out.read_text() == "as shipped"


def test_a_cached_index_is_named_for_its_folder(tree, serve):
    touch(tree / "SHARE_VERSION.json", "{}")
    image(tree / "derivatives/glm/sub-01/sub-01_space-T1w_task-y_stat-z_statmap.nii.gz")
    port = serve()
    status, headers, _ = ask(port, "/__build?path=derivatives/glm/sub-01")
    assert status == 303 and "/index.html#" in headers["Location"]
    body = ask(port, headers["Location"].split("#")[0])[2]
    assert "<title>sub-01 " in body and "mmm-fresh" not in body.split("<body>")[1]


def test_the_cache_route_cannot_leave_the_cache(serve):
    assert ask(serve(), "/__cache/../../etc/passwd")[0] == 403


def test_a_path_in_a_shared_copy_reads_that_copy(tree, monkeypatch, tmp_path):
    lab = Roots(deriv=tmp_path / "lab" / "derivatives", bids=tmp_path / "lab")
    monkeypatch.setattr(mmmview, "load_roots", lambda *_: lab)
    assert mmmview.roots_for(tree / "sub-01").bids == tmp_path / "lab"
    touch(tree / ".mmmdata-share")
    got = mmmview.roots_for(tree / "sub-01")
    assert (got.bids, got.deriv) == (tree, tree / "derivatives")


def test_served_root_is_the_dataset_however_it_is_named(tree, roots, tmp_path):
    assert mmmview.serving_root(tree / "sub-01", roots) == (tree, tree / "sub-01")
    (tmp_path / "alias").symlink_to(tree)
    assert mmmview.serving_root(tmp_path / "alias/sub-01", roots) == (tree, tree / "sub-01")
    (tmp_path / "loose").mkdir()
    assert mmmview.serving_root(tmp_path / "loose", roots)[0] == tmp_path / "loose"


# ------------------------------------------------------------ what is offered

def test_an_image_is_shown_as_itself(tree, roots):
    plan = plan_for(tree / "derivatives/fmriprep/sub-01/anat/sub-01_desc-preproc_T1w.nii.gz", roots)
    assert plan.display == [] and plan.inputs["underlay"].name.endswith("T1w.nii.gz")
    out, built = mmmview.render(plan)
    assert built and out.is_file()


def test_a_whole_run_is_not_offered_or_built(tree, serve, monkeypatch):
    monkeypatch.setattr(mmmview, "VIEW_MAX_BYTES", 4 * 4 * 4 * 3 * 4)
    port = serve()
    _, _, html = ask(port, "/sub-01/ses-01/func")
    assert "_sbref.nii.gz" in html and "__build?path=sub-01/ses-01/func/" + RUN + "_sbref" in html
    assert "__build?path=sub-01/ses-01/func/" + RUN + "_bold" not in html
    status, _, body = ask(port, f"/__build?path=sub-01/ses-01/func/{RUN}_bold.nii.gz")
    assert status == 422 and "too large" in body


def test_surface_sizes_are_judged_without_opening_the_file(tree, roots, monkeypatch):
    gii = touch(tree / "derivatives/glm/sub-01/sub-01_hemi-L_space-fsnative_stat-z_statmap.func.gii", "x" * 500)
    surf = tree / "derivatives/fmriprep/sourcedata/freesurfer/sub-01/surf"
    touch(surf / "lh.inflated")
    monkeypatch.setattr(nib, "load", lambda *a: pytest.fail("opened a surface file"))
    assert mmmview.offered_plans(gii, roots, Opts())
    monkeypatch.setattr(mmmview, "VIEW_MAX_BYTES", 400)
    assert not mmmview.offered_plans(gii, roots, Opts())


def test_cifti_is_not_taken_for_a_volume(tree, roots):
    c = touch(tree / "derivatives/glm/sub-01/sub-01_space-fsLR_stat-z_statmap.dscalar.nii")
    with pytest.raises(mmmview.Unplaceable, match="wb_view"):
        classify(c)
    assert c not in [m for t in classify(c.parent) for m in t.maps]


def test_offering_a_view_never_reads_the_data(tree, roots, monkeypatch):
    monkeypatch.setattr(mmmview, "_sha", lambda p: pytest.fail(f"hashed {p}"))
    assert mmmview.offered_plans(stat_map(tree), roots, Opts())


def test_a_dashboard_is_offered_only_where_its_tool_is(tree, roots, monkeypatch):
    csv_ = touch(tree / "derivatives/stimuli_features/set/m.csv", "stimulus_id,a\nx,1\n")
    touch(csv_.with_name("m.meta.json"), json.dumps({"extractor": "word2psy"}))
    monkeypatch.setattr(mmmview.shutil, "which", lambda *_: None)
    assert mmmview.offered_plans(csv_, roots, Opts()) == []
    monkeypatch.setattr(mmmview.shutil, "which", lambda *_: "/bin/word2psy")
    assert mmmview.offered_plans(csv_, roots, Opts())


def word2psy_table(tree, name="m"):
    csv_ = touch(tree / f"derivatives/stimuli_features/set/{name}.csv", "stimulus_id,a\nx,1\n")
    touch(csv_.with_name(f"{name}.meta.json"), json.dumps({"extractor": "word2psy"}))
    return csv_


def test_a_page_says_which_tool_its_dashboards_need(tree, serve, monkeypatch):
    word2psy_table(tree, "m")
    word2psy_table(tree, "n")
    monkeypatch.setattr(mmmview.shutil, "which", lambda *_: None)
    port = serve()
    _, _, html = ask(port, "/derivatives/stimuli_features/set")
    assert "2 dashboards here need word2psy" in html
    assert "git+https://github.com/hulacon/word2psy" in html
    assert "/__table?path=" in html                 # the rows still open
    monkeypatch.setattr(mmmview.shutil, "which", lambda name, *_: f"/bin/{Path(name).name}")
    _, _, html = ask(port, "/derivatives/stimuli_features/set")
    assert "need word2psy" not in html and "__build?path=" in html


def test_the_command_names_the_missing_tool(tree, roots, monkeypatch):
    plan = mmmview.resolve(mmmview.view_targets(word2psy_table(tree))[0], roots, Opts())
    monkeypatch.setattr(mmmview.shutil, "which", lambda *_: None)
    with pytest.raises(mmmview.RenderError) as err:
        mmmview.render(plan)
    msg = str(err.value)
    assert "word2psy is not installed here" in msg
    assert 'pip install "word2psy @ git+https://github.com/hulacon/word2psy"' in msg
    assert "Errno" not in msg


def test_an_absent_configured_env_falls_back_to_path(tree, roots, tmp_path, monkeypatch):
    """Off the cluster the packaged config still names the lab's env; a tool
    installed in the user's own environment must still be found."""
    roots = dataclasses.replace(roots, stimfeat_env=tmp_path / "no-such-env")
    monkeypatch.setattr(mmmview.shutil, "which",
                        lambda name, *_: "/opt/bin/word2psy"
                        if name in ("word2psy", "/opt/bin/word2psy") else None)
    plans = mmmview.offered_plans(word2psy_table(tree), roots, Opts())
    assert plans and plans[0].command[0] == "/opt/bin/word2psy"


def test_stimfeat_inside_a_shared_copy_lists_that_copy(tree, roots, tmp_path, monkeypatch, capsys):
    copy = tmp_path / "copy"
    touch(copy / ".mmmdata-share")
    word2psy_table(copy, "m")
    monkeypatch.setattr(mmmview, "load_roots", lambda *_: dataclasses.replace(
        roots, deriv=tmp_path / "lab" / "derivatives", bids=tmp_path / "lab"))
    monkeypatch.chdir(copy / "derivatives")
    assert mmmview.stimfeat_main([]) in (0, None)
    out = capsys.readouterr().out
    assert out.startswith("set ") and str(copy) in out


@pytest.fixture
def copy_with_glm_and_prf(tree, roots, tmp_path, monkeypatch):
    """A shared copy holding a GLM tree and a pRF tree, entered from a
    terminal whose config names another dataset."""
    copy = tmp_path / "copy"
    touch(copy / ".mmmdata-share")
    glm = copy / "derivatives" / "nilearn_glm"
    name = "sub-01_task-x_space-T1w_contrast-aVsB_stat-z_desc-AR1_statmap.nii.gz"
    image(glm / "sub-01" / "func" / name)
    touch(glm / "maps.tsv", "subject\tsession\ttask\trun\themi\tspace\tres\tcontrast\tstat\tdesc\tpath\n"
          f"01\t\tx\t\t\tT1w\t\taVsB\tz\tAR1\tsub-01/func/{name}\n")
    image(copy / "derivatives" / "prf" / "sub-01" / "sub-01_space-T1w_desc-r2_prf.nii.gz")
    monkeypatch.setattr(mmmview, "load_roots", lambda *_: dataclasses.replace(
        roots, deriv=tmp_path / "lab" / "derivatives", bids=tmp_path / "lab"))
    monkeypatch.chdir(copy / "derivatives")
    return copy


def test_glm_inside_a_shared_copy_lists_that_copy(copy_with_glm_and_prf, capsys):
    assert mmmview.glm_main([]) == 0
    out = capsys.readouterr().out
    assert "sub-01" in out and str(copy_with_glm_and_prf) in out


def test_prf_inside_a_shared_copy_lists_that_copy(copy_with_glm_and_prf, capsys):
    assert mmmview.prf_main([]) == 0
    out = capsys.readouterr().out
    assert out.startswith("sub-01") and str(copy_with_glm_and_prf) in out


@pytest.mark.parametrize("name,drawn", [
    ("loudness_frames", True), ("transcribe_transcript", True), ("beats_beats", False),
    ("transcribe_transcript_words", False), ("ebind_audio_frames", False)])
def test_audio_tables_aud2psy_cannot_draw_open_as_tables(tree, roots, serve, monkeypatch, name, drawn):
    d = tree / "derivatives/stimuli_features/film"
    touch(d / f"{name}.csv", "stimulus_id,time\nx,1\n")
    touch(d / f"{name.rpartition('_')[0].removesuffix('_transcript')}.meta.json",
          json.dumps({"extractor": "aud2psy"}))
    monkeypatch.setattr(mmmview.shutil, "which", lambda *_: "/bin/aud2psy")
    _, _, html = ask(serve(), "/derivatives/stimuli_features/film")
    assert (f"__build?path=derivatives/stimuli_features/film/{name}.csv" in html) is drawn
    assert "/__table?path=" in html


def test_a_failed_build_gives_the_tools_own_reason(tree, serve, monkeypatch):
    def fail(plan, *a, **k):
        raise mmmview.RenderError("tool --flag file\nerror: nothing to draw")
    monkeypatch.setattr(mmmview, "render", fail)
    rel = urllib.parse.quote(str(stat_map(tree).relative_to(tree)))
    status, _, html = ask(serve(), f"/__build?path={rel}")
    assert status == 422 and "nothing to draw" in html and "--flag" not in html


# ------------------------------------------------------------ the command

@pytest.fixture
def command(roots, monkeypatch):
    """run(*args, tty=True) -> (exit code, folders opened live)"""
    monkeypatch.setattr(mmmview, "load_roots", lambda *_: roots)
    live = []
    monkeypatch.setattr(mmmview, "browse_live", lambda p, *_: live.append(Path(p)) or 0)

    def run(*args, tty=True):
        monkeypatch.setattr(mmmview.sys, "stdin", type("In", (), {"isatty": lambda self: tty})())
        return mmmview.main([str(x) for x in args]), live
    return run


def test_a_raw_folder_opens_live(command, tree):
    assert command(tree / "sub-01/ses-01/func") == (0, [tree / "sub-01/ses-01/func"])


def test_no_path_opens_the_dataset(command, tree):
    assert command() == (0, [tree])


def test_no_path_without_a_terminal_is_an_error(command):
    with pytest.raises(SystemExit) as e:
        command(tty=False)
    assert e.value.code == 2


def test_a_folder_of_maps_still_opens_as_one_view(command, tree):
    code, live = command(tree / "derivatives/glm/sub-01", "--no-open")
    assert code == 0 and not live
    assert list((tree / "derivatives/glm/sub-01/viz").glob("*_desc-viewer_*.html"))


def test_without_a_terminal_the_list_is_written_outside_raw_data(command, tree, cache):
    before = snapshot(tree / "sub-01")
    code, live = command(tree / "sub-01", tty=False)
    assert code == 0 and not live and snapshot(tree / "sub-01") == before
    assert list(cache.rglob("browse.html"))


# ------------------------------------------------------------ what a copy user sees

def test_hidden_tables_stay_out_of_the_tables_section(tree, roots):
    d = tree / "feat"
    shown = touch(d / "words.csv", "a,b\n1,2\n")
    hidden = touch(d / ".words_input.csv", "a,b\n1,2\n")
    html = page.tables([hidden, shown], page.Site(tree, roots, str, str))
    assert "words.csv" in html and ".words_input.csv" not in html


def test_no_path_opens_the_copy_you_are_in(tree, monkeypatch, tmp_path):
    lab = Roots(deriv=tmp_path / "lab" / "derivatives", bids=tmp_path / "lab")
    monkeypatch.setattr(mmmview, "load_roots", lambda *_: lab)
    touch(tree / ".mmmdata-share")
    monkeypatch.chdir(tree / "sub-01")
    assert mmmview.default_root() == tree


def test_no_path_opens_the_configured_dataset(tree, roots, monkeypatch, tmp_path):
    monkeypatch.setattr(mmmview, "load_roots", lambda *_: roots)
    monkeypatch.chdir(tmp_path)
    assert mmmview.default_root() == tree


def test_no_path_and_no_dataset_says_how_to_name_one(monkeypatch, tmp_path, capsys):
    away = Roots(deriv=tmp_path / "lab" / "derivatives", bids=tmp_path / "lab")
    monkeypatch.setattr(mmmview, "load_roots", lambda *_: away)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(mmmview.NoDataset, match="not on this machine"):
        mmmview.default_root()
    assert mmmview.serve_main(["--port", "0", "--no-open"]) == mmmview.EXIT_UNPLACEABLE
    assert "mmmview /path/to/mmmdata-share" in capsys.readouterr().err


def test_a_shipped_timeline_is_not_said_to_be_building(tmp_path, capsys):
    shipped = touch(tmp_path / "copy" / "viz" / "index.html", "<html>")
    plan = mmmview.Plan(renderer="movies", out=tmp_path / "cache" / "index.html",
                        title="films", inputs={"table": str(shipped)}, shipped=shipped)
    assert mmmview._render_and_open([plan], Opts(), True) == 0
    out = capsys.readouterr().out
    assert "building" not in out and f"current {shipped}" in out
    assert "artifact cap" not in out
