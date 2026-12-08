"""modelrate on an invented spec and a fake API client; nothing here is billed.

The spec is the example in docs/repo/model-ratings.md, so the guide cannot
drift from the code.
"""

import json
import re
from pathlib import Path
from types import SimpleNamespace as NS

import pandas as pd
import pytest

from labels import SpecError
from modelrate import RunError, estimate, load_spec
from modelrate.__main__ import main
from modelrate.cost import call_usd, ceiling
from modelrate.run import Run, read_key

GUIDE = (Path(__file__).resolve().parents[1] / "docs" / "repo" / "model-ratings.md").read_text(encoding="utf-8")
TOML = re.search(r"```toml\n(.*?)```", GUIDE, re.S).group(1)
GOOD = {"scale": "wide", "people": 2}
N = 60


class FakeClient:
    """The four calls modelrate makes. ``reply(call_id, nth send)`` gives each response."""

    def __init__(self, reply=lambda call, k: json.dumps(GOOD)):
        self.reply, self.sent, self.ended, self.lose_reply = reply, {}, True, False
        self.messages = NS(count_tokens=self._count, batches=NS(
            create=self._create, retrieve=lambda b: NS(processing_status="ended" if self.ended else "in_progress"),
            results=self._results))

    def _count(self, **params):
        assert "max_tokens" not in params
        return NS(input_tokens=1000)

    def _create(self, requests):
        if self.lose_reply:
            raise ConnectionError("lost")
        batch = f"msgbatch_{len(self.sent):03d}"
        self.sent[batch] = [r["custom_id"] for r in requests]
        self.last = requests
        return NS(id=batch)

    def _results(self, batch):
        for call in reversed(self.sent[batch]):  # the API promises no order
            k = sum(call in calls for b, calls in self.sent.items() if b <= batch)
            out = self.reply(call, k)
            if isinstance(out, str):
                out = {"text": out}
            if "type" in out:
                yield NS(custom_id=call, result=NS(type=out["type"]))
                continue
            yield NS(custom_id=call, result=NS(type="succeeded", message=NS(
                model="claude-opus-5-5", stop_reason=out.get("stop", "end_turn"),
                usage=NS(input_tokens=1000, output_tokens=100),
                content=[NS(type="thinking"), NS(type="text", text=out["text"])])))


@pytest.fixture
def site(tmp_path):
    spec = tmp_path / "spec"
    spec.mkdir()
    (spec / "rating.toml").write_text(TOML)
    (spec / "a.png").write_bytes(b"png")
    (spec / "units.tsv").write_text("unit_id\tstimulus_id\tonset\toffset\timages\ttext\n" + "".join(
        f"film-a_{i}\tfilm-a\t{i}\t{i + 1}\ta.png|a.png\t\n" for i in range(N)))
    (tmp_path / "movies.tsv").write_text("stimulus_id\nfilm-a\n")
    (tmp_path / "root").mkdir()
    return NS(spec=spec, root=tmp_path / "root", registry=tmp_path / "movies.tsv",
              run=lambda: Run(spec, tmp_path / "root", tmp_path / "movies.tsv"))


def edit(site, old, new, name="rating.toml"):
    p = site.spec / name
    assert old in p.read_text()
    p.write_text(p.read_text().replace(old, new, 1))


def piloted(site, client, n=30):
    site.run().pilot(client, n, 100)
    site.run().fetch(client)


# -- spec ------------------------------------------------------------------
def test_request(site):
    p = load_spec(site.spec, site.registry).params("film-a_0__r0")
    schema = p["output_config"]["format"]["schema"]
    assert schema["properties"]["people"]["enum"] == list(range(11))
    assert schema["required"] == ["scale", "people"] and schema["additionalProperties"] is False
    assert [b["type"] for b in p["messages"][0]["content"]] == ["image", "image", "text"]
    assert "`scale`: How close" in p["messages"][0]["content"][2]["text"]


@pytest.mark.parametrize("old,new,why", [
    ("max_tokens", "max_token", "unknown key"),
    ("claude-opus-5-5", "some-model", "no price on file"),
    ('"medium"\nmax', '"lots"\nmax', "effort"),
    ("repeats    = 1", "repeats    = 0", "repeats"),
    ("questions.people", "questions.onset", "already has a column"),
])
def test_bad_spec(site, old, new, why):
    edit(site, old, new)
    with pytest.raises(SpecError, match=why):
        load_spec(site.spec, site.registry)


@pytest.mark.parametrize("old,new,why", [
    ("film-a_1\t", "film-a_0\t", "listed twice"),
    ("film-a_1\tfilm-a", "film-a_1\tfilm-z", "not a stimulus_id"),
    ("\t1\t2\t", "\t2\t1\t", "onset first"),
    ("a.png|a.png", "a.png|b.png", "no image"),
    ("a.png|a.png", "", "nothing to rate"),
])
def test_bad_units(site, old, new, why):
    edit(site, old, new, "units.tsv")
    with pytest.raises(SpecError, match=why):
        load_spec(site.spec, site.registry)


# -- cost ------------------------------------------------------------------
def test_costs():
    assert call_usd("claude-opus-5-5", 1_000_000, 100_000) == pytest.approx(3.0)  # half of 4 + 2
    assert ceiling("claude-opus-5-5", [1000, 1000], 4000).upper == pytest.approx(2 * (0.002 + 0.04))
    same = [{"input_tokens": 1000, "output_tokens": 100}] * 20
    e = estimate("claude-opus-5-5", same, 1000)
    assert e.expected == pytest.approx(3.0) and e.upper == pytest.approx(3.3)
    spread = [{"input_tokens": 1000, "output_tokens": o} for o in [50, 1000] * 10]
    e = estimate("claude-opus-5-5", spread, 1000)
    assert e.upper > 1.3 * e.expected
    with pytest.raises(ValueError, match="at least 20"):
        estimate("claude-opus-5-5", same[:19], 10)


# -- the cap ---------------------------------------------------------------
def test_pilot_is_held_to_its_ceiling(site):
    c = FakeClient()
    with pytest.raises(RunError, match="over the"):
        site.run().pilot(c, 50, 2.0)  # 50 x $0.042 = $2.10
    assert not c.sent and not site.run().dir.exists()
    site.run().pilot(c, 50, 2.2)
    assert len(c.sent["msgbatch_000"]) == 50


def test_submit_needs_a_pilot_and_counts_what_is_spent(site):
    c = FakeClient()
    with pytest.raises(ValueError, match="at least 20"):
        site.run().submit(c, 1000)
    piloted(site, c)
    run = site.run()
    assert run.spent() == pytest.approx(30 * 0.003)
    # 30 left: $0.099 fits under $0.15 alone, but not on top of $0.09 spent
    with pytest.raises(RunError, match=r"\$0.09 spent"):
        run.submit(c, 0.15)
    with pytest.raises(RunError, match="over the"):
        run.submit(c, float("nan"))
    assert len(c.sent) == 1
    run.submit(c, 0.20)
    assert sorted(c.sent["msgbatch_000"] + c.sent["msgbatch_001"]) == sorted(run.spec.calls())
    assert run.manifests()["msgbatch_001"]["cap_usd"] == 0.20


def test_failed_calls_still_count_as_spent(site):
    c = FakeClient(lambda call, k: {"text": "", "stop": "max_tokens"})
    piloted(site, c)
    assert site.run().spent() == pytest.approx(30 * 0.003) and not site.run().answers()


# -- never paying twice ----------------------------------------------------
def test_nothing_is_sent_while_a_batch_is_out(site):
    c = FakeClient()
    site.run().pilot(c, 30, 100)
    with pytest.raises(RunError, match="fetch first"):
        site.run().pilot(c, 30, 100)
    c.ended = False
    assert site.run().fetch(c) == ([], ["msgbatch_000"])
    c.ended = True
    assert site.run().fetch(c) == (["msgbatch_000"], [])
    assert site.run().fetch(c) == ([], [])


def test_a_lost_reply_blocks_the_next_send(site):
    c = FakeClient()
    c.lose_reply = True
    with pytest.raises(ConnectionError):
        site.run().pilot(c, 30, 100)
    c.lose_reply = False
    with pytest.raises(RunError, match="no batch id was saved"):
        site.run().pilot(c, 30, 100)


def test_a_sent_spec_is_fixed_images_included(site):
    c = FakeClient()
    piloted(site, c)
    (site.spec / "a.png").write_bytes(b"other")
    with pytest.raises(RunError, match="new version"):
        site.run().submit(c, 100)
    edit(site, "0.1.0", "0.2.0")
    site.run().pilot(c, 30, 100)


def test_chunks(site, monkeypatch):
    monkeypatch.setattr("modelrate.run.MAX_BATCH_CALLS", 25)
    c = FakeClient()
    site.run().pilot(c, 60, 100)
    assert [len(v) for v in c.sent.values()] == [25, 25, 10]
    assert len(site.run().manifests()) == 3


# -- answers ---------------------------------------------------------------
@pytest.mark.parametrize("reply,why", [
    ({"text": json.dumps(GOOD), "stop": "refusal"}, "refusal"),
    ({"type": "errored"}, "errored"),
    ("{", "not JSON"),
    (json.dumps({"scale": "wide"}), "exactly"),
    (json.dumps({"scale": "wide", "people": 11}), "above 10"),
])
def test_a_bad_answer_is_retried_once_then_listed(site, reply, why):
    bad = "film-a_3__r0"
    c = FakeClient(lambda call, k: reply if call == bad else json.dumps(GOOD))
    piloted(site, c, N)
    assert site.run().todo() == ([bad], {})
    with pytest.raises(RunError, match="1 calls have no answer"):
        site.run().build()
    site.run().submit(c, 100)
    site.run().fetch(c)
    left, given_up = site.run().todo()
    assert not left and why in given_up[bad][-1]
    out = site.run().build()
    assert len(pd.read_csv(out / "ratings.csv")) == N - 1
    assert list(json.loads((out / "example-shots.meta.json").read_text())["no_valid_answer"]) == [bad]


def test_table(site):
    edit(site, "repeats    = 1", "repeats    = 2")
    c = FakeClient(lambda call, k: json.dumps({"scale": "close", "people": int(call[-1])}))
    piloted(site, c, 2 * N)
    df = pd.read_csv(site.run().build() / "ratings.csv")
    assert df.columns.tolist() == ["stimulus_id", "onset", "offset", "unit_id", "repeat",
                                   "example_shots_scale", "example_shots_people"]
    assert df.unit_id.tolist() == [f"film-a_{i}" for i in range(N) for _ in range(2)]
    assert (df.example_shots_people == df.repeat).all()


# -- command line ----------------------------------------------------------
def test_cli(site, capsys):
    c = FakeClient()
    where = [str(site.spec), "--root", str(site.root), "--registry", str(site.registry)]
    assert main(["check", *where]) == 0
    assert main(["pilot", *where, "--cap-usd", "0.01"], c) == 2
    assert main(["pilot", *where, "--cap-usd", "5", "--n", "30"], c) == 0
    assert main(["fetch", *where], c) == 0
    assert main(["estimate", *where]) == 0
    cap = re.search(r"submit run: \$([\d.]+)", capsys.readouterr().out).group(1)
    assert main(["submit", *where, "--cap-usd", cap], c) == 0  # the cap it names is enough
    assert main(["fetch", *where], c) == 0
    assert main(["build", *where]) == 0
    with pytest.raises(SystemExit):
        main(["submit", *where], c)  # no cap, no run


def test_key_file_must_be_private(tmp_path):
    k = tmp_path / "k"
    k.write_text("secret\n")
    k.chmod(0o644)
    with pytest.raises(RunError, match="chmod 600"):
        read_key(k)
    k.chmod(0o600)
    assert read_key(k) == "secret"
