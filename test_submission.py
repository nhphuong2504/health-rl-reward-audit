"""Regression checks for the public replay fixture and the two-pass pilot."""
import json

import numpy as np
import pytest

import reproduce
import reward_audit as ra


def test_peer_scores_alone_can_flip_a_sign():
    a = np.array([[.4, .5, .6, .7]])
    b = np.array([[.6, .7, .6, .9]])
    counts = ra.compare(a, b, np.zeros_like(a))
    assert counts["unchanged_flip"].tolist() == [1]


def test_public_fixture_recomputes_report():
    m, _ = reproduce.compute(reproduce.FIXTURE)
    results = reproduce.FIXTURE.parent
    expected = json.loads((results / "metrics.json").read_text())
    # Compare numerical leaves with a tolerance for platform-specific math.
    def check(v, reference):
        if isinstance(v, dict):
            assert v.keys() == reference.keys()
            for k in v:
                check(v[k], reference[k])
        elif isinstance(v, list):
            for a, b in zip(v, reference, strict=True):
                check(a, b)
        elif isinstance(v, float):
            assert v == pytest.approx(reference, abs=1e-10)
        else:
            assert v == reference

    check(m, expected)
    assert ra.markdown(m) == (results / "results.md").read_text()
    assert m["training vs replay"]["groups"] == 37
    pooled = m["training vs replay"]["pooled"]
    assert (pooled["count"], pooled["of"]) == (267, 1181)
    assert m["flips with unchanged reward"]["one scoring"]["count"] == 10
    assert "84/318" in reproduce.demo(reproduce.FIXTURE)


@pytest.mark.parametrize("override", [{"temperature": 1}, {"model": "other"}, {"url": "other"}])
def test_misleading_temperature_comparisons_rejected(tmp_path, override):
    base = dict(model="fake", url="local", temperature=1)
    ra.write_json(tmp_path / "label_t1.json", base)
    ra.write_json(tmp_path / "label_t0.json", base | {"temperature": 0} | override)
    (tmp_path / "scores_t0.jsonl").touch()
    with pytest.raises(SystemExit):
        ra.analyse(tmp_path, "t1", "t0")
    with pytest.raises(SystemExit, match="distinct"):
        ra.pilot(tmp_path, "t1", "t1")


def test_pilot_needs_only_two_passes_and_excludes_incomplete_groups(tmp_path):
    ra.write_json(tmp_path / "label_t1.json", dict(model="fake", url="local", temperature=1))
    ra.write_json(tmp_path / "selection_replay.json", {"chosen": [[g, None] for g in "abc"]})
    for gid in "abc":
        ra.append(tmp_path / "groups.jsonl", dict(gid=gid, episodes=[{"penalty": 0}]*2))
        for ep in range(2):
            for rep in (1, 2):
                if gid == "c" and rep == 2:
                    continue
                ra.append(tmp_path / "scores_t1.jsonl",
                          dict(kind="replay", gid=gid, ep=ep, rep=rep,
                               reward=(ep + rep) % 2, metrics={"self_talk": 0}))
    info = ra.pilot(tmp_path, "t1", "t0")
    assert "2/3 complete" in info and "4/4" in info
    assert "Temperature 0 omitted" in info and "a, b" in info
