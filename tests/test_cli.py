import json

from impactdesk.cli import main


def test_analyze_json_prints_fact_sheet(capsys):
    rc = main(["analyze", "data/scenario/offer_ab.csv", "--design", "ab",
               "--metric", "converted", "--json"])
    assert rc == 0
    sheet = json.loads(capsys.readouterr().out)
    assert sheet["design"] == "ab"
    assert sheet["verdict"] in ("worked", "did-not-work", "inconclusive")
    assert any(f["key"] == "effect" for f in sheet["facts"])


def test_analyze_writes_guarded_memo(tmp_path, capsys):
    rc = main(["analyze", "data/scenario/regional_did.csv", "--design", "did",
               "--treat-time", "13", "--out", str(tmp_path)])
    assert rc == 0
    files = list(tmp_path.glob("*.md"))
    assert len(files) == 1
    assert "measurement memo" in files[0].read_text()


def test_analyze_refuses_bad_design_args(capsys):
    rc = main(["analyze", "data/scenario/regional_did.csv", "--design", "did"])
    assert rc == 2
    assert "REFUSED" in capsys.readouterr().err


def test_demo_writes_four_memos(tmp_path, capsys):
    rc = main(["demo", "--out", str(tmp_path)])
    assert rc == 0
    assert len(list(tmp_path.glob("*.md"))) == 4
    err = capsys.readouterr().err
    assert "citation guard: PASS" in err
    assert "ground truth for grading" in err
