import pytest

from impactdesk.data import SchemaError, load_csv, require_columns


def test_missing_file_refused():
    with pytest.raises(SchemaError, match="no such file"):
        load_csv("nope.csv")


def test_types_coerced(tmp_path):
    p = tmp_path / "t.csv"
    p.write_text("group,y,note\na,1.5,ok\nb,,late\n")
    rows = load_csv(p)
    assert rows[0]["y"] == 1.5 and rows[0]["group"] == "a"
    assert rows[1]["y"] is None and rows[1]["note"] == "late"


def test_empty_file_refused(tmp_path):
    p = tmp_path / "e.csv"
    p.write_text("a,b\n")
    with pytest.raises(SchemaError, match="no rows"):
        load_csv(p)


def test_require_columns():
    rows = [{"a": 1.0, "b": None}]
    with pytest.raises(SchemaError, match="missing required columns: c"):
        require_columns(rows, ["a", "c"])
    with pytest.raises(SchemaError, match="entirely empty"):
        require_columns(rows, ["b"])
