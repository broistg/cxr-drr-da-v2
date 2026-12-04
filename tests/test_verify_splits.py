import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("verify_splits", ROOT / "scripts/verify_splits.py")
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)


def test_write_verify_crlf_and_clash(tmp_path):
    f = tmp_path / "data/processed/source_splits/a_Rm.yaml"
    f.parent.mkdir(parents=True)
    f.write_bytes(b"folds:\n  0: [a]\n")
    assert V.main(["--root", str(tmp_path), "--write"]) == 0
    assert V.main(["--root", str(tmp_path)]) == 0
    f.write_bytes(b"folds:\r\n  0: [a]\r\n")              # CRLF (Windows) vẫn khớp
    assert V.main(["--root", str(tmp_path)]) == 0
    f.write_bytes(b"folds:\n  0: [b]\n")
    assert V.main(["--root", str(tmp_path)]) == 1          # lệch
    try:
        V.main(["--root", str(tmp_path), "--write"])       # từ chối ghi đè
        raise AssertionError("phải thoát")
    except SystemExit as e:
        assert "chia lại" in str(e)
    f.unlink()
    assert V.main(["--root", str(tmp_path)]) == 1          # thiếu


def test_only_checks_selected_files(tmp_path):
    a, b = tmp_path / "data/processed/source_splits/a_Rm.yaml", tmp_path / "data/processed/nih_peds/folds.yaml"
    for f in (a, b):
        f.parent.mkdir(parents=True)
        f.write_bytes(b"x: 1\n")
    assert V.main(["--root", str(tmp_path), "--write"]) == 0
    b.unlink()                                                      # máy không dựng NIH
    assert V.main(["--root", str(tmp_path)]) == 1
    assert V.main(["--root", str(tmp_path), "--only", "a_Rm.yaml"]) == 0
    assert V.main(["--root", str(tmp_path), "--only", "folds.yaml"]) == 1
    a.write_bytes(b"x: 2\n")
    assert V.main(["--root", str(tmp_path), "--only", "a_Rm.yaml"]) == 1
    for bad in (["--only", "khong_co.yaml"], ["--only", "a_Rm.yaml", "--write"]):
        try:
            V.main(["--root", str(tmp_path), *bad])
            raise AssertionError("phải thoát")
        except SystemExit:
            pass
