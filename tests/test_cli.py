from polygraph.cli import main


def test_generate_validate_plot(tmp_path, capsys):
    out = tmp_path / "s"
    assert main(["generate", "--scenario", "equal", "--seed", "1", "--out", str(out)]) == 0
    args = ["--signals", str(out / "signals.csv"), "--stimuli", str(out / "stimuli.csv")]
    assert main(["validate", *args]) == 0
    assert "Стимулов: 27" in capsys.readouterr().out
    png = tmp_path / "p.png"
    assert main(["plot", *args, "--artifacts", str(out / "truth_artifacts.csv"),
                 "--start", "0", "--end", "120", "--out", str(png)]) == 0
    assert png.stat().st_size > 10_000


def test_bad_file_returns_code_2(tmp_path, capsys):
    bad = tmp_path / "bad.csv"
    bad.write_text("", encoding="utf-8")
    assert main(["validate", "--signals", str(bad)]) == 2
    assert "Ошибка данных" in capsys.readouterr().err
