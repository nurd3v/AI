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


def test_preprocess_and_processed_plot(tmp_path, capsys):
    out = tmp_path / "s"
    main(["generate", "--scenario", "r_gt_c", "--seed", "2", "--out", str(out)])
    args = ["--signals", str(out / "signals.csv"), "--stimuli", str(out / "stimuli.csv")]
    assert main(["preprocess", *args, "--out", str(tmp_path / "pre")]) == 0
    for f in ("processed.csv", "artifacts.csv", "preprocess_report.json"):
        assert (tmp_path / "pre" / f).exists()
    assert "Пульсовых волн" in capsys.readouterr().out
    png = tmp_path / "p.png"
    assert main(["plot", *args, "--processed", "--end", "100", "--out", str(png)]) == 0
    # ручная таблица артефактов без колонки source
    manual = tmp_path / "manual.csv"
    manual.write_text("type,channel,start,end\nmanual,eda,10,12\n", encoding="utf-8")
    assert main(["preprocess", *args, "--artifacts", str(manual),
                 "--out", str(tmp_path / "pre2")]) == 0
    lines = (tmp_path / "pre2" / "artifacts.csv").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and lines[1].startswith("manual,eda,10")
