"""scripts/export_overleaf.py: the zip holds exactly the files main.tex references, with the graphics path rewritten."""
import importlib.util
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("export_overleaf", ROOT / "scripts" / "export_overleaf.py")
ex = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex)

spec2 = importlib.util.spec_from_file_location("make_all", ROOT / "scripts" / "make_all.py")
ma = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(ma)

MAIN = ROOT / "paper" / "main.tex"
pytestmark = pytest.mark.skipif(not MAIN.exists(), reason="paper/main.tex not present")
BS = chr(92)


def mini_project(tmp_path, graphics=("a.pdf", "b.pdf"), extra_figures=("a.pdf", "b.pdf", "unused.pdf")):
    (tmp_path / "paper" / "generated").mkdir(parents=True)
    (tmp_path / "figures").mkdir()
    for f in extra_figures:
        (tmp_path / "figures" / f).write_bytes(b"%PDF-1.4 " + f.encode())
    (tmp_path / "paper" / "generated" / "results_macros.tex").write_text("% macros\n", encoding="utf-8")
    body = "".join(BS + "includegraphics[width=3in]{" + g + "}\n" for g in graphics)
    (tmp_path / "paper" / "main.tex").write_text(
        BS + "documentclass{article}\n" + BS + "usepackage{graphicx}\n" + ex.REPO_GRAPHICSPATH + "\n"
        + "% " + BS + "includegraphics{commented_out.pdf}\n" + BS + "input{generated/results_macros.tex}\n"
        + BS + "begin{document}\n" + body + BS + "end{document}\n", encoding="utf-8")
    return tmp_path / "paper" / "main.tex", tmp_path / "figures"


def test_parsers_ignore_comments_and_find_inputs_graphics_and_paths():
    text = (BS + "graphicspath{{../figures/}{other/}}\n% " + BS + "includegraphics{no.pdf}\n"
            + BS + "input{generated/m}\n" + BS + "includegraphics[width=1in]{x.pdf}" + BS + "includegraphics{x.pdf}")
    assert ex.referenced_inputs(text) == ["generated/m.tex"]
    assert ex.referenced_graphics(text) == ["x.pdf"]                                 # commented one ignored, duplicates merged
    assert ex.graphics_dirs(text) == ["../figures/", "other/"]


def test_mini_export_contains_only_referenced_files_and_rewrites_the_graphics_path(tmp_path):
    main, figs = mini_project(tmp_path)
    out = tmp_path / "dist" / "o.zip"
    names = ex.build_zip(main, figs, out)
    assert names == ["figures/a.pdf", "figures/b.pdf", "generated/results_macros.tex", "main.tex"]    # unused.pdf is not exported
    with zipfile.ZipFile(out) as z:
        assert sorted(z.namelist()) == names and z.testzip() is None
        exported = z.read("main.tex").decode()
    assert ex.EXPORT_GRAPHICSPATH in exported and ex.REPO_GRAPHICSPATH not in exported and "../" not in exported
    assert ex.REPO_GRAPHICSPATH in main.read_text(encoding="utf-8")                  # the repo's own main.tex is untouched
    assert ex.missing_in_zip(out) == []


def test_missing_figure_or_input_or_graphics_path_is_an_error(tmp_path):
    main, figs = mini_project(tmp_path, graphics=("a.pdf", "ghost.pdf"))
    with pytest.raises(FileNotFoundError, match="ghost.pdf"):
        ex.build_zip(main, figs, tmp_path / "o.zip")
    main2, figs2 = mini_project(tmp_path / "p2")
    (tmp_path / "p2" / "paper" / "generated" / "results_macros.tex").unlink()
    with pytest.raises(FileNotFoundError, match="results_macros"):
        ex.build_zip(main2, figs2, tmp_path / "o2.zip")
    main3, figs3 = mini_project(tmp_path / "p3")
    main3.write_text(main3.read_text(encoding="utf-8").replace(ex.REPO_GRAPHICSPATH, ""), encoding="utf-8")
    with pytest.raises(RuntimeError, match="graphicspath"):
        ex.build_zip(main3, figs3, tmp_path / "o3.zip")


def test_missing_in_zip_detects_an_incomplete_archive(tmp_path):
    main, figs = mini_project(tmp_path)
    out = tmp_path / "o.zip"
    ex.build_zip(main, figs, out)
    broken = tmp_path / "broken.zip"
    with zipfile.ZipFile(out) as zin, zipfile.ZipFile(broken, "w") as zout:
        for n in zin.namelist():
            if n != "figures/b.pdf":
                zout.writestr(n, zin.read(n))
    assert ex.missing_in_zip(broken) == ["b.pdf"]


def test_real_export_contains_every_file_main_tex_references(tmp_path):
    out = tmp_path / "overleaf.zip"
    names = ex.build_zip(out=out)
    text = MAIN.read_text(encoding="utf-8")
    graphics = ex.referenced_graphics(text)
    inputs = set(ex.referenced_inputs(text))                                         # macros and the generated tables
    assert "generated/results_macros.tex" in inputs
    assert graphics and set(names) == {"main.tex"} | inputs | {"figures/" + g for g in graphics}
    assert ex.missing_in_zip(out) == []
    all_figures = {p.name for p in (ROOT / "figures").glob("*.pdf")}
    assert len(all_figures) > len(graphics)                                          # the repo holds more figures; only used ones ship
    with zipfile.ZipFile(out) as z:
        exported = z.read("main.tex").decode()
        assert exported == text.replace(ex.REPO_GRAPHICSPATH, ex.EXPORT_GRAPHICSPATH)       # the ONLY change is the graphics path
        assert z.read("generated/results_macros.tex") == (ROOT / "paper" / "generated" / "results_macros.tex").read_bytes()


def test_export_is_reproducible(tmp_path):
    a, b = tmp_path / "a.zip", tmp_path / "b.zip"
    ex.build_zip(out=a)
    ex.build_zip(out=b)
    assert a.read_bytes() == b.read_bytes()


needs_tectonic = pytest.mark.skipif(ma.find_tectonic() is None, reason="Tectonic not installed")


@needs_tectonic
@pytest.mark.slow
def test_exported_copy_compiles_with_tectonic(tmp_path):
    out = tmp_path / "overleaf.zip"
    ex.build_zip(out=out)
    summary = ex.verify_by_compiling(out, log=lambda *_: None)
    assert summary["errors"] == [] and summary["undefined"] == []
