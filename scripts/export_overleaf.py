"""Export the manuscript as dist/overleaf.zip for Overleaf (or any TeX setup without this repository).

    python scripts/export_overleaf.py [--out dist/overleaf.zip] [--no-verify]

The zip contains exactly what main.tex needs and nothing else:
    main.tex                       (exported copy: the graphics path is changed to figures/; the repo's main.tex is not touched)
    generated/results_macros.tex   (\\input by main.tex)
    figures/<name>.pdf             (only the figure PDFs that main.tex includes, whatever the repo's figures/ folder holds)
Every file that main.tex references is checked to be present, and (unless --no-verify) the exported copy is unpacked in a
temporary folder and compiled with Tectonic, so a zip that would not build is never reported as good.
"""
from __future__ import annotations

import argparse
import importlib.util
import re
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
FIGURES = ROOT / "figures"
DIST = ROOT / "dist"
REPO_GRAPHICSPATH = r"\graphicspath{{../figures/}}"
EXPORT_GRAPHICSPATH = r"\graphicspath{{figures/}}"
ZIP_TIME = (2026, 1, 1, 0, 0, 0)                       # fixed timestamp: the same inputs give a byte-identical zip


def uncommented(text: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in text.splitlines())


def referenced_inputs(text: str) -> list[str]:
    """Files pulled in with \\input / \\include (paths as written, '.tex' appended when missing)."""
    out = []
    for name in re.findall(r"\\(?:input|include)\{([^}]+)\}", uncommented(text)):
        out.append(name if name.endswith(".tex") else name + ".tex")
    return out


def referenced_graphics(text: str) -> list[str]:
    """Graphics files named in \\includegraphics (as written, in order, without duplicates)."""
    names = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", uncommented(text))
    return list(dict.fromkeys(names))


def graphics_dirs(text: str) -> list[str]:
    """Directories of the (single) \\graphicspath in the text, in order."""
    m = re.search(r"\\graphicspath\{((?:\{[^}]*\})+)\}", uncommented(text))
    return re.findall(r"\{([^}]*)\}", m.group(1)) if m else [""]


def build_zip(main_tex: Path = PAPER / "main.tex", figures_dir: Path = FIGURES, out: Path = DIST / "overleaf.zip") -> list[str]:
    """Write the zip and return its member names. Raises if main.tex has no repo graphics path to rewrite, or if a referenced
    file is missing."""
    text = main_tex.read_text(encoding="utf-8")
    if text.count(REPO_GRAPHICSPATH) != 1:
        raise RuntimeError(f"main.tex must contain {REPO_GRAPHICSPATH} exactly once (found {text.count(REPO_GRAPHICSPATH)})")
    exported = text.replace(REPO_GRAPHICSPATH, EXPORT_GRAPHICSPATH)
    members: dict[str, bytes] = {"main.tex": exported.encode("utf-8")}
    for rel in referenced_inputs(text):
        src = main_tex.parent / rel
        if not src.exists():
            raise FileNotFoundError(f"main.tex inputs {rel}, which does not exist: {src}")
        members[rel.replace("\\", "/")] = src.read_bytes()
    for name in referenced_graphics(text):
        found = None
        for d in graphics_dirs(text):
            for cand in ((main_tex.parent / d / name), (main_tex.parent / d / (name + ".pdf"))):
                if cand.exists():
                    found = cand
                    break
            if found:
                break
        if found is None:
            raise FileNotFoundError(f"main.tex includes the graphic {name!r}, which is not in the figure folder {figures_dir}")
        members["figures/" + found.name] = found.read_bytes()
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in sorted(members):
            info = zipfile.ZipInfo(name, ZIP_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, members[name])
    return sorted(members)


def missing_in_zip(zip_path: Path) -> list[str]:
    """Files that the zipped main.tex references but the zip does not contain (empty list = complete)."""
    with zipfile.ZipFile(zip_path) as z:
        names = set(z.namelist())
        text = z.read("main.tex").decode("utf-8")
    missing = []
    for rel in referenced_inputs(text):
        if rel not in names:
            missing.append(rel)
    for name in referenced_graphics(text):
        if not any((d + name) in names or (d + name + ".pdf") in names for d in graphics_dirs(text)):
            missing.append(name)
    return missing


def verify_by_compiling(zip_path: Path, log=print) -> dict:
    """Unpack the zip in a temporary folder and compile main.tex with Tectonic (same checks as make_all.compile_paper)."""
    spec = importlib.util.spec_from_file_location("make_all", ROOT / "scripts" / "make_all.py")
    make_all = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(make_all)
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(tmp)
        return make_all.compile_paper(Path(tmp) / "main.tex", log=log)


def export(out: Path = DIST / "overleaf.zip", verify: bool = True, log=print) -> list[str]:
    names = build_zip(out=out)
    missing = missing_in_zip(out)
    if missing:
        raise RuntimeError(f"the export is incomplete, missing: {missing}")
    log(f"wrote {out}: {', '.join(names)}")
    if verify:
        verify_by_compiling(out, log=log)
        log("the exported copy compiles")
    return names


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=DIST / "overleaf.zip")
    ap.add_argument("--no-verify", action="store_true", help="do not compile the exported copy")
    args = ap.parse_args(argv)
    export(args.out, verify=not args.no_verify)
    return 0


if __name__ == "__main__":
    sys.exit(main())
