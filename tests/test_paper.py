"""Static checks of paper/main.tex (no LaTeX installation needed): macros, inputs, figures, hand-typed numbers."""
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT / "paper" / "main.tex"
MACROS = ROOT / "paper" / "generated" / "results_macros.tex"
BS = chr(92)

pytestmark = pytest.mark.skipif(not MAIN.exists(), reason="paper/main.tex not present")


def tex():
    return MAIN.read_text(encoding="utf-8")


def uncommented(text):
    return "\n".join(re.sub(r"(?<!" + re.escape(BS) + r")%.*", "", line) for line in text.splitlines())


def test_main_inputs_the_generated_macros_and_sets_the_graphics_path():
    t = uncommented(tex())
    assert BS + "input{generated/results_macros.tex}" in t
    assert BS + "graphicspath{{../figures/}}" in t


def test_every_result_macro_used_in_main_is_defined_in_the_generated_file():
    used = set(re.findall(re.escape(BS) + r"(E(?:zero|one)[A-Za-z]+)", uncommented(tex())))
    assert used, "main.tex uses no result macro"
    if not MACROS.exists():
        pytest.skip("macros not generated")
    defined = set(re.findall(re.escape(BS) + r"newcommand\{" + re.escape(BS) + r"([A-Za-z]+)\}", MACROS.read_text(encoding="utf-8")))
    missing = sorted(used - defined)
    assert not missing, f"undefined macros: {missing}"


def test_included_figures_exist():
    files = re.findall(re.escape(BS) + r"includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", uncommented(tex()))
    assert {"E1_ler_bitflip_rep_d5_0.pdf", "E1_ler_bitflip_rep_d5_1.pdf", "E1_B_all.pdf"} <= set(files)
    for f in files:
        assert (ROOT / "figures" / f).exists(), f


def test_braces_and_environments_balance():
    t = uncommented(tex())
    t = re.sub(re.escape(BS) + r"[{}]", "", t)                                   # escaped braces
    assert t.count("{") == t.count("}")
    begins = re.findall(re.escape(BS) + r"begin\{([^}]+)\}", t)
    ends = re.findall(re.escape(BS) + r"end\{([^}]+)\}", t)
    assert sorted(begins) == sorted(ends)


def test_labels_are_defined_once_and_every_reference_resolves():
    t = uncommented(tex())
    labels = re.findall(re.escape(BS) + r"label\{([^}]+)\}", t)
    assert len(labels) == len(set(labels))
    refs = set(re.findall(re.escape(BS) + r"ref\{([^}]+)\}", t))
    assert refs <= set(labels), sorted(refs - set(labels))


def test_former_hand_typed_results_are_gone_from_the_e0_e1_text():
    t = tex()
    for typed in ("+0.038", "+0.096", "+0.099", "-1.056", "-0.986", "+0.249", "+0.281", "-0.52$ to", "$-0.24$ to",
                  "typed from the E1 report", "by 3--11", "at least 398", "Of the 54 pairs", "31 have fewer",
                  "all 18 configurations", "44" + BS + "% reduction", "nearly constant offset of $0.11$"):
        assert typed not in t, typed
    assert "Progress draft" not in t and "awaiting results" not in t             # the progress banner is gone


def test_e2_e3_and_mechanism_sections_replace_the_placeholders():
    t = tex()
    for heading in ("subsection{E2: Dependence on $T_2/T_1$}", "subsection{E3: Noise Placement}", "subsection{Exploratory Mechanism Check}"):
        assert BS + heading in t, heading
    assert BS + "label{sec:mech}" in t
    assert "exploratory" in t.split(BS + "subsection{Exploratory Mechanism Check}")[1][:400].lower()     # labelled exploratory at once
    todos = re.findall(re.escape(BS) + r"TODO\{([^}]*)", uncommented(t))
    assert not [x for x in todos if x.startswith(("E2", "E3", "report the exploratory", "Add any limitation revealed"))]


def test_no_hand_typed_e2_e3_or_mechanism_numbers_in_the_new_text():
    t = tex()
    sec = t[t.index(BS + "subsection{E2: Dependence"):t.index(BS + "section{Discussion}")]
    # every decimal result in these subsections must come from a macro: no literal signed decimals like +0.068 / -0.392
    assert not re.findall(r"[+-]\d+\.\d{2,}", sec), re.findall(r"[+-]\d+\.\d{2,}", sec)
    disc = t[t.index(BS + "section{Discussion}"):t.index(BS + "section{Conclusion}")]
    assert not re.findall(r"[+-]\d+\.\d{3}", disc)


def test_discussion_states_the_translation_argument():
    t = tex()
    disc = t[t.index(BS + "section{Discussion}"):t.index(BS + "section{Conclusion}")]
    assert "e^{-" + BS + "tau/T_1} r_z + 1 - e^{-" + BS + "tau/T_1}" in disc and "non-unital translation" in disc
    assert "which is consistent with E2" in disc and "which E2 confirms" not in disc
    assert "pre-registered prediction (b) overlooked this" in disc


def test_review_fixes_figure_order_wording_and_discussion_paragraphs():
    t = tex()
    # figures are numbered in order of first citation: Fig. 2 (LER) is cited before Fig. 3 (B), and the floats appear in that order
    assert t.index(BS + "ref{fig:ler}") < t.index(BS + "ref{fig:ball}")
    assert t.index(BS + "label{fig:ler}") < t.index(BS + "label{fig:ball}") and t.count(BS + "ref{fig:ler}") == 1
    # E2: the independence test is non-trivial for one series only (the Steane |B| values come from macros, not typed)
    assert "non-trivial only for the bit-flip code in" in t and BS + "EtwoSteaneAbsBMin" in t and BS + "EtwoSteaneAbsBMax" in t
    # the 49 vs 47 headline counts are explained where 49 first appears (the decoder-effect paragraph)
    assert "more than the " + BS + "EoneNPairsHeadline{} used for $B$" in t and "exact test set only" in t
    # count phrases come from macros (all six / neither / one of six), not from 'N of M' digit pairs
    for m in ("EzeroMetPhrase", "EoneBitflipZeroPhrase", "EtwoIndepHeldPhrase", "EtwoVarHeldPhrase", "EtwoSecMetPhrase", "EthreeHeldPhrase"):
        assert BS + m in t, m
    assert not re.search(re.escape(BS) + r"E[A-Za-z]+\{\} of (the )?" + re.escape(BS) + r"E[A-Za-z]+\{\}", uncommented(t))
    # the Discussion 'Mechanism' text is split into separate paragraphs
    disc = t[t.index(BS + "section{Discussion}"):t.index(BS + "section{Conclusion}")]
    for head in ("Mechanism.", "Populations and scaling.", "Phase-flip codes.", "Steane code."):
        assert BS + "emph{" + head + "}" in disc, head
    paras = [p for p in disc.split("\n\n") if p.strip()]
    assert len(paras) >= 9 and max(len(p) for p in paras) < 3200


def test_author_email_is_the_current_address():
    t = tex()
    block = t[t.index(BS + "author{"):t.index(BS + "maketitle")]
    assert sorted(re.findall(r"[\w.]+@[\w.]+", block)) == ["mailtovishwa17@gmail.com", "ranjithdr.kumar@gmail.com"]   # exactly the two current addresses
    assert BS + "IEEEauthorblockN{Vishwa Duraipandiyan}" in t


def test_code_availability_and_the_only_remaining_todo():
    t = tex()
    assert BS + "url{https://github.com/vishdoubleua/pta-thermal-qec-public}" in t and BS + "usepackage{url}" in t
    todos = re.findall(re.escape(BS) + r"TODO\{([^}]*)", uncommented(t))
    assert todos == ["Submission tag: add the tagged commit."], todos


def test_hou_and_ravi_version_two_is_cited_with_the_stabilizer_sign_result():
    t = tex()
    hou = next(l for l in t.splitlines() if l.startswith(BS + "bibitem{hou2026quasistim}"))
    assert "Y. Hou and G. S. Ravi" in hou and "arXiv:2610.15975v2, 2026." in hou and "QuasiStim: Scalable accurate non-Pauli noise" in hou
    assert BS + "TODO" not in hou and "CHECK" not in hou
    assert t.count("up to 20--25" + BS + "%") == 2                                  # Introduction and Related Works
    assert "overestimating with standard preparation and underestimating when all stabilizers start in their $-1$ eigenstate" in t
    assert "confirm magnitude" not in t and "12--21" not in t
    meth = t[t.index("In every circuit the prepared state"):][:420]
    assert "initial stabilizer eigenvalues " + BS + "cite{hou2026quasistim}" in meth    # Methods justification restored with the citation
    assert "depend on the decoder, the schedule, the code and the noise mix" in t


def test_garner_and_follet_wording():
    t = tex()
    assert "primarily responsible" in t and "partly responsible" not in t
    assert "Simulation of thermal-relaxation noise for quantum error correction" in t
    assert "half the time" not in t
    assert "given a relaxation event on a $Z$-check ancilla in $" + BS + "ket{0}$, exact damping leaves it undisturbed, whereas the twirled channel fires its detector pair in half of the cases" in t
    assert t.count("independently identify") == 2


def test_the_population_mechanism_is_credited_as_concurrent_work_not_claimed_as_new():
    t = tex()
    mech = t[t.index("The same decomposition, and its consequence for ancilla qubits"):][:520]
    assert "was given concurrently by Hou and Ravi" in mech and "Follet " + BS + "emph{et al.}" in mech
    assert "Here we show that it also governs data qubits, derive it from the single non-unital translation term" in mech
    assert "extending to data qubits a mechanism identified concurrently for ancilla qubits " + BS + "cite{hou2026quasistim,follet2026}" in t
    assert "A simple population argument, extending a mechanism identified concurrently for ancilla qubits, explains these trends" in t
    assert "A simple scaling argument explains" not in t
    para = t[t.index(BS + "emph{Relation to prior results.}"):t.index(BS + "emph{Limitations.}")]
    assert "opposite sign" in para and "attributed this to the decoder" in para
    assert "the sign of the PTA error follows the ancilla populations at measurement, set by the initial stabilizer eigenvalues" in para
    assert "attribute the difference in magnitude to the twirled baseline of Garner" in para
    assert "does not settle the question" in para and "untested hypothesis" not in para
    assert BS + "ref{sec:e3}" in para and BS + "label{sec:e3}" in t


def test_abstract_is_under_250_words():
    t = tex()
    ab = t[t.index(BS + "begin{abstract}") + len(BS + "begin{abstract}"):t.index(BS + "end{abstract}")]
    assert len(re.findall(r"\S+", ab)) < 250                                       # whitespace tokens; macros and math count as one


def test_remaining_reference_details_and_markers():
    t = tex()
    assert "CHECK" not in t                                                         # no unresolved [CHECK] anywhere, including the bibliography header
    hig = next(l for l in t.splitlines() if l.startswith(BS + "bibitem{higgott2025}"))
    assert "doi: 10.22331/q-2025-01-20-1600" in hig and "arXiv" not in hig
    assert "Prior comparisons decoded with decoders not adapted to the exact noise" in t and "verify the decoder" not in t
    assert "factor of 1.9--3.1 (mean 2.35) over 20 settings" in t and "no significant dependence on the logical state" in t
    assert "cannot be assumed pessimistic" in t
    assert "Color code thresholds under circuit-level noise beyond the Pauli framework" in t
    assert "Modeling quantum noise for efficient testing of fault-tolerant circuits" in t
    assert "Optimal adaptation of surface-code decoders to local noise" in t
    assert "five-qubit code also have balanced single-qubit populations" in t and "coherent gate errors" in t
    assert BS + "emph{Protocol differences.}" in t and "Shor-style" in t


def test_final_related_works_verification():
    t = tex()
    assert "Geller and Zhou tested the PTA on a four-qubit stabilizer-measurement circuit" in t
    assert "does not always upper-bound the error and that its accuracy for large-distance codes remained open" in t
    assert "studied efficient error models" not in t
    assert "This reduction of twirled decoherence to the depolarizing channel at $T_2 = T_1$ was noted by Geller and Zhou " + BS + "cite{geller2013}" in t
    assert "was given concurrently by Hou and Ravi" in t                            # the Hou and Ravi credit is kept
    assert "for concatenated Steane codes under random single-qubit channels with noiseless gates, that standard noise metrics predict the logical error rate only crudely" in t
    assert "at distances 3--7 in a single round of error correction at fixed noise strength " + BS + "cite{barone2025}" in t
    assert "Read every paper below" not in t
