#!/usr/bin/env python3
"""Guards the numbers quoted in the dissertation text against the generated tables.

If a run is repeated and its numbers move, these assertions fail rather than letting the
prose and the tables silently disagree.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import logs  # noqa: E402
import make_tables as mt  # noqa: E402

GEN = os.path.abspath(os.path.join(HERE, "..", "chapters", "generated"))


def rows(name):
    """Data rows of a generated fragment (skipping the \\newcommand wrapper)."""
    return [r.strip() for r in body(name).splitlines() if "&" in r]


def body(name):
    with open(os.path.join(GEN, name)) as f:
        return f.read()


def test_generation_is_current():
    mt.main()


def test_headline_accuracy_matches_prose():
    t = body("tbl_lopo.tex")
    assert "\\textbf{2.82}" in t and "\\textbf{3.93}" in t and "\\textbf{6.30}" in t
    assert "3.09" in t and "4.26" in t and "6.82" in t          # persistence
    assert "2.90" in t and "4.17" in t and "6.68" in t          # ridge linear
    assert t.count("16\\,/\\,16") == 3                          # beats persistence everywhere


def test_headline_comparison_is_significant():
    """The claim the dissertation leads on must carry a test, at every horizon."""
    t = body("tbl_lopo.tex")
    assert t.count("$3.1\\times10^{-5}$") == 3
    # 3.05e-5 is the floor for a two-sided Wilcoxon on 16 pairs; the prose says so,
    # so guard that the sample size it refers to has not changed underneath it.
    assert mt.fmt_p(2 / 2 ** 16) == "$3.1\\times10^{-5}$"


def test_ridge_comparison_reports_per_participant_wins():
    """The advantage over ridge is real but not unanimous at 100 ms -- the text must
    not round that up into a clean sweep."""
    t = body("txt_ridge.tex")
    assert "13\\,/\\,16 at 100\\,ms" in t
    assert t.count("15\\,/\\,16") == 2


def test_matrix_parser_reads_a_full_grid():
    """Parses a --horizon-matrix log into all nine train x arrival cells. Uses a fixture
    so the test does not depend on the sweep having been run."""
    import tempfile
    log = """[fold 1/2] test=P001 (1 sess)  val=P002  train=1 sess
  train=+100ms (test n=1,000)
    eval=+100ms: DGaze=2.80  persist=3.10  matched
    eval=+300ms: DGaze=6.90  persist=6.80  MISMATCH
  train=+300ms (test n=1,000)
    eval=+100ms: DGaze=3.30  persist=3.10  MISMATCH
    eval=+300ms: DGaze=6.30  persist=6.80  matched
[fold 2/2] test=P002 (1 sess)  val=P001  train=1 sess
  train=+100ms (test n=1,000)
    eval=+100ms: DGaze=2.60  persist=2.90  matched
    eval=+300ms: DGaze=6.50  persist=6.40  MISMATCH
  train=+300ms (test n=1,000)
    eval=+100ms: DGaze=3.10  persist=2.90  MISMATCH
    eval=+300ms: DGaze=6.00  persist=6.40  matched
"""
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
        f.write(log)
        path = f.name
    m = logs.parse_matrix(path)
    os.unlink(path)
    assert set(m) == {(100, 100), (100, 300), (300, 100), (300, 300)}
    assert m[(100, 100)]["P001"] == (2.80, 3.10)
    assert m[(300, 100)]["P002"] == (3.10, 2.90)
    # persistence must depend only on arrival time, never on the training horizon --
    # the same invariant the sweep itself asserts
    for ev in (100, 300):
        a = {p: v[1] for p, v in m[(100, ev)].items()}
        b = {p: v[1] for p, v in m[(300, ev)].items()}
        assert a == b


def test_matrix_generation_is_skipped_cleanly_when_unrun():
    """The document must keep building before the jitter sweep has been run."""
    if mt.matrix_log() is None:
        mt.tbl_matrix()          # must not raise
    else:
        assert "Arrives late" in body("tbl_matrix.tex")


def test_matrix_diagonal_reproduces_the_headline_result():
    """The strongest available check on the mismatch sweep: run on the same folds with the
    same horizons it must recover Table 6.2. A drift here means the sweep picked up a
    different cohort -- which is exactly how the 28-fold re-recording leak was caught."""
    path = mt.matrix_log()
    if path is None:
        return
    m, base = logs.parse_matrix(path), logs.parse_lopo(mt.BASE_LOG)
    assert len({p for k in m for p in m[k]}) == 16, "mismatch sweep must run on the 16 main cohort"
    for h in (100, 150, 300):
        pids = sorted(m[(h, h)])
        assert set(pids) == set(base[h]), f"fold set differs at {h} ms"
        dg = sum(m[(h, h)][p][0] for p in pids) / len(pids)
        ref = sum(base[h][p][0] for p in pids) / len(pids)
        assert abs(dg - ref) < 0.02, f"{h} ms diagonal {dg:.3f} vs headline {ref:.3f}"


def test_object_ablation_parser_and_generation():
    """Parses a seed-matched --ablate-objects log; skips cleanly before the sweep runs."""
    import tempfile
    log = """[fold 1/2] test=P001 (1 sess)  val=P002  train=1 sess
    +100ms: with_obj=2.800  no_obj=2.900  persist=3.100  gain=+3.45%
    +300ms: with_obj=6.300  no_obj=6.400  persist=6.800  gain=+1.56%
[fold 2/2] test=P002 (1 sess)  val=P001  train=1 sess
    +100ms: with_obj=2.600  no_obj=2.650  persist=2.900  gain=+1.89%
    +300ms: with_obj=6.000  no_obj=6.100  persist=6.400  gain=+1.64%
"""
    with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
        f.write(log)
        path = f.name
    a = logs.parse_object_ablation(path)
    os.unlink(path)
    assert set(a) == {100, 300}
    assert a[100]["P001"] == (2.80, 2.90, 3.10)
    # persistence must match the arm-independent baseline, as the sweep asserts
    assert a[300]["P002"][2] == 6.40
    if mt.objabl_log() is None:
        mt.tbl_objabl()          # must not raise
    else:
        assert len(rows("tbl_objabl.tex")) == 3


def test_signal_crossover_explains_the_object_ablation():
    """The correlation table is the mechanism behind the ablation, so the two must agree:
    gaze velocity must dominate where the object channels hurt, and lose where they do
    not. If that ordering ever flips, the explanation in the text is wrong."""
    import glob as _glob
    found = sorted(_glob.glob(os.path.join(mt.EVAL, "signal_*.log")))
    if not found:
        return
    s = logs.parse_signal(found[-1])
    assert s[100][0] > s[100][1], "gaze velocity must dominate at 100 ms"
    assert s[300][1] > s[300][0], "object offset must dominate by 300 ms"
    # and the ablation must show harm exactly where velocity dominates
    if mt.objabl_log():
        a = logs.parse_object_ablation(mt.objabl_log())
        pen = {ms: np.mean([a[ms][p][0] - a[ms][p][1] for p in a[ms]]) for ms in (100, 300)}
        assert pen[100] > 0 > pen[300] or pen[100] > pen[300], \
            "the ablation penalty must fall as object offset becomes more informative"


def test_matrix_records_the_harmful_overprediction_case():
    """The finding that changes a deployment decision must survive into the prose macro."""
    if mt.matrix_log() is None:
        return
    t = body("txt_matrix.tex")
    assert "worse" in t and "+300" in t


def test_inference_cost_is_small_against_the_latency_budget():
    """The trade-off claim: prediction must cost a negligible fraction of the 100 ms
    budget it is spent inside, or the bandwidth saving is not free."""
    inf = logs.parse_inference(mt.INFER_LOG)
    assert inf["params"] == 414338                              # matches sec:architecture
    assert inf["devices"]["cpu"][1][0] < 1.0                    # under 1 ms per prediction
    assert "0.18\\,ms" in body("txt_inference.tex")


def test_error_distribution_matches_prose():
    t = body("tbl_errdist.tex")
    assert "0.94" in t and "11.58" in t                         # +100 ms median, p95
    assert "3.75" in t and "19.98" in t                         # +300 ms median, p95


def test_ior_is_significant_at_100_and_null_at_300():
    r = rows("tbl_ior.tex")
    assert r[0].startswith("100") and "16\\,/\\,16" in r[0] and "$<0.0001$" in r[0]
    assert r[2].startswith("300") and "9\\,/\\,16" in r[2]


def test_region_payoff_matches_prose():
    r = [x for x in rows("tbl_region.tex") if "95\\%" in x]
    assert "$+74$\\%" in r[0]                                   # 100 ms, vs fixed
    assert "23.5" in r[2] and "25.1" in r[2] and "29.5" in r[2] and "$+13$\\%" in r[2]


def test_saliency_gain_stays_under_one_percent_in_the_deployment_range():
    for row in rows("tbl_saliency_authors.tex"):
        gain = (row.split("&")[-1].replace("\\\\", "").replace("\\%", "")
                   .replace("%", "").replace("$", ""))
        assert abs(float(gain.strip())) <= 1.1, row


def test_dataset_totals():
    assert "\\textbf{696{,}973}" in body("dataset_rows_agg.tex")
    assert len(rows("dataset_rows.tex")) == 16


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
