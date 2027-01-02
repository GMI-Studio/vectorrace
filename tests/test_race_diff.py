import copy
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from vectorbench.race.cli import main
from vectorbench.race.diff import diff_reports, load_json
from vectorbench.race.diff_html import render_diff

ROOT = Path(__file__).resolve().parents[1]


def sample(order, selected, model, k=2):
    scores = {i: 1 - n / 10 for n, i in enumerate(order)}

    def hits(ids):
        return [{"id": i, "score": scores[i], "list": 0 if i in selected else 1} for i in ids]

    return {
        "schema": "vectorrace/1", "count": len(order), "model": model, "dimensions": 2,
        "config": {"metric": "cosine", "k": k, "lists": 2, "probes": [1, 2]},
        "labels": [[i, f"Label {i}"] for i in sorted(order)],
        "entries": [{"id": "q", "label": "Query q", "split": "test", "expected": [],
                     "exact": {"hits": hits(order[:k]), "us": [100, 102]},
                     "ivf": {
                         "1": {"hits": hits(selected), "us": [10, 12]},
                         "2": {"hits": hits(order[:k]), "us": [80, 82]},
                     }}],
    }


class TestRaceDiff(unittest.TestCase):
    def setUp(self):
        self.b = sample("abcd", "ac", "base")
        self.c = sample("cbda", "bd", "candidate")

    def compare(self, **kwargs):
        return diff_reports(self.b, self.c, base_probes=1, candidate_probes=1, **kwargs)

    def test_actual_benchmark(self):
        b = load_json(ROOT / "docs/minilm/hashed.json")
        c = load_json(ROOT / "docs/minilm/report.json")
        r = diff_reports(b, c, base_probes=1, candidate_probes=1)
        s = r["summary"]
        self.assertAlmostEqual(s["baseline_mean_own_exact_ann_recall"], 0.325)
        self.assertAlmostEqual(s["candidate_mean_own_exact_ann_recall"], 0.8)
        self.assertAlmostEqual(s["mean_exact_top_k_overlap"], 0.175)
        self.assertEqual(s["regressed_queries"], ["test-6"])
        self.assertFalse(r["content_identity_verified"])
        self.assertNotIn("relevance", s)

    def test_relevance_decomposition(self):
        r = self.compare(qrels={"q": ["Label a", "b"]})
        row = r["queries"][0]
        rel = row["relevance"]
        self.assertEqual(rel["relevant_document_ids"], ["a", "b"])
        self.assertEqual(rel["exact_ranking_effect"], -0.5)
        self.assertEqual(rel["ann_approximation_effect"], 0.5)
        self.assertEqual(rel["observed_ann_relevance_delta"], 0)
        self.assertEqual(row["newly_missed_expected_ids"], ["a"])
        self.assertEqual(row["candidate_measured_recovery"], [{"document_id": "c", "probes": 2,
                                                             "ann_rank": 1, "median_us": 81.0}])
        rel = self.compare(qrels={"q":["a","c"]})["queries"][0]["relevance"]
        self.assertEqual(rel["ann_approximation_effect"], -1)
        self.assertEqual(rel["exact_ranking_effect"], 0)

    def test_qrels_and_metadata_validation(self):
        for qrels in ({"unknown":["a"]}, {"q":["unknown"]}, {"q":[]}, {"q":["a","Label a"]}):
            with self.assertRaises(ValueError):
                self.compare(qrels=qrels)
        for target, value in (("label","different"),("split","tune"),("expected",["a"])):
            c = copy.deepcopy(self.c)
            c["entries"][0][target] = value
            with self.assertRaisesRegex(ValueError,"metadata mismatch"):
                diff_reports(self.b,c,base_probes=1,candidate_probes=1)
        for r in (self.b, self.c):
            r["labels"][3][1] = "Label a"
        with self.assertRaisesRegex(ValueError,"ambiguous"):
            self.compare(qrels={"q":["Label a"]})
        self.c["labels"][0][1] = "mismatch"
        with self.assertRaisesRegex(ValueError,"labels mismatch"):
            self.compare()

    def test_gate_edge_cases(self):
        self.assertIsNone(self.compare()["gate"]["pass"])
        self.assertTrue(self.compare(min_mean=0.5,min_worst=0.5)["gate"]["pass"])
        self.assertFalse(self.compare(min_mean=0.50001)["gate"]["pass"])
        self.assertFalse(self.compare(qrels={"q":["a"]},critical=["q"])["gate"]["pass"])
        self.assertTrue(self.compare(critical=["q"])["gate"]["pass"])
        for kwargs in ({"min_mean":float("nan")},{"min_worst":-0.1},{"critical":["x"]},
                       {"critical":["q","q"]},{"split":"tune"}):
            with self.assertRaises(ValueError):
                self.compare(**kwargs)

    def test_report_expected_and_qrels_union(self):
        for r in (self.b, self.c):
            r["entries"][0]["expected"] = ["a"]
        row = self.compare()["queries"][0]
        self.assertEqual(row["relevance"]["judgment_sources"], ["report_expected"])
        self.assertEqual(row["newly_missed_expected_ids"], ["a"])
        row = self.compare(qrels={"q":["Label b"]})["queries"][0]
        self.assertEqual(row["expected_ids"], ["a","b"])
        self.assertEqual(row["relevance"]["judgment_sources"], ["report_expected","external_qrels"])
        target = next(x for x in row["targets"] if x["document_id"] == "c")
        self.assertEqual(target["candidate"]["recovery_status"], "recovered")
        self.assertEqual(target["document_label"], "Label c")
        target = next(x for x in row["targets"] if x["document_id"] == "a")
        self.assertEqual(target["candidate"]["recovery_status"], "measured_no_recovery")

    def test_relative_gate(self):
        b = load_json(ROOT/"docs/minilm/report.json")
        c = load_json(ROOT/"docs/minilm/hashed.json")
        r = diff_reports(b,c,base_probes=1,candidate_probes=1,max_relative_mean_drop=0.5)
        self.assertAlmostEqual(r["summary"]["relative_mean_ann_recall_drop"], 0.59375)
        self.assertFalse(r["gate"]["pass"])
        r = diff_reports(b,c,base_probes=1,candidate_probes=1,max_relative_mean_drop=0.6)
        self.assertTrue(r["gate"]["pass"])

    def test_relative_gate_includes_exact_threshold(self):
        baseline = sample("abcdefg", "abcdf", "base", k=5)
        candidate = sample("abcdefg", "abcdf", "candidate", k=5)
        for report, selected in ((baseline, "abcdf"), (candidate, "abcfg")):
            row = sample("abcdefg", selected, report["model"], k=5)["entries"][0]
            row.update(id="q2", label="Query q2")
            report["entries"].append(row)

        result = diff_reports(baseline, candidate, base_probes=1, candidate_probes=1,
                              min_mean=0.7, max_relative_mean_drop=0.125)
        self.assertEqual(result["summary"]["baseline_mean_own_exact_ann_recall"], 0.8)
        self.assertEqual(result["summary"]["candidate_mean_own_exact_ann_recall"], 0.7)
        self.assertEqual(result["summary"]["relative_mean_ann_recall_drop"], 0.125)
        self.assertTrue(result["gate"]["pass"])

        result = diff_reports(baseline, candidate, base_probes=1, candidate_probes=1,
                              max_relative_mean_drop=0.12499999999999999)
        self.assertFalse(result["gate"]["pass"])
        self.assertEqual(result["gate"]["failures"][0]["gate"], "max_relative_mean_drop")

    def test_bad_measurement_rejected(self):
        mutations = [
            lambda r: r["config"].update(k=3),
            lambda r: r["entries"][0]["ivf"]["1"]["hits"][0].update(score=0.42),
            lambda r: r["entries"][0]["exact"]["hits"][0].update(score=2),
            lambda r: r["entries"][0]["ivf"]["1"].update(us=[-1]),
            lambda r: r["entries"][0]["ivf"]["2"].update(hits=r["entries"][0]["ivf"]["1"]["hits"]),
            lambda r: r["entries"][0]["ivf"].pop("2"),
        ]
        for mutate in mutations:
            c = copy.deepcopy(self.c)
            mutate(c)
            with self.assertRaises(ValueError):
                diff_reports(self.b,c,base_probes=1,candidate_probes=1)

    def test_cli_status_and_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp)/name for name in ("base.json","cand.json")]
            for path, report in zip(paths,(self.b,self.c),strict=True):
                path.write_text(json.dumps(report))
            argv = ["diff",*map(str,paths),"--base-probes","1","--candidate-probes","1","--json"]
            out, err = StringIO(), StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(main(argv+["--min-mean","0.9"]),3)
            self.assertFalse(json.loads(out.getvalue())["gate"]["pass"])
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                self.assertEqual(main(argv),0)
                self.assertEqual(main(argv+["--min-mean","nan"]),2)
                paths[0].write_text('{"schema":"x","schema":"y"}')
                self.assertEqual(main(argv),2)


    def test_html_on_failed_gate_and_preserve_existing_output(self):
        self.b["entries"][0]["label"] = self.c["entries"][0]["label"] = "<random & integer>"
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            base, cand, qrels, html = (folder / name for name in (
                "base.json", "cand.json", "qrels.json", "diff.html"))
            for path, report in ((base, self.b), (cand, self.c), (qrels, {"q": ["c"]})):
                path.write_text(json.dumps(report), encoding="utf8")
            args = ["diff", str(base), str(cand), "--base-probes", "1", "--candidate-probes",
                    "1", "--min-mean", "0.9", "--qrels", str(qrels), "--html", str(html)]
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                self.assertEqual(main(args), 3)
                page = html.read_text(encoding="utf8")
                self.assertIn("Gate failed", page)
                self.assertIn("2 probes · rank 1 · 81.00 μs", page)
                self.assertIn("Judged recall", page)
                self.assertIn("&lt;random &amp; integer&gt;", page)
                self.assertNotIn("<random & integer>", page)
                self.assertEqual(main(args), 2)
                self.assertEqual(html.read_text(encoding="utf8"), page)

    def test_html_demo_plots_mean_and_critical_on_the_same_scale(self):
        baseline = load_json(ROOT / "docs/minilm/hashed.json")
        candidate = load_json(ROOT / "docs/minilm/report.json")
        page = render_diff(diff_reports(baseline, candidate, base_probes=1, candidate_probes=1,
                                        critical=["test-6"]))
        self.assertLess(page.index("<h1"), page.index('id="recall"'))
        self.assertLess(page.index('id="recall"'), page.index('id="queries"'))
        self.assertIn("Gate failed", page)
        self.assertIn("Exit 3", page)
        self.assertIn("own-exact recall dropped", page)
        self.assertIn('<a href="#query-1">test-6 · random integer</a>', page)
        self.assertIn('<details class="query blocked" id="query-1">', page)
        self.assertEqual(page.count('<div class="ticks">'), 1)
        for style, actual in (("baseline", "32.5"), ("candidate", "80.0"),
                              ("baseline", "40.0"), ("regression", "20.0")):
            self.assertRegex(page, rf'class="fill {style}" style="width:{actual}%".*'
                                   rf'class="bar-value">{actual}%</span>')
        self.assertIn("+47.5 pp", page)
        self.assertIn("−20.0 pp", page)
        self.assertIn("Hashed TF-IDF → all-MiniLM-L6-v2", page)
        self.assertIn(candidate["model"], page)
        self.assertIn(candidate["id"], page)
        self.assertIn("source text/content identity is unverified", page)
        self.assertIn("No relevance judgments supplied.", page)
        self.assertNotIn('<th scope="col">Judgment</th>', page)
        self.assertIn('aria-describedby="query-1-scroll-hint"', page)
        self.assertIn('id="query-1-scroll-hint">Scroll sideways', page)

    def test_html_gate_states_and_offline_metadata(self):
        self.b["model"] = None
        self.c["model"] = '@custom<meta>&model'
        self.c["connection_string"] = "PRIVATE_CONNECTION_TEST_MARKER"
        self.c["vectors"] = ["PRIVATE_VECTOR_TEST_MARKER"]
        no_gate = render_diff(self.compare())
        self.assertIn("Gate not configured", no_gate)
        self.assertEqual(no_gate.count('<div class="chart-group">'), 1)
        self.assertIn("Unspecified model → @custom&lt;meta&gt;&amp;model", no_gate)
        self.assertIn("default-src 'none'", no_gate)
        self.assertNotIn("<script", no_gate)
        self.assertNotIn("PRIVATE_", no_gate)
        self.assertNotIn("custom<meta>", no_gate)
        self.assertIn("Baseline exact", no_gate)
        self.assertIn("baseline exact 101.00 μs, ANN 11.00 μs", no_gate)
        passed = render_diff(self.compare(min_mean=0.5, critical=["q"]))
        self.assertIn("Gate passed", passed)
        self.assertIn("Minimum mean <strong>50%</strong>", passed)
        self.assertIn('Critical queries <a href="#query-1">q</a>', passed)
        self.assertEqual(passed.count('<div class="chart-group">'), 2)
        failed = render_diff(self.compare(min_mean=0.50001, qrels={"q": ["a"]}, critical=["q"]))
        self.assertIn("Candidate mean recall was 50%, with at least 50.001% required.", failed)
        self.assertIn("lost 1 judged relevant hit", failed)
        self.assertIn("Newly missed judged IDs · a", failed)
        self.assertIn('<th scope="col">Judgment</th>', failed)
        self.assertNotIn("own-exact recall dropped", failed)


if __name__ == "__main__":
    unittest.main()
