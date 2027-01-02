"""Render a validated VectorRace diff as a standalone, script-free report."""

from html import escape
from pathlib import Path


def _percent(value):
    return f"{value:.1%}"


def _rank(value):
    return str(value) if value is not None else "Outside top k"


def _recall(side):
    return _percent(side["own_exact_ann_recall"])


def _gate(gate):
    if gate["pass"] is None:
        return "Gate not configured", "Exit 0 · comparison completed"
    if gate["pass"]:
        return "Gate passed", "Exit 0 · all configured rules passed"
    reasons = []
    for failure in gate["failures"]:
        if failure["gate"] == "critical":
            q = escape(failure["query_id"])
            reasons.append(f"<li>{q}: own-exact recall dropped or a judged relevant hit was lost.</li>")
        else:
            rule = escape(failure["gate"].replace("_", " "))
            observed = _percent(failure["observed"])
            limit = failure.get("minimum", failure.get("maximum"))
            reasons.append(f"<li>{rule.title()}: {observed} observed, {_percent(limit)} required boundary.</li>")
    return "Gate failed", f"Exit 3 · regression<ul>{''.join(reasons)}</ul>"


def _table(caption, columns, rows):
    headers = "".join(f'<th scope="col">{column}</th>' for column in columns)
    body = "".join(
        "<tr>" + f'<th scope="row">{cells[0]}</th>' +
        "".join(f"<td>{cell}</td>" for cell in cells[1:]) + "</tr>"
        for cells in rows
    )
    return (f'<div class="scroll" tabindex="0" role="region" aria-label="{escape(caption)}">'
            f"<table><caption>{caption}</caption><thead><tr>{headers}</tr></thead>"
            f"<tbody>{body}</tbody></table></div>")


def _target_row(target, has_judgments, selected):
    baseline, candidate = target["baseline"], target["candidate"]
    recovery = candidate["recovery_status"]
    if recovery == "recovered":
        observed = next(obs for obs in candidate["probe_observations"]
                        if obs["probes"] > selected and obs["ann_rank"] is not None)
        recovery = (f'{observed["probes"]} probes · rank {observed["ann_rank"]} · '
                    f'{observed["median_us"]:.2f} μs')
    else:
        recovery = {
            "measured_no_recovery": "Absent at higher measured probes",
            "no_higher_probe_measured": "No higher probe measured",
            "present_at_selected_probe": "Present at selected probe",
        }[recovery]
    judgment = "Relevant" if target["expected"] else "Unjudged" if has_judgments else "No judgments"
    return (
        f'{escape(target["document_label"])}<small>{escape(target["document_id"])}</small>',
        judgment,
        _rank(baseline["exact_rank"]), _rank(baseline["selected_ann_rank"]),
        _rank(candidate["exact_rank"]), _rank(candidate["selected_ann_rank"]), recovery,
    )


def _query(row, critical, expanded, selected):
    label, query_id = escape(row["query_label"]), escape(row["query_id"])
    delta = row["own_exact_ann_recall_delta"]
    status = "Critical · " if critical else ""
    relevance = row.get("relevance")
    if relevance:
        judgment = (
            f'Judged recall (exact, ANN) · Baseline {_percent(relevance["baseline_exact_recall"])}, '
            f'{_percent(relevance["baseline_ann_recall"])} · Candidate '
            f'{_percent(relevance["candidate_exact_recall"])}, {_percent(relevance["candidate_ann_recall"])}.'
        )
    else:
        judgment = "No relevance judgments for this query."
    targets = [_target_row(target, bool(relevance), selected)
               for target in row["targets"]]
    table = _table("Ranked evidence by document",
                   ("Document", "Judgment", "Base exact", "Base ANN", "Candidate exact",
                    "Candidate ANN", "Candidate recovery"), targets)
    opened = " open" if expanded else ""
    return f"""<details{opened}>
      <summary><span><strong>{label}</strong><small>{status}{query_id}</small></span>
        <span class="comparison">{_recall(row['baseline'])} → {_recall(row['candidate'])}
        <strong class="{'drop' if delta < 0 else 'gain'}">{delta * 100:+.1f} pp</strong></span></summary>
      <div class="evidence"><p>Exact top-k overlap {_percent(row['exact_top_k_overlap'])}. {judgment}</p>
      <p>Selected ANN medians · baseline {row['baseline']['ann_median_us']:.2f} μs ·
        candidate {row['candidate']['ann_median_us']:.2f} μs.</p>{table}</div></details>"""


def render_diff(report):
    summary, gate = report["summary"], report["gate"]
    baseline, candidate = report["baseline"], report["candidate"]
    critical = set(gate["critical_queries"])
    status, explanation = _gate(gate)
    start = summary["baseline_mean_own_exact_ann_recall"]
    end = summary["candidate_mean_own_exact_ann_recall"]
    policy = []
    for key, label in (("minimum_mean", "Minimum mean"), ("minimum_worst", "Minimum worst"),
                       ("maximum_relative_mean_drop", "Maximum relative mean loss")):
        if gate[key] is not None:
            policy.append(f"{label} {_percent(gate[key])}")
    if critical:
        policy.append("Critical queries " + ", ".join(escape(q) for q in sorted(critical)))
    rule_text = f"<small>{' · '.join(policy)}</small>" if policy else ""
    ordered = sorted(report["queries"], key=lambda row: (
        row["query_id"] not in critical, row["own_exact_ann_recall_delta"], row["query_id"]))
    panels = "".join(_query(row, row["query_id"] in critical, i == 0, candidate["probes"]) for i, row in enumerate(ordered))
    css = Path(__file__).with_name("report").joinpath("diff.css").read_text(encoding="utf8")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Retrieval release diff · VectorRace</title><style>{css}</style></head>
<body><main>
<header><span>VectorRace / Release diff</span><a href="#queries">Inspect queries</a></header>
<section class="overview" aria-labelledby="headline">
 <div><h1 id="headline">Retrieval release diff</h1>
 <p>{escape(baseline['model'] or 'Unspecified baseline model')} → {escape(candidate['model'] or 'Unspecified candidate model')} ·
 {summary['queries']} paired {escape(report['split'])} queries ·
 {escape(report['metric'])} · top {report['k']}</p>
 <p>Baseline {baseline['probes']} probes · candidate {candidate['probes']} probes</p></div>
 <aside class="gate {'failed' if gate['pass'] is False else ''}" aria-label="CI gate">
 <h2>{status}</h2><div>{explanation}</div>{rule_text}</aside>
</section>
<section class="aggregate" aria-labelledby="aggregate">
 <h2 id="aggregate">Mean own-exact ANN recall</h2>
 <div class="metric">{_percent(start)} <span>→</span> {_percent(end)}</div>
 <p>Each ANN run is scored against its own model’s exact top {report['k']}.
 {len(summary['regressed_queries'])} of {summary['queries']} queries dropped.</p>
 <div class="bars"><label>Baseline <meter min="0" max="1" value="{start}">{_percent(start)}</meter></label>
 <label>Candidate <meter min="0" max="1" value="{end}">{_percent(end)}</meter></label></div>
</section>
<section id="queries"><h2>Query evidence</h2>
 <p>Critical queries appear first. Expand a query to see exact and approximate ranks, judgment coverage,
 and the first higher recorded candidate probe that recovered each missed target.</p>
 {panels}
</section>
<footer><h2>Evidence boundaries</h2>
 <p>{escape(report['identity_note'])}</p><p>{escape(report['relevance_note'])}</p>
 <p>Use the same authorization, filters and source snapshot across inputs. This report cannot verify those conditions.
 Own-exact recall uses recorded IDs at the cutoff, so tied documents can change the result.</p>
 <p>Native IVF saved runs. Probe timings are recorded local medians. This report contains no live pgvector measurements.</p>
 <small>Baseline report {escape(str(baseline['report_id']))} · Candidate report {escape(str(candidate['report_id']))}</small>
</footer>
</main></body></html>
"""
