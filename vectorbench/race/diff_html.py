"""Render a validated VectorRace diff as a standalone, script-free report."""

from decimal import Decimal
from html import escape
from pathlib import Path


def _percent(value):
    return f"{value:.1%}"


def _gate_percent(value):
    # Preserve close threshold boundaries even when chart labels round them.
    return f"{(Decimal(str(value)) * 100).normalize():f}%"


def _delta(value):
    tone = "drop" if value < 0 else "gain" if value > 0 else "unchanged"
    text = f"{value * 100:+.1f}" if value else "0.0"
    return f'<span class="{tone}">{text.replace("-", "−")} pp</span>'


def _rank(value):
    return str(value) if value is not None else "Outside top k"


def _recall(side):
    return _percent(side["own_exact_ann_recall"])


def _gate(gate, query_links):
    status, title, explanation = {
        None: ("unconfigured", "Gate not configured", "Exit 0 · Comparison completed"),
        True: ("passed", "Gate passed", "Exit 0 · All configured rules passed"),
        False: ("failed", "Gate failed", "Exit 3 · Release blocked"),
    }[gate["pass"]]
    reasons = []
    for failure in gate["failures"]:
        if failure["gate"] == "critical":
            query = failure["query_id"]
            causes = []
            if failure["own_exact_ann_recall_delta"] < 0:
                causes.append("own-exact recall dropped")
            missed = failure["newly_missed_expected_ids"]
            if missed:
                count = len(missed)
                causes.append(f'lost {count} judged relevant {"hit" if count == 1 else "hits"}')
            reasons.append(f'<li><a href="#{query_links[query]}">{escape(query)}</a> · '
                           f'{" and ".join(causes)}</li>')
        else:
            rule = {"min_mean": "Candidate mean recall", "min_worst": "Candidate worst recall",
                    "max_relative_mean_drop": "Relative mean recall loss"}[failure["gate"]]
            observed = _gate_percent(failure["observed"])
            boundary = (f'at least {_gate_percent(failure["minimum"])}' if "minimum" in failure
                        else f'at most {_gate_percent(failure["maximum"])}')
            reasons.append(f"<li>{rule} was {observed}, with {boundary} required.</li>")
    reason_list = f'<ul class="gate-reasons">{"".join(reasons)}</ul>' if reasons else ""
    policy = [
        f"<li>{label} <strong>{_gate_percent(gate[key])}</strong></li>"
        for key, label in (("minimum_mean", "Minimum mean"), ("minimum_worst", "Minimum worst"),
                           ("maximum_relative_mean_drop", "Maximum relative mean loss"))
        if gate[key] is not None
    ]
    if gate["critical_queries"]:
        queries = ", ".join(f'<a href="#{query_links[q]}">{escape(q)}</a>'
                            for q in sorted(gate["critical_queries"]))
        policy.append(f"<li>Critical queries {queries}</li>")
    rules = f'<div class="gate-policy"><h2>Gate rules</h2><ul>{"".join(policy)}</ul></div>' if policy else ""
    return f"""<section class="verdict {status}" aria-labelledby="verdict">
      <div><p class="eyebrow">Release gate</p><h1 id="verdict">{title}</h1>
        <p class="exit">{explanation}</p>{reason_list}</div>{rules}
    </section>"""


def _chart_group(title, start, end, delta, subtitle=""):
    bars = "".join(
        f'<div class="bar-row"><span class="sr-only">{side.title()} </span>'
        f'<span class="track" aria-hidden="true"><span class="fill {style}" style="width:{value * 100}%">'
        f'</span></span><span class="bar-value">{_percent(value)}</span></div>'
        for side, style, value in (("baseline", "baseline", start),
                                   ("candidate", "regression" if delta < 0 else "candidate", end))
    )
    return f"""<div class="chart-group">
      <div class="chart-label"><h3>{title}</h3>{subtitle}</div>
      <div class="bar-pair">{bars}</div>
      <strong class="chart-delta">{_delta(delta)}</strong>
    </div>"""


def _model_name(model):
    if model == "python-tfidf-sha256-128-v1":
        return "Hashed TF-IDF"
    if not model:
        return "Unspecified model"
    return model.partition("@")[0].removeprefix("sentence-transformers/") or model


def _model(side, entry):
    probes = entry["probes"]
    dimensions = entry["dimensions"]
    dimension_label = f"{dimensions} dimensions · " if dimensions is not None else ""
    return f"""<div class="model">
      <p class="eyebrow"><i class="swatch {side.lower()}" aria-hidden="true"></i>{side}</p>
      <p class="model-name">{escape(_model_name(entry['model']))}</p>
      <p class="model-setting">{dimension_label}{probes} {'probe' if probes == 1 else 'probes'}</p>
      <dl><dt>Full model</dt><dd>{escape(entry['model'] or 'Unspecified')}</dd>
        <dt>Report ID</dt><dd>{escape(entry['report_id'] or 'Unavailable')}</dd></dl>
    </div>"""


def _table(caption, columns, rows, anchor):
    headers = "".join(f'<th scope="col">{column}</th>' for column in columns)
    body = "".join(
        "<tr>" + f'<th scope="row">{cells[0]}</th>' +
        "".join(f"<td>{cell}</td>" for cell in cells[1:]) + "</tr>"
        for cells in rows
    )
    hint = f"{anchor}-scroll-hint"
    return (f'<p class="scroll-hint" id="{hint}">Scroll sideways to see all rank and recovery columns.</p>'
            f'<div class="scroll" tabindex="0" role="region" aria-label="{escape(caption)}" '
            f'aria-describedby="{hint}">'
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
    judgment = ("Relevant" if target["expected"] else "Unjudged",) if has_judgments else ()
    return (
        f'{escape(target["document_label"])}<small>{escape(target["document_id"])}</small>',
        *judgment,
        _rank(baseline["exact_rank"]), _rank(baseline["selected_ann_rank"]),
        _rank(candidate["exact_rank"]), _rank(candidate["selected_ann_rank"]), recovery,
    )


def _query(row, critical, blocked, anchor, selected):
    label, query_id = escape(row["query_label"]), escape(row["query_id"])
    delta = row["own_exact_ann_recall_delta"]
    status = "Critical · " if critical else ""
    if blocked:
        status += "Gate failure · "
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
    judgment_column = ("Judgment",) if relevance else ()
    table = _table("Ranked evidence by document",
                   ("Document", *judgment_column, "Baseline exact", "Baseline ANN", "Candidate exact",
                    "Candidate ANN", "Candidate recovery"), targets, anchor)
    baseline, candidate = row["baseline"], row["candidate"]
    missed = ", ".join(escape(doc) for doc in row["newly_missed_expected_ids"])
    missed_note = f"<p>Newly missed judged IDs · {missed}</p>" if missed else ""
    return f"""<details class="query{' blocked' if blocked else ''}" id="{anchor}">
      <summary>
        <span class="query-name"><strong>{label}</strong><small>{status}{query_id}</small></span>
        <span class="comparison"><span class="sr-only">Baseline </span>{_recall(baseline)}
          <span aria-hidden="true">→</span><span class="sr-only"> to candidate </span>{_recall(candidate)}</span>
        <strong class="query-delta">{_delta(delta)}</strong>
      </summary>
      <div class="evidence"><p>Exact top-k overlap {_percent(row['exact_top_k_overlap'])}. {judgment}</p>{missed_note}
        <p>Local median times · baseline exact {baseline['exact_median_us']:.2f} μs, ANN {baseline['ann_median_us']:.2f} μs ·
          candidate exact {candidate['exact_median_us']:.2f} μs, ANN {candidate['ann_median_us']:.2f} μs.</p>
        {table}
      </div>
    </details>"""


def render_diff(report):
    summary, gate = report["summary"], report["gate"]
    baseline, candidate = report["baseline"], report["candidate"]
    critical = set(gate["critical_queries"])
    blocked = {failure["query_id"] for failure in gate["failures"] if failure["gate"] == "critical"}
    ordered = sorted(report["queries"], key=lambda row: (
        row["query_id"] not in blocked, row["query_id"] not in critical,
        row["own_exact_ann_recall_delta"], row["query_id"]))
    query_links = {row["query_id"]: f"query-{index}" for index, row in enumerate(ordered, 1)}
    panels = "".join(_query(row, row["query_id"] in critical, row["query_id"] in blocked,
                            query_links[row["query_id"]], candidate["probes"]) for row in ordered)
    start = summary["baseline_mean_own_exact_ann_recall"]
    end = summary["candidate_mean_own_exact_ann_recall"]
    shows_regression = end < start
    plot = _chart_group("Mean recall", start, end, end - start,
                        f"<p>{summary['queries']} paired {escape(report['split'])} queries</p>")
    if critical:
        # Gate failures and then the largest recall loss lead the query order.
        row = ordered[0]
        query_id = row["query_id"]
        subtitle = f'<p><a href="#{query_links[query_id]}">{escape(query_id)} · {escape(row["query_label"])}</a></p>'
        plot += _chart_group("Critical query", row["baseline"]["own_exact_ann_recall"],
                             row["candidate"]["own_exact_ann_recall"], row["own_exact_ann_recall_delta"], subtitle)
        shows_regression = shows_regression or row["own_exact_ann_recall_delta"] < 0
    loss_key = ('<li><i class="swatch regression" aria-hidden="true"></i>Candidate loss</li>'
                if shows_regression else "")
    regressed = len(summary["regressed_queries"])
    css = Path(__file__).with_name("report").joinpath("diff.css").read_text(encoding="utf8")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>Retrieval release diff · VectorRace</title><style>{css}</style></head>
<body><main>
<header><div class="brand"><strong class="wordmark">VectorRace</strong><span>Release diff</span></div>
  <a href="#queries">Query evidence ↓</a></header>
{_gate(gate, query_links)}
<section class="recall" aria-labelledby="recall">
  <div class="recall-heading"><h2 id="recall">Own-exact ANN recall</h2>
    <ul class="legend"><li><i class="swatch baseline" aria-hidden="true"></i>Baseline</li>
      <li><i class="swatch candidate" aria-hidden="true"></i>Candidate</li>{loss_key}</ul></div>
  <figure aria-labelledby="recall">
    <div class="chart-scale" aria-hidden="true">
      <div class="ticks"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div>
    </div>
    {plot}
    <figcaption>Each ANN run is scored against its own model’s exact top {report['k']} using
      {escape(report['metric'])}. {regressed} of {summary['queries']} queries dropped.</figcaption>
  </figure>
</section>
<details class="run-metadata">
  <summary>Run metadata <span>{escape(_model_name(baseline['model']))} → {escape(_model_name(candidate['model']))}</span></summary>
  <div class="model-list">{_model("Baseline", baseline)}{_model("Candidate", candidate)}</div>
</details>
<section id="queries" aria-labelledby="evidence-heading"><h2 id="evidence-heading">Query evidence</h2>
 <p>Expand a query to compare ranks, judgments, timings and measured candidate recovery.</p>
 {panels}
</section>
<footer><h2>Evidence boundaries</h2>
 <p>{escape(report['identity_note'])}</p><p>{escape(report['relevance_note'])}</p>
 <p>Use the same authorization, filters and source snapshot across inputs. This report cannot verify those conditions.
 Own-exact recall uses recorded IDs at the cutoff, so tied documents can change the result.</p>
 <p>Native IVF saved runs. Probe timings are recorded local medians. This report contains no live pgvector measurements.</p>
</footer>
</main></body></html>
"""
