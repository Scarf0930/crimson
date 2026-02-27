"""Severity accuracy analysis: compare CRIMSON model error classifications
against human radiologist ground-truth annotations.

Workflow
-------
1. For each annotated case + candidate (C1/C2), match CRIMSON-extracted
   findings back to the original finding indices in the ground-truth and
   candidate lists using literal string matching.
2. Translate CRIMSON error classifications into the same index space as the
   human annotations.
3. Compare error types: correct_match / false / missing / attribute.
4. When error types agree, compare severity / clinical significance.

When multiple --scores files are given, only findings that are matched in
**all** score files are included so that n is identical across comparisons.
Each score file is still evaluated independently against the human GT.

Usage
-----
    python -m error_analysis.severity_accuracy \
        --scores  scores_medgemma.json scores_gpt.json \
        --annotations RadPref/annotations/user_1.json \
        [--output error_analysis/results.json]
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


# ---------------------------------------------------------------------------
# String-based finding matching
# ---------------------------------------------------------------------------
def match_findings(crimson_ref_texts, gt_findings,
                   crimson_pred_texts, cand_findings):
    """Match CRIMSON-extracted findings → original indices via string matching.

    Three-pass matching:
      1. Exact string match.
      2. Case-insensitive / stripped match.
      3. Substring containment (handles splits / merges by CRIMSON).

    Returns (ref_mapping, pred_mapping) where each is
    dict[int (crimson_idx)] → int | None (original_idx).
    """

    def _match(model_texts, original_texts):
        mapping = {}
        used = set()

        # Pass 1: exact match
        for mi, mt in enumerate(model_texts):
            for oi, ot in enumerate(original_texts):
                if oi not in used and mt == ot:
                    mapping[mi] = oi
                    used.add(oi)
                    break

        # Pass 2: case-insensitive / stripped match
        for mi, mt in enumerate(model_texts):
            if mi in mapping:
                continue
            mt_norm = mt.strip().lower()
            for oi, ot in enumerate(original_texts):
                if oi not in used and ot.strip().lower() == mt_norm:
                    mapping[mi] = oi
                    used.add(oi)
                    break

        # Pass 3: substring containment (handles splits / merges)
        for mi, mt in enumerate(model_texts):
            if mi in mapping:
                continue
            mt_norm = mt.strip().lower()
            for oi, ot in enumerate(original_texts):
                if oi not in used:
                    ot_norm = ot.strip().lower()
                    if ot_norm in mt_norm or mt_norm in ot_norm:
                        mapping[mi] = oi
                        used.add(oi)
                        break

        # Unmatched → None
        for mi in range(len(model_texts)):
            if mi not in mapping:
                mapping[mi] = None

        return mapping

    ref_mapping = _match(crimson_ref_texts, gt_findings)
    pred_mapping = _match(crimson_pred_texts, cand_findings)
    return ref_mapping, pred_mapping


# ---------------------------------------------------------------------------
# Classification helpers
# ---------------------------------------------------------------------------
def classify_candidate_human(cand_ann, num_findings):
    """Classify each candidate finding from the human annotation.

    Returns dict[finding_idx] → dict with keys: type, clinical_significance,
    attributes.
    """
    finding_errors = cand_ann.get("finding_errors", {})
    cls = {}
    for idx in range(num_findings):
        err = finding_errors.get(str(idx))
        if err is None:
            cls[idx] = {"type": "correct_match"}
        elif err["error_type"] == "false":
            cls[idx] = {
                "type": "false",
                "clinical_significance": err.get("clinical_significance"),
            }
        elif err["error_type"] == "attribute":
            cls[idx] = {
                "type": "attribute",
                "attributes": err.get("attributes", {}),
            }
        else:
            cls[idx] = {"type": err["error_type"]}
    return cls


def classify_gt_human(cand_ann, num_gt):
    """Classify each GT finding as present or missing from human annotation.

    Returns dict[gt_idx] → dict with keys: type, clinical_significance.
    """
    missing = cand_ann.get("missing_findings", {})
    cls = {}
    for idx in range(num_gt):
        m = missing.get(str(idx))
        if m is None:
            cls[idx] = {"type": "present"}
        else:
            cls[idx] = {
                "type": "missing",
                "clinical_significance": m.get("clinical_significance"),
            }
    return cls


def classify_candidate_crimson(raw_eval):
    """Classify each predicted finding from CRIMSON output.

    Returns dict[pred_id] → dict (same shape as human classification).
    """
    errors = raw_eval.get("errors", {})
    pred_findings = raw_eval.get("predicted_findings", [])
    matched = raw_eval.get("matched_findings", [])

    false_ids = set(errors.get("false_findings", []))

    # Group attribute errors by pred_id
    attr_by_pred = defaultdict(list)
    for ae in errors.get("attribute_errors", []):
        attr_by_pred[ae["pred_id"]].append(ae)

    matched_pred_ids = {m["pred_id"] for m in matched}

    cls = {}
    for pf in pred_findings:
        pid = pf["id"]
        if pid in false_ids:
            cls[pid] = {
                "type": "false",
                "clinical_significance": pf.get("clinical_significance"),
            }
        elif pid in attr_by_pred:
            attrs = {}
            for ae in attr_by_pred[pid]:
                for et in ae.get("error_types", []):
                    attrs[et] = ae.get("severity")
            cls[pid] = {"type": "attribute", "attributes": attrs}
        elif pid in matched_pred_ids:
            cls[pid] = {"type": "correct_match"}
        else:
            cls[pid] = {"type": "correct_match"}
    return cls


def classify_gt_crimson(raw_eval):
    """Classify each reference finding from CRIMSON output (missing/present).

    Returns dict[ref_id] → dict with type, clinical_significance.
    """
    errors = raw_eval.get("errors", {})
    ref_findings = raw_eval.get("reference_findings", [])
    missing_ids = set(errors.get("missing_findings", []))

    cls = {}
    for rf in ref_findings:
        rid = rf["id"]
        if rid in missing_ids:
            cls[rid] = {
                "type": "missing",
                "clinical_significance": rf.get("clinical_significance"),
            }
        else:
            cls[rid] = {"type": "present"}
    return cls


# ---------------------------------------------------------------------------
# Per-case analysis
# ---------------------------------------------------------------------------
def _build_records(sample, annotation, label, ref_mapping, pred_mapping):
    """Build comparison records for one case-candidate pair."""
    records = []
    nfi = annotation.get("new_finding_indices", {})
    gt_findings = sample["ground_truth_findings"]
    cand_findings = sample[f"{label}_findings"]
    raw_eval = sample[f"crimson_{label}_full"]["raw_evaluation"]
    cand_ann = annotation.get(label, {})

    # ID lists from CRIMSON output
    ref_ids = [rf["id"] for rf in raw_eval.get("reference_findings", [])]
    pred_ids = [pf["id"] for pf in raw_eval.get("predicted_findings", [])]

    # Reverse mappings: original_idx → crimson_id
    orig_gt_to_ref = {}
    for ci, oi in ref_mapping.items():
        if oi is not None and ci < len(ref_ids):
            orig_gt_to_ref.setdefault(oi, ref_ids[ci])

    orig_cand_to_pred = {}
    for ci, oi in pred_mapping.items():
        if oi is not None and ci < len(pred_ids):
            orig_cand_to_pred.setdefault(oi, pred_ids[ci])

    # Human + model classifications
    h_cand = classify_candidate_human(cand_ann, len(cand_findings))
    h_gt = classify_gt_human(cand_ann, len(gt_findings))
    m_cand = classify_candidate_crimson(raw_eval)
    m_gt = classify_gt_crimson(raw_eval)

    cand_new = set(nfi.get(label, []))
    gt_new = set(nfi.get("GT", []))

    # --- Candidate findings ---
    for idx in range(len(cand_findings)):
        human = h_cand.get(idx, {})
        pred_id = orig_cand_to_pred.get(idx)
        model = m_cand.get(pred_id, {}) if pred_id else {}
        records.append({
            "case_id": sample["id"],
            "candidate": label,
            "source": "candidate",
            "idx": idx,
            "text": cand_findings[idx],
            "is_new": idx in cand_new,
            "matched": pred_id is not None,
            "human_type": human.get("type"),
            "model_type": model.get("type"),
            "human_significance": human.get("clinical_significance"),
            "model_significance": model.get("clinical_significance"),
            "human_attributes": human.get("attributes"),
            "model_attributes": model.get("attributes"),
        })

    # --- GT findings (missing / present) ---
    for idx in range(len(gt_findings)):
        human = h_gt.get(idx, {})
        ref_id = orig_gt_to_ref.get(idx)
        model = m_gt.get(ref_id, {}) if ref_id else {}
        records.append({
            "case_id": sample["id"],
            "candidate": label,
            "source": "ground_truth",
            "idx": idx,
            "text": gt_findings[idx],
            "is_new": idx in gt_new,
            "matched": ref_id is not None,
            "human_type": human.get("type"),
            "model_type": model.get("type"),
            "human_significance": human.get("clinical_significance"),
            "model_significance": model.get("clinical_significance"),
        })

    return records


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def compute_metrics(records):
    """Compute accuracy metrics from comparison records."""
    # Only consider findings that were matched to a CRIMSON finding
    matched = [r for r in records if r["matched"]]

    cand = [r for r in matched if r["source"] == "candidate"]
    gt = [r for r in matched if r["source"] == "ground_truth"]

    # --- Error-type accuracy (candidate findings) ---
    type_ok = sum(1 for r in cand if r["human_type"] == r["model_type"])
    type_conf = Counter((r["human_type"], r["model_type"]) for r in cand)

    # --- Missing / present accuracy (GT findings) ---
    miss_ok = sum(1 for r in gt if r["human_type"] == r["model_type"])
    miss_conf = Counter((r["human_type"], r["model_type"]) for r in gt)

    # --- Severity when error types agree ---
    # False findings
    false_both = [r for r in cand
                  if r["human_type"] == "false" and r["model_type"] == "false"]
    false_sig = sum(1 for r in false_both
                    if r["human_significance"] == r["model_significance"])

    # Missing findings
    miss_both = [r for r in gt
                 if r["human_type"] == "missing" and r["model_type"] == "missing"]
    miss_sig = sum(1 for r in miss_both
                   if r["human_significance"] == r["model_significance"])

    # Attribute errors
    attr_both = [r for r in cand
                 if r["human_type"] == "attribute" and r["model_type"] == "attribute"]
    attr_sev_ok, attr_sev_total = 0, 0
    for r in attr_both:
        ha = r.get("human_attributes") or {}
        ma = r.get("model_attributes") or {}
        common = set(ha) & set(ma)
        for a in common:
            attr_sev_total += 1
            if ha[a] == ma[a]:
                attr_sev_ok += 1

    # Significance confusion matrices
    false_sig_conf = Counter(
        (r["human_significance"], r["model_significance"]) for r in false_both)
    miss_sig_conf = Counter(
        (r["human_significance"], r["model_significance"]) for r in miss_both)

    # --- Combined severity across all error types ---
    # Collect (human_sev, model_sev) pairs from false, missing, and attribute
    all_sev_pairs = []
    for r in false_both:
        all_sev_pairs.append((r["human_significance"], r["model_significance"]))
    for r in miss_both:
        all_sev_pairs.append((r["human_significance"], r["model_significance"]))
    for r in attr_both:
        ha = r.get("human_attributes") or {}
        ma = r.get("model_attributes") or {}
        for a in set(ha) & set(ma):
            all_sev_pairs.append((ha[a], ma[a]))

    all_sev_ok = sum(1 for h, m in all_sev_pairs if h == m)
    all_sev_conf = Counter(all_sev_pairs)

    def _pct(n, d):
        return f"{n/d:.1%}" if d else "N/A"

    return {
        "candidate_error_type": {
            "accuracy": type_ok / len(cand) if cand else None,
            "correct": type_ok,
            "total": len(cand),
            "confusion": {f"{h}->{m}": c for (h, m), c in sorted(type_conf.items())},
        },
        "gt_missing_present": {
            "accuracy": miss_ok / len(gt) if gt else None,
            "correct": miss_ok,
            "total": len(gt),
            "confusion": {f"{h}->{m}": c for (h, m), c in sorted(miss_conf.items())},
        },
        "severity_agreement": {
            "all_error_types": {
                "severity_accuracy": all_sev_ok / len(all_sev_pairs) if all_sev_pairs else None,
                "correct": all_sev_ok,
                "total": len(all_sev_pairs),
                "confusion": {f"{h}->{m}": c for (h, m), c in sorted(all_sev_conf.items())},
            },
            "false_findings": {
                "significance_accuracy": false_sig / len(false_both) if false_both else None,
                "correct": false_sig,
                "total": len(false_both),
                "confusion": {f"{h}->{m}": c for (h, m), c in sorted(false_sig_conf.items())},
            },
            "missing_findings": {
                "significance_accuracy": miss_sig / len(miss_both) if miss_both else None,
                "correct": miss_sig,
                "total": len(miss_both),
                "confusion": {f"{h}->{m}": c for (h, m), c in sorted(miss_sig_conf.items())},
            },
            "attribute_errors": {
                "severity_accuracy": attr_sev_ok / attr_sev_total if attr_sev_total else None,
                "correct": attr_sev_ok,
                "total": attr_sev_total,
            },
        },
        "unmatched_findings": sum(1 for r in records if not r["matched"]),
        "total_findings": len(records),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def _record_key(r):
    """Unique key for a finding across score files."""
    return (r["case_id"], r["candidate"], r["source"], r["idx"])


def _build_all_records(scores_path, annotations):
    """Load one scores file, run string matching, return records list."""
    with open(scores_path) as f:
        scores = json.load(f)
    scores_by_id = {s["id"]: s for s in scores}

    mappings = {}  # (case_id, label) → (ref_mapping, pred_mapping)
    for case_id, ann in annotations.items():
        if ann.get("needs_review"):
            continue
        sample = scores_by_id.get(case_id)
        if sample is None:
            continue
        for label in ["C1", "C2"]:
            full_key = f"crimson_{label}_full"
            if full_key not in sample or not sample[full_key]:
                continue
            raw_eval = sample[full_key].get("raw_evaluation", {})
            crimson_ref = [rf["finding"] for rf in raw_eval.get("reference_findings", [])]
            crimson_pred = [pf["finding"] for pf in raw_eval.get("predicted_findings", [])]
            ref_m, pred_m = match_findings(
                crimson_ref, sample["ground_truth_findings"],
                crimson_pred, sample[f"{label}_findings"])
            mappings[(case_id, label)] = (ref_m, pred_m)

    records = []
    for case_id, ann in annotations.items():
        if ann.get("needs_review"):
            continue
        sample = scores_by_id.get(case_id)
        if sample is None:
            continue
        for label in ["C1", "C2"]:
            if (case_id, label) not in mappings:
                continue
            ref_map, pred_map = mappings[(case_id, label)]
            recs = _build_records(sample, ann, label, ref_map, pred_map)
            records.extend(recs)
    return records


def _print_metrics(metrics, header):
    """Pretty-print metrics for one scores file."""
    print(f"\n{'=' * 60}")
    print(header)
    print("=" * 60)

    ce = metrics["candidate_error_type"]
    print(f"\n--- Candidate Finding: Error Type Classification ---")
    if ce["total"]:
        print(f"  Accuracy: {ce['accuracy']:.1%}  ({ce['correct']}/{ce['total']})")
        print(f"  Confusion (human → model):")
        for pair, count in sorted(ce["confusion"].items()):
            print(f"    {pair}: {count}")

    gm = metrics["gt_missing_present"]
    print(f"\n--- GT Finding: Missing / Present Detection ---")
    if gm["total"]:
        print(f"  Accuracy: {gm['accuracy']:.1%}  ({gm['correct']}/{gm['total']})")
        print(f"  Confusion (human → model):")
        for pair, count in sorted(gm["confusion"].items()):
            print(f"    {pair}: {count}")

    sev = metrics["severity_agreement"]
    print(f"\n--- Severity Agreement (when error type matches) ---")
    for cat_key in ["all_error_types", "false_findings", "missing_findings", "attribute_errors"]:
        cat = sev[cat_key]
        lbl = cat_key.replace("_", " ").title()
        total = cat.get("total", 0)
        acc_key = [k for k in cat if "accuracy" in k][0]
        if total:
            print(f"  {lbl}: {cat[acc_key]:.1%}  ({cat['correct']}/{total})")
            conf = cat.get("confusion", {})
            if conf:
                print(f"    Confusion:")
                for pair, count in sorted(conf.items()):
                    print(f"      {pair}: {count}")
        else:
            print(f"  {lbl}: N/A (0 cases)")


def main():
    parser = argparse.ArgumentParser(
        description="Compare CRIMSON error classifications against human annotations.")
    parser.add_argument("--scores", required=True, nargs="+",
                        help="One or more JSON files with CRIMSON-scored data. "
                             "When multiple are given, only findings matched in "
                             "ALL files are included (same n).")
    parser.add_argument("--annotations", required=True,
                        help="Human annotation JSON (e.g. user_1.json)")
    parser.add_argument("--output", default=None,
                        help="Save detailed JSON results to this path")
    args = parser.parse_args()

    # Load annotations
    with open(args.annotations) as f:
        ann_raw = json.load(f)
    annotations = ann_raw.get("annotations", ann_raw)

    # --- Build records for each scores file ---
    all_file_records = {}  # scores_path → list of records
    for sp in args.scores:
        name = Path(sp).stem
        print(f"Processing {name}...")
        all_file_records[sp] = _build_all_records(sp, annotations)

    # --- Determine common matched findings across all files ---
    # A finding key is (case_id, candidate, source, idx)
    matched_sets = []
    for sp, recs in all_file_records.items():
        matched_keys = {_record_key(r) for r in recs if r["matched"]}
        matched_sets.append(matched_keys)
        name = Path(sp).stem
        print(f"  {name}: {len(recs)} findings, {len(matched_keys)} matched")

    common_matched = set.intersection(*matched_sets) if matched_sets else set()
    print(f"\nCommon matched findings across all files: {len(common_matched)}")

    # --- Filter & compute metrics per file ---
    all_results = {}
    for sp, recs in all_file_records.items():
        name = Path(sp).stem
        # Keep only findings in the common set; mark others as unmatched
        filtered = []
        for r in recs:
            key = _record_key(r)
            r_copy = dict(r)
            if key not in common_matched:
                r_copy["matched"] = False
            filtered.append(r_copy)

        metrics = compute_metrics(filtered)
        all_results[name] = {"metrics": metrics, "records": filtered}

        _print_metrics(metrics, f"RESULTS: {name}")
        print(f"\n  Total findings: {metrics['total_findings']}")
        print(f"  Unmatched / excluded: {metrics['unmatched_findings']}")

    # Save
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nDetailed results saved to {args.output}")


if __name__ == "__main__":
    main()
