#!/usr/bin/env python3
"""
compare_models.py

Compares GPT and MedGemma CRIMSON scoring outputs against user annotations.
Totals errors per category across all patients, then calculates MAE for each
error category between each model and the user annotations.
"""

import json
import argparse
import numpy as np
from pathlib import Path

# All error categories tracked in CRIMSON error_counts
CRIMSON_ERROR_CATEGORIES = [
    "false_findings",
    "missing_findings",
    "attribute_errors",
    "location_errors",
    "severity_errors",
    "descriptor_errors",
    "measurement_errors",
    "certainty_errors",
    "unspecific_errors",
    "overinterpretation_errors",
    "temporal_errors",
]

# User annotation attribute keys → CRIMSON error_counts keys
USER_ATTR_TO_CRIMSON = {
    "location": "location_errors",
    "severity": "severity_errors",
    "measurement": "measurement_errors",
    "overinterpretation": "overinterpretation_errors",
}

# Categories present in user annotations (others will always be 0 for user)
USER_AVAILABLE_CATEGORIES = {
    "false_findings",
    "missing_findings",
    "attribute_errors",
    "location_errors",
    "severity_errors",
    "measurement_errors",
    "overinterpretation_errors",
}


def load_json(path):
    with open(path) as f:
        return json.load(f)


def mae_std(pred, target, bootstrap=True, n_bootstrap=1000, seed=42):
    """Compute standard deviation of the MAE estimate.

    If bootstrap=True: resamples (pred, target) pairs with replacement,
    computes MAE on each resample, returns std of bootstrap distribution.
    If bootstrap=False: returns std of the absolute errors divided by sqrt(n)
    (i.e. the standard error of the mean of absolute errors).
    """
    abs_errors = np.abs(pred - target)
    n = len(abs_errors)
    if bootstrap:
        rng = np.random.RandomState(seed)
        boot_maes = np.empty(n_bootstrap)
        for b in range(n_bootstrap):
            idx = rng.randint(0, n, size=n)
            boot_maes[b] = abs_errors[idx].mean()
        return float(boot_maes.std())
    else:
        return float(abs_errors.std(ddof=1) / np.sqrt(n))


def extract_user_error_counts(annotation):
    """Extract error counts from a single user annotation (C1 or C2).

    Maps the user annotation structure to CRIMSON error_counts format:
      - finding_errors with error_type=="false" → false_findings
      - finding_errors with error_type=="attribute" → attribute_errors (total)
        plus per-attribute subcategory (location_errors, severity_errors, etc.)
      - missing_findings dict length → missing_findings
    """
    counts = {cat: 0 for cat in CRIMSON_ERROR_CATEGORIES}

    finding_errors = annotation.get("finding_errors", {})
    for _, err in finding_errors.items():
        if err.get("error_type") == "false":
            counts["false_findings"] += 1
        elif err.get("error_type") == "attribute":
            attrs = err.get("attributes", {})
            for attr_name in attrs:
                crimson_cat = USER_ATTR_TO_CRIMSON.get(attr_name)
                if crimson_cat:
                    counts[crimson_cat] += 1
                counts["attribute_errors"] += 1

    missing = annotation.get("missing_findings", {})
    counts["missing_findings"] = len(missing)

    return counts


def extract_crimson_error_counts(entry, candidate):
    """Extract error counts from a CRIMSON output entry for C1 or C2."""
    full_key = f"crimson_{candidate}_full"
    full = entry.get(full_key)
    if not full:
        return None

    error_counts = full.get("error_counts", {})
    return {cat: error_counts.get(cat, 0) for cat in CRIMSON_ERROR_CATEGORIES}


def main():
    parser = argparse.ArgumentParser(
        description="Compare GPT vs MedGemma CRIMSON scores against user annotations"
    )
    parser.add_argument(
        "--gpt-scores",
        type=str,
    )
    parser.add_argument(
        "--medgemma-scores",
        type=str,
    )
    parser.add_argument(
        "--user-annotations",
        type=str,
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to save results as JSON",
    )
    parser.add_argument(
        "--per-case",
        action="store_true",
        help="Print per-case error counts",
    )
    parser.add_argument(
        "--no-bootstrap",
        action="store_true",
        help="Use analytic SEM instead of bootstrap for MAE std",
    )
    parser.add_argument(
        "--n-bootstrap",
        type=int,
        default=1000,
        help="Number of bootstrap resamples for MAE std (default: 1000)",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    gpt_data = load_json(args.gpt_scores)
    medgemma_data = load_json(args.medgemma_scores)
    user_data = load_json(args.user_annotations)
    annotations = user_data["annotations"]

    # Index model outputs by case ID
    gpt_by_id = {entry["id"]: entry for entry in gpt_data}
    medgemma_by_id = {entry["id"]: entry for entry in medgemma_data}

    # ------------------------------------------------------------------
    # Match cases and extract per-case error counts
    # ------------------------------------------------------------------
    gpt_errors = []
    medgemma_errors = []
    user_errors = []
    case_labels = []

    skipped = 0
    for case_id, annotation in annotations.items():
        if case_id not in gpt_by_id or case_id not in medgemma_by_id:
            skipped += 1
            continue

        gpt_entry = gpt_by_id[case_id]
        medgemma_entry = medgemma_by_id[case_id]

        for candidate in ["C1", "C2"]:
            user_ann = annotation.get(candidate)
            if user_ann is None:
                continue

            user_counts = extract_user_error_counts(user_ann)
            gpt_counts = extract_crimson_error_counts(gpt_entry, candidate)
            medgemma_counts = extract_crimson_error_counts(medgemma_entry, candidate)

            if gpt_counts is None or medgemma_counts is None:
                skipped += 1
                continue

            gpt_errors.append(gpt_counts)
            medgemma_errors.append(medgemma_counts)
            user_errors.append(user_counts)
            case_labels.append(f"{case_id[:30]}…_{candidate}")

    n = len(case_labels)
    print(f"\nMatched {n} case-candidate pairs  (skipped {skipped})\n")

    if n == 0:
        print("No matched cases found. Check IDs across files.")
        return

    # ------------------------------------------------------------------
    # Per-case breakdown (optional)
    # ------------------------------------------------------------------
    if args.per_case:
        for i, label in enumerate(case_labels):
            print(f"\n--- {label} ---")
            print(f"  {'Category':<28} {'GPT':>6} {'MedGemma':>10} {'User':>6}")
            for cat in CRIMSON_ERROR_CATEGORIES:
                g = gpt_errors[i][cat]
                m = medgemma_errors[i][cat]
                u = user_errors[i][cat]
                flag = " *" if g != u or m != u else ""
                print(f"  {cat:<28} {g:>6} {m:>10} {u:>6}{flag}")
        print()

    # ------------------------------------------------------------------
    # Totals and MAE
    # ------------------------------------------------------------------
    header = (
        f"{'Category':<28} {'GPT Tot':>8} {'MG Tot':>8} {'User Tot':>8} "
        f"{'MAE GPT':>12} {'MAE MG':>12}"
    )
    sep = "=" * len(header)

    use_bootstrap = not args.no_bootstrap
    if use_bootstrap:
        print(f"  (bootstrap std over {args.n_bootstrap} resamples)")
    else:
        print(f"  (analytic SEM: std/sqrt(n))")
    print(sep)
    print(header)
    print(sep)

    results = {}
    for cat in CRIMSON_ERROR_CATEGORIES:
        gpt_vals = np.array([e[cat] for e in gpt_errors], dtype=float)
        mg_vals = np.array([e[cat] for e in medgemma_errors], dtype=float)
        usr_vals = np.array([e[cat] for e in user_errors], dtype=float)

        gpt_total = int(gpt_vals.sum())
        mg_total = int(mg_vals.sum())
        usr_total = int(usr_vals.sum())

        mae_gpt = float(np.mean(np.abs(gpt_vals - usr_vals)))
        mae_mg = float(np.mean(np.abs(mg_vals - usr_vals)))
        std_gpt = mae_std(gpt_vals, usr_vals, bootstrap=use_bootstrap, n_bootstrap=args.n_bootstrap)
        std_mg = mae_std(mg_vals, usr_vals, bootstrap=use_bootstrap, n_bootstrap=args.n_bootstrap)

        note = ""
        if cat not in USER_AVAILABLE_CATEGORIES:
            note = "  (no user annot.)"

        gpt_str = f"{mae_gpt:.4f}±{std_gpt:.4f}"
        mg_str  = f"{mae_mg:.4f}±{std_mg:.4f}"
        print(
            f"{cat:<28} {gpt_total:>8} {mg_total:>8} {usr_total:>8} "
            f"{gpt_str:>12} {mg_str:>12}{note}"
        )

        results[cat] = {
            "gpt_total": gpt_total,
            "medgemma_total": mg_total,
            "user_total": usr_total,
            "mae_gpt_vs_user": round(mae_gpt, 4),
            "mae_gpt_std": round(std_gpt, 4),
            "mae_medgemma_vs_user": round(mae_mg, 4),
            "mae_medgemma_std": round(std_mg, 4),
        }

    print(sep)

    # ------------------------------------------------------------------
    # CRIMSON score summary (C1 and C2 pooled as independent samples)
    # ------------------------------------------------------------------
    gpt_scores_all, mg_scores_all, user_ratings_all = [], [], []

    for case_id, annotation in annotations.items():
        if case_id not in gpt_by_id or case_id not in medgemma_by_id:
            continue
        ge = gpt_by_id[case_id]
        me = medgemma_by_id[case_id]

        for cand in ["C1", "C2"]:
            ann = annotation.get(cand)
            if ann is None or ann.get("rating") is None:
                continue
            gpt_scores_all.append(ge.get(f"crimson_{cand}", 0))
            mg_scores_all.append(me.get(f"crimson_{cand}", 0))
            user_ratings_all.append(ann["rating"])

    if gpt_scores_all:
        g = np.array(gpt_scores_all)
        m = np.array(mg_scores_all)
        u = np.array(user_ratings_all)
        print(f"\nCRIMSON Score Summary ({len(g)} independent samples, C1+C2 pooled):")
        print(f"  GPT CRIMSON      {g.mean():>7.4f} ± {g.std():.4f}")
        print(f"  MedGemma CRIMSON {m.mean():>7.4f} ± {m.std():.4f}")
        print(f"  User Rating      {u.mean():>7.4f} ± {u.std():.4f}")

    # ------------------------------------------------------------------
    # Save results
    # ------------------------------------------------------------------
    if args.output:
        output = {
            "n_matched_pairs": n,
            "error_category_results": results,
        }
        with open(args.output, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
