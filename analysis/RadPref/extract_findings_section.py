"""Strip Impression sections from medgemma-style reports.

For reports with the format:
    Findings: <text>
    Impression: <text>

Only the Findings section is kept. Reports without this format are left as-is.
"""

import argparse
import json
import re


REPORT_COLS = ["ground_truth_report", "C1_report", "C2_report"]


def extract_findings_section(text: str) -> str:
    """Return only the Findings section if present, else return text unchanged."""
    # Match "Findings:" (case-insensitive) and capture everything up to
    # "Impression(s):", "Assessment:", or end of string.
    m = re.search(
        r"(?i)findings\s*:\s*(.*?)(?=\n\s*(?:impression[s]?|assessment)\s*:|\Z)",
        text,
        flags=re.DOTALL,
    )
    if m:
        return m.group(1).strip()
    return text


def process(data: list[dict]) -> tuple[list[dict], int]:
    changed = 0
    for sample in data:
        for col in REPORT_COLS:
            if col not in sample:
                continue
            original = sample[col]
            cleaned = extract_findings_section(original)
            if cleaned != original:
                sample[col] = cleaned
                changed += 1
    return data, changed


def main():
    parser = argparse.ArgumentParser(description="Extract Findings section from reports.")
    parser.add_argument("--input", required=True, help="Input JSON file")
    parser.add_argument("--output", required=True, help="Output JSON file")
    args = parser.parse_args()

    with open(args.input) as f:
        data = json.load(f)

    data, changed = process(data)

    with open(args.output, "w") as f:
        json.dump(data, f, indent=2)

    print(f"Done. {changed} report field(s) trimmed to Findings section only.")
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
