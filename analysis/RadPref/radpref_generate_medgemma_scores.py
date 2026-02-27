"""Calculate CRIMSON and RadEval scores for RadPref preference data.

Two-phase pipeline:
  Phase 1 – CRIMSON  (finetuned MedGemma-4B with LoRA → sequential GPU)
  Phase 2 – RadEval  (GPU-bound local models → sequential per-sample)

Prompt customisation
--------------------
By default the CRIMSON prompt matches the training-time configuration
(significance examples, attribute guidelines, and context guidelines all
*excluded*).  Override with CLI flags or supply a custom prompt template
file via ``--prompt-file``.  The template may use these placeholders:

    {reference_findings}  – ground-truth report text
    {predicted_findings}  – candidate report text
    {patient_context}     – formatted patient context block (or empty)
"""

import argparse
import json
import os
import re
import sys
import time
import torch
from tqdm import tqdm
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

# Ensure project root is importable (CRIMSON/ and RadEval/ live there)
_PROJ_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJ_ROOT not in sys.path:
    sys.path.insert(0, _PROJ_ROOT)

from CRIMSON.generate_score import CRIMSONScore          # for _calculate_crimson
from CRIMSON.prompt_parts import build_prompt as _default_build_prompt
# from RadEval.RadEval import RadEval

# ── Default paths (all on shared storage – nothing downloaded to ~) ──
DEFAULT_BASE_MODEL = "google/medgemma-4b-it"
DEFAULT_CACHE_DIR = (
    ""
)


# ---------------------------------------------------------------------------
# MedGemma CRIMSON scorer
# ---------------------------------------------------------------------------
class MedGemmaCRIMSON:
    """CRIMSON scorer backed by a finetuned MedGemma-4B model + LoRA."""

    def __init__(
        self,
        lora_path,
        base_model_id: str = DEFAULT_BASE_MODEL,
        cache_dir: str = DEFAULT_CACHE_DIR,
        max_new_tokens: int = 4096,
        prompt_kwargs: dict | None = None,
        custom_prompt_file: str | None = None,
        hf_token: str | None = None,
    ):
        self.max_new_tokens = max_new_tokens

        # Prompt configuration – default matches training-time settings
        self.prompt_kwargs = prompt_kwargs or {
            "include_significance_examples": False,
            "include_attribute_guidelines": False,
            "include_context_guidelines": False,
        }

        # Optional custom prompt template (overrides build_prompt entirely)
        self.custom_prompt_template: str | None = None
        if custom_prompt_file:
            with open(custom_prompt_file) as f:
                self.custom_prompt_template = f.read()
            print(f"  Loaded custom prompt template from {custom_prompt_file}")

        # ── Load processor / tokenizer ──
        load_kw: dict = {"cache_dir": cache_dir, "trust_remote_code": True}
        if hf_token:
            load_kw["token"] = hf_token

        print(f"Loading processor: {base_model_id}")
        self.processor = AutoProcessor.from_pretrained(base_model_id, **load_kw)
        self.tokenizer = self.processor.tokenizer
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # ── Load base model ──
        print(f"Loading base model: {base_model_id}")
        self.model = AutoModelForImageTextToText.from_pretrained(
            base_model_id,
            dtype=torch.bfloat16,
            device_map="auto",
            **load_kw,
        )

        # ── Apply LoRA adapter ──
        print(f"Loading LoRA adapter: {lora_path}")
        self.model = PeftModel.from_pretrained(self.model, lora_path)
        self.model.eval()
        print("Model loaded and ready for inference.")

    # ----- prompt construction -----
    def _build_prompt(
        self, reference_findings, predicted_findings, patient_context=None
    ) -> str:
        """Build the evaluation prompt.

        If a custom template was provided, substitute placeholders;
        otherwise delegate to ``CRIMSON.prompt_parts.build_prompt``.
        """
        if self.custom_prompt_template:
            ref = (
                reference_findings
                if isinstance(reference_findings, str)
                else " ".join(reference_findings)
            )
            pred = (
                predicted_findings
                if isinstance(predicted_findings, str)
                else " ".join(predicted_findings)
            )
            ctx_str = ""
            if patient_context:
                ctx_str = "\n".join(
                    f"    {k}: {v}" for k, v in patient_context.items()
                )
            prompt = self.custom_prompt_template
            prompt = prompt.replace("{reference_findings}", ref)
            prompt = prompt.replace("{predicted_findings}", pred)
            prompt = prompt.replace("{patient_context}", ctx_str)
            return prompt

        return _default_build_prompt(
            reference_findings,
            predicted_findings,
            patient_context=patient_context,
            **self.prompt_kwargs,
        )

    # ----- inference -----
    def _generate(self, prompt: str) -> str:
        """Run a single forward pass and return the decoded text."""
        messages = [{"role": "user", "content": prompt}]

        enc = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

        device = next(self.model.parameters()).device
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        token_type_ids = torch.zeros_like(input_ids)  # text-only, no images

        with torch.no_grad():
            out = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                token_type_ids=token_type_ids,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        return self.tokenizer.decode(
            out[0][input_ids.shape[1] :], skip_special_tokens=True
        )

    # ----- public API -----
    def evaluate(self, reference_findings, predicted_findings, patient_context=None):
        """Build prompt → generate → parse JSON → compute CRIMSON score."""
        prompt = self._build_prompt(
            reference_findings, predicted_findings, patient_context
        )
        response = self._generate(prompt)

        # Log the full raw model output so we can inspect it during the run
        tqdm.write(f"    [MedGemma raw output]\n{response}\n")

        # Parse JSON – try direct parse, then extract from surrounding text
        try:
            evaluation = json.loads(response)
        except json.JSONDecodeError:
            json_match = re.search(r"\{.*\}", response, re.DOTALL)
            if json_match:
                try:
                    evaluation = json.loads(json_match.group())
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Failed to parse JSON from MedGemma response: {exc}"
                        f"\nResponse:\n{response}"
                    ) from exc
            else:
                raise ValueError(
                    f"No JSON object found in MedGemma response:\n{response}"
                )

        # Reuse the proven scoring logic from CRIMSONScore
        # (_calculate_crimson is a pure function that doesn't use `self`)
        return CRIMSONScore._calculate_crimson(None, evaluation)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------
def _checkpoint_path(output_path: str) -> str:
    """Derive the checkpoint file path from the output path."""
    base, ext = os.path.splitext(output_path)
    return f"{base}.checkpoint{ext}"


def _save_checkpoint(path: str, crimson_results: dict, radeval_results: dict,
                     radeval_metric_names: list, data: list,
                     phase: str = "crimson", last_idx: int = -1):
    """Persist current progress to a checkpoint JSON file.

    The checkpoint stores the raw per-index result dicts so that resumed
    runs can skip already-scored samples.
    """
    ckpt = {
        "_meta": {
            "phase": phase,
            "last_idx": last_idx,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_crimson": len(crimson_results),
            "n_radeval": len(radeval_results),
        },
        # JSON keys must be strings; convert int indices
        "crimson_results": {str(k): v for k, v in crimson_results.items()},
        "radeval_results": {str(k): v for k, v in radeval_results.items()},
        "radeval_metric_names": radeval_metric_names,
    }
    # Atomic-ish write: write to tmp then rename to avoid half-written files
    tmp_path = path + ".tmp"
    with open(tmp_path, "w") as f:
        json.dump(ckpt, f, indent=2)
    os.replace(tmp_path, path)


def _load_checkpoint(path: str):
    """Load a checkpoint file.  Returns (crimson_results, radeval_results,
    radeval_metric_names, meta) or (None, None, None, None) if not found."""
    if not os.path.exists(path):
        return None, None, None, None
    with open(path) as f:
        ckpt = json.load(f)
    crimson = {int(k): v for k, v in ckpt.get("crimson_results", {}).items()}
    radeval = {int(k): v for k, v in ckpt.get("radeval_results", {}).items()}
    metric_names = ckpt.get("radeval_metric_names", [])
    meta = ckpt.get("_meta", {})
    return crimson, radeval, metric_names, meta


def flatten_radeval_scores(scores):
    """Flatten RadEval output dict into a single-level {metric: value} dict."""
    flat = {}
    for key, value in scores.items():
        if key.startswith("rouge") and key != "rougeL":
            continue
        if key.startswith("chexbert") and key != "chexbert-5_micro avg_f1-score":
            continue
        if key.startswith("radgraph") and key not in ["radgraph_complete"]:
            continue

        if isinstance(value, dict):
            if "bleu" in key.lower():
                flat[key] = value.get("bleu-4", list(value.values())[0])
            elif "rouge" in key.lower():
                flat["rougeL"] = value.get(
                    "rougeL", value.get("rouge-l", list(value.values())[0])
                )
            elif "chexbert" in key.lower():
                flat["chexbert"] = value.get(
                    "chexbert-5_micro avg_f1-score", list(value.values())[0]
                )
            else:
                flat[key] = list(value.values())[0]
        else:
            flat[key] = value
    return flat


# ---------------------------------------------------------------------------
# Phase 1 – CRIMSON (finetuned MedGemma, sequential GPU inference)
# ---------------------------------------------------------------------------
def run_crimson_medgemma(data, scorer, *,
                         checkpoint_every: int = 5,
                         checkpoint_path: str | None = None,
                         existing_results: dict | None = None,
                         radeval_results: dict | None = None,
                         radeval_metric_names: list | None = None):
    """Score all C1/C2 pairs with finetuned MedGemma CRIMSON.

    Returns dict[sample_index] → {crimson_C1, crimson_C2,
                                   crimson_C1_full, crimson_C2_full}.
    """
    results = dict(existing_results) if existing_results else {}
    _radeval = radeval_results or {}
    _radeval_names = radeval_metric_names or []
    skipped = 0

    for idx, sample in enumerate(tqdm(data, desc="CRIMSON (MedGemma)")):
        # Skip samples already scored in a previous (resumed) run
        if idx in results:
            skipped += 1
            continue

        ctx = {
            "Age": sample["PatientAge"],
            "Sex": sample["PatientSex"],
            "Indication": sample["Indication"],
        }
        gt = " ".join(sample.get("ground_truth_findings", [])) or sample["ground_truth_report"]

        entry = {}
        for label, findings_key, report_key in [
            ("C1", "C1_findings", "C1_report"),
            ("C2", "C2_findings", "C2_report"),
        ]:
            candidate = " ".join(sample.get(findings_key, [])) or sample[report_key]
            try:
                res = scorer.evaluate(gt, candidate, patient_context=ctx)
                entry[f"crimson_{label}"] = res["crimson_score"]
                entry[f"crimson_{label}_full"] = res
            except Exception as exc:
                print(f"\n  [ERROR] Sample {idx} {label}: {exc}")
                entry[f"crimson_{label}"] = None
                entry[f"crimson_{label}_full"] = {"error": str(exc)}

        # Print per-sample results as we go
        tqdm.write(
            f"  [{idx}/{len(data)}] "
            f"crimson_C1={entry.get('crimson_C1')}, "
            f"crimson_C2={entry.get('crimson_C2')}  "
            f"({sample.get('C1_source', '?')} vs {sample.get('C2_source', '?')})"
        )

        results[idx] = entry

        # Periodic checkpoint
        if checkpoint_path and (idx + 1) % checkpoint_every == 0:
            _save_checkpoint(checkpoint_path, results, _radeval,
                             _radeval_names, data,
                             phase="crimson", last_idx=idx)
            tqdm.write(f"  [checkpoint] saved after sample {idx} "
                       f"({len(results)} scored)")

    if skipped:
        print(f"  Resumed: skipped {skipped} already-scored samples")

    # Final checkpoint after CRIMSON phase completes
    if checkpoint_path:
        _save_checkpoint(checkpoint_path, results, _radeval,
                         _radeval_names, data,
                         phase="crimson_done", last_idx=len(data) - 1)

    return results


# ---------------------------------------------------------------------------
# Phase 2 – RadEval (sequential, GPU-bound)
# ---------------------------------------------------------------------------
def run_radeval(data, scorer, *,
                checkpoint_every: int = 5,
                checkpoint_path: str | None = None,
                existing_results: dict | None = None,
                existing_metric_names: list | None = None,
                crimson_results: dict | None = None):
    """Score all C1/C2 pairs with RadEval (one sample at a time).

    Returns (dict[sample_index] → {metric_C1: val, metric_C2: val, ...},
             list of metric names).
    """
    results = dict(existing_results) if existing_results else {}
    metric_names = list(existing_metric_names) if existing_metric_names else []
    _crimson = crimson_results or {}
    skipped = 0

    for idx, sample in enumerate(tqdm(data, desc="RadEval scoring")):
        if idx in results:
            skipped += 1
            continue

        gt = sample["ground_truth_report"]
        c1_raw = scorer(refs=[gt], hyps=[sample["C1_report"]])
        c2_raw = scorer(refs=[gt], hyps=[sample["C2_report"]])

        c1_flat = flatten_radeval_scores(c1_raw)
        c2_flat = flatten_radeval_scores(c2_raw)

        if not metric_names:
            metric_names = list(c1_flat.keys())

        entry = {}
        for key in c1_flat:
            entry[f"{key}_C1"] = c1_flat[key]
            entry[f"{key}_C2"] = c2_flat[key]
        results[idx] = entry

        # Periodic checkpoint
        if checkpoint_path and (idx + 1) % checkpoint_every == 0:
            _save_checkpoint(checkpoint_path, _crimson, results,
                             metric_names, data,
                             phase="radeval", last_idx=idx)
            tqdm.write(f"  [checkpoint] saved after sample {idx} "
                       f"({len(results)} scored)")

    if skipped:
        print(f"  Resumed: skipped {skipped} already-scored samples")

    # Final checkpoint after RadEval phase completes
    if checkpoint_path:
        _save_checkpoint(checkpoint_path, _crimson, results,
                         metric_names, data,
                         phase="radeval_done", last_idx=len(data) - 1)

    return results, metric_names


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Calculate CRIMSON (finetuned MedGemma-4B) and RadEval "
        "scores for RadPref preference data.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # I/O
    parser.add_argument("--input", required=True, help="Input JSON file (e.g. preference_data_new.json)")
    parser.add_argument("--output", required=True, help="Output JSON file")

    # Phase skipping
    parser.add_argument("--skip-crimson", action="store_true", help="Skip CRIMSON scoring")
    parser.add_argument("--skip-radeval", action="store_true", help="Skip RadEval scoring")

    # Model paths
    parser.add_argument(
        "--base-model", type=str, default=DEFAULT_BASE_MODEL,
        help=f"Base model HF ID or local path (default: {DEFAULT_BASE_MODEL})",
    )
    parser.add_argument(
        "--lora-path", type=str,
        help="Path to LoRA adapter checkpoint directory",
    )
    parser.add_argument(
        "--cache-dir", type=str, default=DEFAULT_CACHE_DIR,
        help="HF cache directory for model weights (avoids downloading to ~/)",
    )
    parser.add_argument("--hf-token", type=str, default=None, help="HuggingFace token for gated models")

    # Prompt customisation
    prompt_group = parser.add_argument_group("Prompt customisation")
    prompt_group.add_argument(
        "--prompt-file", type=str, default=None,
        help="Path to a custom prompt template file.  Use {reference_findings}, "
             "{predicted_findings}, and {patient_context} as placeholders.",
    )
    prompt_group.add_argument(
        "--include-significance-examples", action="store_true",
        help="Include significance-example section in the prompt (excluded during training)",
    )
    prompt_group.add_argument(
        "--include-attribute-guidelines", action="store_true",
        help="Include attribute-severity guidelines in the prompt (excluded during training)",
    )
    prompt_group.add_argument(
        "--include-context-guidelines", action="store_true",
        help="Include context guidelines in the prompt (excluded during training)",
    )

    # Generation
    parser.add_argument(
        "--max-new-tokens", type=int, default=4096,
        help="Max new tokens for MedGemma generation (default: 4096)",
    )

    # Data sharding (for multi-GPU job arrays)
    shard_group = parser.add_argument_group("Data sharding")
    shard_group.add_argument(
        "--start-idx", type=int, default=None,
        help="Start index (inclusive) for this shard. Defaults to 0.",
    )
    shard_group.add_argument(
        "--end-idx", type=int, default=None,
        help="End index (exclusive) for this shard. Defaults to len(data).",
    )
    shard_group.add_argument(
        "--merge-shards", type=str, nargs="+", default=None,
        help="Instead of scoring, merge previously written shard JSON files "
             "into a single output file. e.g. --merge-shards shard_0.json shard_1.json",
    )

    # RadEval
    parser.add_argument(
        "--radeval-cache-dir", type=str, default=None,
        help="Cache directory for RadEval model weights",
    )

    # Checkpointing
    ckpt_group = parser.add_argument_group("Checkpointing")
    ckpt_group.add_argument(
        "--checkpoint-every", type=int, default=5,
        help="Save a checkpoint every N samples (default: 5)",
    )
    ckpt_group.add_argument(
        "--no-resume", action="store_true",
        help="Ignore any existing checkpoint file and start fresh",
    )

    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Merge mode: combine shard outputs and exit
    # ------------------------------------------------------------------
    if args.merge_shards:
        print(f"Merging {len(args.merge_shards)} shard files ...")
        merged = {}
        for shard_path in args.merge_shards:
            with open(shard_path) as f:
                shard = json.load(f)
            for item in shard:
                merged[item["id"]] = item
            print(f"  {shard_path}: {len(shard)} samples")
        # Preserve original order from the input file
        with open(args.input) as f:
            original = json.load(f)
        results = []
        for sample in original:
            if sample["id"] in merged:
                results.append(merged[sample["id"]])
            else:
                results.append(sample)
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Merged {len(results)} samples → {args.output}")
        return

    with open(args.input) as f:
        data = json.load(f)

    total = len(data)
    start = args.start_idx if args.start_idx is not None else 0
    end = args.end_idx if args.end_idx is not None else total
    start = max(0, min(start, total))
    end = max(start, min(end, total))

    if start != 0 or end != total:
        data = data[start:end]
        print(f"Loaded shard [{start}:{end}] — {len(data)} of {total} samples from {args.input}")
    else:
        print(f"Loaded {len(data)} samples from {args.input}")

    # ------------------------------------------------------------------
    # Checkpoint: attempt to resume from previous run
    # ------------------------------------------------------------------
    ckpt_path = _checkpoint_path(args.output)
    prev_crimson, prev_radeval, prev_radeval_names, ckpt_meta = {}, {}, [], None
    if not args.no_resume:
        prev_crimson, prev_radeval, prev_radeval_names, ckpt_meta = (
            _load_checkpoint(ckpt_path)
        )
        if ckpt_meta is not None:
            print(f"\nResuming from checkpoint: {ckpt_path}")
            print(f"  Phase: {ckpt_meta.get('phase')}, "
                  f"CRIMSON scored: {ckpt_meta.get('n_crimson', 0)}, "
                  f"RadEval scored: {ckpt_meta.get('n_radeval', 0)}, "
                  f"saved at: {ckpt_meta.get('timestamp')}")
        else:
            prev_crimson, prev_radeval, prev_radeval_names = {}, {}, []
    else:
        # Remove stale checkpoint when user explicitly wants a fresh run
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)
            print(f"Removed stale checkpoint: {ckpt_path}")

    # ------------------------------------------------------------------
    # Phase 1 – CRIMSON (finetuned MedGemma-4B)
    # ------------------------------------------------------------------
    crimson_results = {}
    if not args.skip_crimson:
        print("\n=== Phase 1: CRIMSON (finetuned MedGemma-4B) ===")

        prompt_kwargs = {
            "include_significance_examples": args.include_significance_examples,
            "include_attribute_guidelines": args.include_attribute_guidelines,
            "include_context_guidelines": args.include_context_guidelines,
        }

        crimson_scorer = MedGemmaCRIMSON(
            base_model_id=args.base_model,
            lora_path=args.lora_path,
            cache_dir=args.cache_dir,
            max_new_tokens=args.max_new_tokens,
            prompt_kwargs=prompt_kwargs,
            custom_prompt_file=args.prompt_file,
            hf_token=args.hf_token,
        )

        crimson_results = run_crimson_medgemma(
            data, crimson_scorer,
            checkpoint_every=args.checkpoint_every,
            checkpoint_path=ckpt_path,
            existing_results=prev_crimson,
            radeval_results=prev_radeval,
            radeval_metric_names=prev_radeval_names,
        )

        # Free MedGemma GPU memory before RadEval loads its own models
        del crimson_scorer
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Phase 2 – RadEval
    # ------------------------------------------------------------------
    radeval_results = {}
    radeval_metric_names = []
    if not args.skip_radeval:
        print("\n=== Phase 2: RadEval ===")
        radeval_kwargs = dict(
            do_radgraph=True,
            do_bleu=True,
            do_bertscore=True,
            do_green=True,
            do_chexbert=True,
            do_ratescore=True,
            do_rouge=True,
        )
        if args.radeval_cache_dir:
            radeval_kwargs["cache_dir"] = args.radeval_cache_dir
        radeval_scorer = RadEval(**radeval_kwargs)
        radeval_results, radeval_metric_names = run_radeval(
            data, radeval_scorer,
            checkpoint_every=args.checkpoint_every,
            checkpoint_path=ckpt_path,
            existing_results=prev_radeval,
            existing_metric_names=prev_radeval_names,
            crimson_results=crimson_results,
        )

    # ------------------------------------------------------------------
    # Merge
    # ------------------------------------------------------------------
    results = []
    for idx, sample in enumerate(data):
        result = {**sample}
        result.update(crimson_results.get(idx, {}))
        result.update(radeval_results.get(idx, {}))
        results.append(result)

    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved to {args.output}")

    # Remove checkpoint now that the final output is written
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
        print(f"Removed checkpoint: {ckpt_path}")

    # Print averages
    print("\nAverages:")
    metric_keys = (["crimson"] if crimson_results else []) + radeval_metric_names
    for key in metric_keys:
        c1_vals = [r[f"{key}_C1"] for r in results if f"{key}_C1" in r and r[f"{key}_C1"] is not None]
        c2_vals = [r[f"{key}_C2"] for r in results if f"{key}_C2" in r and r[f"{key}_C2"] is not None]
        if c1_vals and c2_vals:
            print(f"  {key}: C1={sum(c1_vals)/len(c1_vals):.4f}, C2={sum(c2_vals)/len(c2_vals):.4f}")


if __name__ == "__main__":
    main()
