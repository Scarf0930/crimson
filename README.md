<p align="center">
  <img src="assets/crimson_logo.png" alt="CRIMSON Logo" width="400">
</p>

# CRIMSON

CRIMSON is an LLM-as-a-Judge evaluation metric for radiology report generation.

## Installation

```bash
pip install -r requirements.txt
```

Create an `api_secrets.py` file in the project root with your API credentials:

```python
# For OpenAI
OPENAI_API_KEY = "your-openai-api-key"
# For Azure OpenAI (optional)
AZURE_OPENAI_API_KEY = ""
AZURE_OPENAI_ENDPOINT = ""
AZURE_API_VERSION = ""
DEFAULT_MODEL_NAME = "gpt-5"
```

## Usage

```python
from CRIMSON.generate_score import CRIMSONScore

scorer = CRIMSONScore(model="gpt")

result = scorer.evaluate(
    reference_findings="Right lower lobe pneumonia. Small right pleural effusion.",
    predicted_findings="Right lower lobe pneumonia."
)

print(result["crimson_score"])  # Score from -1 to 1
print(result["error_counts"])   # {"false_findings": 0, "missing_findings": 1, ...}
```

## API Reference

```python
CRIMSONScore(
    model: str = "gpt",
    model_name: str = None,
)

scorer.evaluate(
    reference_findings: str,
    predicted_findings: str,
    patient_context: dict = None,
) -> dict
```

**Returns:**

- `crimson_score`: Final score (-1 to 1)
- `error_counts`: Count of each error type
- `raw_evaluation`: Full LLM evaluation output

## License

[Add license here]

## Citation

If you use CRIMSON in your research, please cite:

```bibtex
@article{crimson,
  title={},
  author={},
  journal={},
  year={}
}
```
