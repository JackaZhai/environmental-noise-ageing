"""The baseline clinical contract (4A) is separate from the MRI contract (4B)."""

import json
from ..brain.calibration import DOMAINS

KEYS = [
    "overall biological age",
    "cardiovascular age",
    "hepatic age",
    "pulmonary age",
    "renal age",
    "metabolic system age",
    "musculoskeletal age",
]


def clinical_schema():
    props = {}
    for i, key in enumerate(KEYS, 1):
        props[f"inference process {i}"] = {"type": "string"}
        props[key] = {"type": "integer"}
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "clinical_ages",
            "strict": True,
            "schema": {
                "type": "object",
                "required": list(props),
                "properties": props,
                "additionalProperties": False,
            },
        },
    }


def parse_clinical(text):
    data = json.loads(text)
    required = clinical_schema()["json_schema"]["schema"]["required"]
    if not isinstance(data, dict) or set(data) != set(required):
        raise ValueError("Expected the seven clinical age and explanation pairs")
    for i, key in enumerate(KEYS, 1):
        note = data[f"inference process {i}"]
        if not isinstance(note, str) or not note.strip() or type(data[key]) is not int:
            raise ValueError("Invalid clinical response")
    if not any(data[k] for k in KEYS):
        raise ValueError("All seven estimates are zero")
    return {domain + "_biological_age": data[key] for domain, key in zip(DOMAINS, KEYS)}
