"""Extract structured fields from OCR text with Gemini."""

import json

from google import genai

from src.config import GENERATION_MODEL


class ExtractionError(ValueError):
    """The model did not return a usable JSON object."""


def build_extraction_prompt(document: str) -> str:
    """Describe the JSON schema and attach the document."""
    return f"""
You are an expert medical information extraction system.

Extract information from the OCR text below.

Return ONLY valid JSON.

If a value is missing, return null.

Schema:

{{
  "hospital": {{
      "name": "",
      "address": "",
      "npi": ""
  }},
  "patient": {{
      "name": "",
      "dob": "",
      "mrn": ""
  }},
  "diagnosis": "",
  "icd_10": "",
  "hospital_course": "",
  "procedures": [],
  "medications": [],
  "insurance": "",
  "financials": {{
      "total_charges": 0,
      "insurance_adjustment": 0,
      "patient_responsibility": 0
  }}
}}

Medical document:

{document}
"""


def parse_json_response(text: str | None) -> dict:
    """Parse the model's reply, with or without a Markdown code fence."""
    cleaned = (text or "").replace("```json", "").replace("```", "").strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise ExtractionError(f"The model did not return valid JSON: {error}") from error
    if not isinstance(data, dict):
        raise ExtractionError(f"Expected a JSON object, got {type(data).__name__}.")
    return data


def extract_json(client: genai.Client, document: str) -> dict:
    """Extract hospital, patient, clinical and billing fields from one document."""
    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=build_extraction_prompt(document),
    )
    return parse_json_response(response.text)
