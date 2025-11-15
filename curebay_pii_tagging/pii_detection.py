import os
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv
import google.generativeai as genai


# --- START UPDATES ---

# Expanded list to include common PII like names and locations
SUPPORTED_PII_TYPES = [
    "Name_Person",       # Added for detecting names like 'Akash' and 'Sadanand Barkhandia'
    "Location",          # Added for detecting locations like 'Karanjia'
    "Email",
    "Phone_India",
    "Phone_International",
    "Aadhaar",
    "PAN",
    "Credit_Card",
    "SSN",
    "IP_Address",
    "URL",
]


def configure_gemini():
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        # NOTE: Using a simple print instead of raising a value error here to ensure the original function signature remains untouched as much as possible, 
        # but in a production script, raising the ValueError is better.
        print("Warning: GEMINI_API_KEY missing in environment/.env. Please set it up.")
        return None # Return None if configuration fails
    genai.configure(api_key=api_key)
    return os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def load_timestamps_json(json_path: Path) -> Dict[str, Any]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    # Expected keys: filename, language, script, timestamp, word_count, words
    if "words" not in data or not isinstance(data["words"], list):
        raise ValueError(f"Invalid timestamps JSON: missing 'words' in {json_path}")
    return data


def build_pii_prompt(language: str) -> str:
    # Improved system prompt for robustness, explicitly guiding the model on what to detect.
    # The prompt now lists the full set of PII types, including Name_Person and Location.
    pii_list = ", ".join(SUPPORTED_PII_TYPES)
    return (
        "You are a highly accurate and strict PII detection system. "
        "Your goal is to identify and tag personally identifiable information (PII) from the given tokenized transcript.\n\n"
        f"**PII Types to Detect**: {pii_list}.\n"
        "Specifically, for **Name_Person**, identify full names, first names, or titles used to refer to a specific individual (e.g., 'Dr. Akash', 'Sadanand Barkhandia'). "
        "For **Location**, identify specific places like city, village, or street names (e.g., 'Karanjia').\n"
        "**Rules**:\n"
        "- Preserve the original script and words; do not translate.\n"
        "- Only return spans that clearly match one of the PII types listed.\n"
        "- Use contiguous word index spans [start_idx, end_idx], inclusive.\n"
        "- If unsure, omit the span.\n\n"
        "Input format (JSON): {\"words\": [{\"word\": str, \"start_time\": number|null, \"end_time\": number|null}, ...]}\n\n"
        "Output format (JSON only, no prose): {\"detections\": ["
        "{\"PII_Type\": str, \"PII_Value\": str, \"start_word_index\": int, \"end_word_index\": int}]}\n"
        f"Language context: {language or 'Unknown'}"
    )


def detect_pii_with_gemini(words: List[Dict[str, Any]], language: str, model_name: str) -> List[Dict[str, Any]]:
    model = genai.GenerativeModel(model_name)

    # Prepare compact input JSON for the model
    compact_words = [
        {
            "word": w.get("word", ""),
            "start_time": w.get("start_time"),
            "end_time": w.get("end_time"),
        }
        for w in words
    ]

    prompt = build_pii_prompt(language)
    response = model.generate_content([
        prompt,
        json.dumps({"words": compact_words}, ensure_ascii=False),
    ])

    text = getattr(response, "text", "") or str(response)

    # Extract first JSON object
    parsed: Dict[str, Any] = {}
    try:
        import re as _re
        m = _re.search(r"(\{[\s\S]*\})", text)
        if m:
            parsed = json.loads(m.group(1))
        else:
            parsed = json.loads(text)
    except Exception as e:
        # Return empty on parse error
        print(f"Warning: Could not parse Gemini response as JSON: {e}")
        parsed = {"detections": []}

    detections = parsed.get("detections", [])
    # Basic validation and filter by supported PII types
    cleaned = []
    supported_types_set = set(SUPPORTED_PII_TYPES) # Use a set for faster lookup
    for d in detections:
        try:
            pii_type = str(d.get("PII_Type", "")).strip()
            value = str(d.get("PII_Value", "")).strip()
            s_idx = int(d.get("start_word_index"))
            e_idx = int(d.get("end_word_index"))
            if not pii_type or not value:
                continue
            # Check against the updated supported list
            if pii_type not in supported_types_set:
                continue
            if s_idx < 0 or e_idx < s_idx or e_idx >= len(words):
                continue
            cleaned.append({
                "PII_Type": pii_type,
                "PII_Value": value,
                "start_word_index": s_idx,
                "end_word_index": e_idx,
            })
        except Exception:
            continue

    return cleaned


def indices_to_timestamps(words: List[Dict[str, Any]], s_idx: int, e_idx: int) -> Dict[str, Optional[float]]:
    start_time = words[s_idx].get("start_time")
    end_time = words[e_idx].get("end_time")
    duration = None
    if start_time is not None and end_time is not None:
        try:
            # Ensure proper float conversion before calculation
            duration = round(float(end_time) - float(start_time), 2)
        except Exception:
            duration = None
    return {
        "Start_Time": start_time,
        "End_Time": end_time,
        "Duration": duration,
    }


def build_rows_from_detections(words: List[Dict[str, Any]], detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    # Precompute normalized word strings
    word_texts = [str(w.get("word", "")).strip() for w in words]

    for d in detections:
        s_idx = d["start_word_index"]
        e_idx = d["end_word_index"]
        times = indices_to_timestamps(words, s_idx, e_idx)
        span_words = word_texts[s_idx : e_idx + 1]
        rows.append({
            "PII_Type": d["PII_Type"],
            "PII_Value": d["PII_Value"],
            "Start_Time": times["Start_Time"],
            "End_Time": times["End_Time"],
            "Duration": times["Duration"],
            "Word_Count": len(span_words),
            "Words": " ".join(span_words),
        })
    return rows


def save_pii_excel(rows: List[Dict[str, Any]], audio_filename: str, language: str, script: str, output_dir: Optional[Path] = None) -> Path:
    # Choose parent dir: explicit output_dir takes precedence, otherwise same directory as source audio
    if output_dir:
        parent_dir = Path(output_dir)
    else:
        # Determine the directory of the original audio/json file for output
        try:
            # Assuming audio_filename might be a full path from the JSON data
            parent_dir = Path(audio_filename).parent
        except:
            # Fallback if filename is just a stem
            parent_dir = Path.cwd() 
            
    parent_dir.mkdir(parents=True, exist_ok=True)
    
    # Use the stem of the provided audio filename to create the excel name
    base_name = Path(audio_filename).stem if Path(audio_filename).suffix else audio_filename
    excel_filename = f"{base_name}_PII_Detection.xlsx"
    excel_path = parent_dir / excel_filename

    # Ensure all columns exist
    columns = [
        "PII_Type",
        "PII_Value",
        "Start_Time",
        "End_Time",
        "Duration",
        "Word_Count",
        "Words",
    ]
    df = pd.DataFrame(rows, columns=columns)

    with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="PII_Detections", index=False)

        metadata = {
            "Property": [
                "Filename",
                "Language",
                "Script",
                "Total PII Count",
                "Processing Date",
            ],
            "Value": [
                audio_filename,
                language or "Unknown",
                script or "Unknown",
                len(rows),
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ],
        }
        pd.DataFrame(metadata).to_excel(writer, sheet_name="Metadata", index=False)

    print(f"PII detections saved to: {excel_path}")
    return excel_path


def process_timestamps_file(json_path: Path, model_name: str, output_dir: Optional[Path] = None):
    # Added check for model_name
    if not model_name:
        print("Skipping processing due to missing API key.")
        return None, 0
        
    data = load_timestamps_json(json_path)
    words = data.get("words", [])
    language = data.get("language", "")
    script = data.get("script", "")
    audio_filename = data.get("filename", json_path.stem)

    detections = detect_pii_with_gemini(words, language, model_name)
    rows = build_rows_from_detections(words, detections)
    excel_path = save_pii_excel(rows, audio_filename, language, script, output_dir)
    return excel_path, len(rows)


def collect_timestamp_files(path: Path) -> List[Path]:
    if path.is_file() and path.name.endswith("_timestamps.json"):
        return [path]
    if path.is_dir():
        # Corrected glob pattern to be case-insensitive on the prefix if necessary, 
        # but the current pattern is good for the specific file name structure.
        return sorted(list(path.glob("*_timestamps.json")))
    return []


def main():
    parser = argparse.ArgumentParser(description="Detect PII from word-level timestamps using Gemini")
    parser.add_argument(
        "input_path",
        type=str,
        help="Path to a _timestamps.json file or a directory containing such files",
    )
    # Output path is always the audio's directory; flag omitted on purpose
    args = parser.parse_args()

    model_name = configure_gemini()
    if not model_name:
        print("Could not configure Gemini. Exiting.")
        return

    input_path = Path(args.input_path)
    files = collect_timestamp_files(input_path)
    if not files:
        print(f"No *_timestamps.json files found at {input_path}")
        return

    print(f"Found {len(files)} file(s) to process")

    for i, f in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {f.name}")
        try:
            process_timestamps_file(f, model_name)
        except Exception as e:
            print(f"  - Error processing {f.name}: {e}")


if __name__ == "__main__":
    main()

# --- END UPDATES ---