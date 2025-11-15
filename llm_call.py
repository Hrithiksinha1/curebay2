import argparse
import json
import os
from dataclasses import dataclass
from typing import List, Optional, Sequence

from dotenv import load_dotenv
import google.generativeai as genai


@dataclass
class LanguageSegment:
    language: str
    start_time: float
    end_time: float
    language_code: Optional[str] = None
    language_name: Optional[str] = None

    @property
    def duration(self) -> float:
        return round(self.end_time - self.start_time, 2)

    def as_dict(self) -> dict:
        return {
            "language": self.language,
            "language_code": self.language_code,
            "language_name": self.language_name,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration": self.duration,
        }


def _load_and_configure() -> str:
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY missing in environment/.env")
    genai.configure(api_key=api_key)
    return os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


def _build_prompt(min_segment_seconds: float) -> str:
    return (
        "You are a precise language diarization system. "
        "The user will upload an audio file which may contain multiple spoken languages. "
        f"Return JSON ONLY. Detect each language segment whose duration is at least {min_segment_seconds} seconds. "
        "If the audio contains a single language, return a single entry covering the entire duration. "
        "If there are shorter segments below the threshold, omit them. "
        "JSON schema: {\"languages\": [{\"language\": <ISO language name>, "
        "\"language_code\": <3-letter uppercase code if known>, "
        "\"start_time\": <seconds float>, \"end_time\": <seconds float>}]}."
    )


def _parse_response_text(response_text: str) -> dict:
    if not response_text:
        raise ValueError("Empty response from Gemini language detection call.")
    try:
        return json.loads(response_text)
    except json.JSONDecodeError:
        import re as _re

        match = _re.search(r"(\{[\s\S]*\})", response_text)
        if not match:
            raise ValueError(f"Could not parse JSON from Gemini response: {response_text[:500]}")
        return json.loads(match.group(1))


def detect_languages(
    audio_path: str,
    *,
    min_segment_seconds: float = 5.0,
    model_name: Optional[str] = None,
) -> Sequence[LanguageSegment]:
    """Detect language segments for an audio file using Gemini."""
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    configured_model = model_name or _load_and_configure()
    prompt = _build_prompt(min_segment_seconds)
    model = genai.GenerativeModel(configured_model)

    uploaded = genai.upload_file(path=audio_path)
    try:
        response = model.generate_content([prompt, uploaded])
    finally:
        try:
            genai.delete_file(uploaded.name)
        except Exception:
            pass

    response_text = getattr(response, "text", "") or str(response)
    parsed = _parse_response_text(response_text)

    segments: List[LanguageSegment] = []
    for entry in parsed.get("languages", []):
        try:
            language_code_val = str(entry.get("language_code") or "").strip() or None
            language_name_val = str(entry.get("language") or "").strip() or None
            language_label = language_code_val or language_name_val or ""
            start_time = float(entry.get("start_time", 0.0))
            end_time = float(entry.get("end_time", 0.0))
        except (TypeError, ValueError):
            continue
        if not language_label:
            continue
        if end_time <= start_time:
            continue
        segments.append(
            LanguageSegment(
                language=language_label,
                start_time=start_time,
                end_time=end_time,
                language_code=language_code_val,
                language_name=language_name_val,
            )
        )

    if not segments:
        raise ValueError(f"No language segments returned. Raw response: {response_text[:500]}")

    return segments


def main():
    parser = argparse.ArgumentParser(description="Detect language segments using Gemini.")
    parser.add_argument("audio_path", type=str, help="Path to the audio file to analyze.")
    parser.add_argument(
        "--min-segment-seconds",
        type=float,
        default=10.0,
        help="Minimum duration (seconds) for language segments returned by Gemini.",
    )
    args = parser.parse_args()

    segments = detect_languages(
        args.audio_path,
        min_segment_seconds=args.min_segment_seconds,
    )

    print(
        json.dumps(
            {
                "audio_file": os.path.abspath(args.audio_path),
                "segments": [seg.as_dict() for seg in segments],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()