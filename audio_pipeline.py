import argparse
import json
from pathlib import Path
from typing import Iterable, List, Optional

from llm_call import LanguageSegment, detect_languages
from split_audio import AudioSplitter
from curebay_pii_tagging.ts_pii_script import TranscriptionProcessor, LANG_CODE_MAP


def _load_segments_from_json(json_path: Path) -> List[LanguageSegment]:
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    segments = []
    for entry in data.get("segments", data):
        start = entry.get("start_time") or entry.get("start")
        end = entry.get("end_time") or entry.get("end")
        if start is None or end is None:
            continue
        language_code = entry.get("language_code")
        language_name = entry.get("language_name") or entry.get("language")
        label = language_code or language_name
        if label is None:
            continue
        segments.append(
            LanguageSegment(
                language=str(label),
                start_time=float(start),
                end_time=float(end),
                language_code=language_code,
                language_name=language_name,
            )
        )
    return segments


def _language_info_for_code(code: Optional[str]) -> tuple:
    if not code:
        return ("Unknown", "Unknown")
    code_upper = str(code).upper()
    if code_upper in LANG_CODE_MAP:
        return LANG_CODE_MAP[code_upper]

    # Fallback: try matching by language name stored as values.
    for lang_code, (lang_name, script) in LANG_CODE_MAP.items():
        if lang_name.upper() == code_upper:
            return (lang_name, script)

    return (code_upper, "Unknown")


def build_language_payload(segments: Iterable[LanguageSegment]) -> List[dict]:
    payload = []
    for seg in segments:
        language_code = seg.language_code or seg.language
        payload.append(
            {
                "language_code": language_code,
                "language": seg.language_name or seg.language_code or seg.language,
                "start_time": seg.start_time,
                "end_time": seg.end_time,
                "duration": seg.duration,
            }
        )
    return payload


def run_pipeline(
    audio_file: Path,
    *,
    min_segment_seconds: float,
    segment_output_dir: Path,
    skip_language_detection: bool,
    language_json: Optional[Path],
) -> Path:
    if not audio_file.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_file}")

    if skip_language_detection:
        if not language_json:
            raise ValueError("When --skip-language-detection is set, --language-json must be provided.")
        language_segments = _load_segments_from_json(language_json)
    else:
        language_segments = detect_languages(
            str(audio_file),
            min_segment_seconds=min_segment_seconds,
        )

    segment_payload = build_language_payload(language_segments)
    if not segment_payload:
        raise ValueError("No language segments available to drive audio splitting.")

    splitter = AudioSplitter()
    segment_metadata = splitter.segment_by_language(
        str(audio_file),
        language_segments=segment_payload,
        base_output_dir=str(segment_output_dir),
        segment_large_with_config=True,
    )

    processor = TranscriptionProcessor()
    per_segment_results = []
    try:
        for seg_meta in segment_metadata:
            segment_path = Path(seg_meta["file"])
            language_code = seg_meta.get("language_code")
            language_info = _language_info_for_code(language_code)

            print(f"\n--- Running transcription + PII for {segment_path.name} ({language_code}) ---")
            result = processor.process_audio_file(
                str(segment_path),
                language_info=language_info,
            )
            result["language_code"] = language_code
            result["source_segment_start"] = seg_meta.get("source_language_start")
            result["source_segment_end"] = seg_meta.get("source_language_end")
            per_segment_results.append(result)
    finally:
        processor.cleanup_temp()

    summary = {
        "audio_file": str(audio_file),
        "language_segments": segment_payload,
        "segment_outputs": per_segment_results,
    }

    summary_path = segment_output_dir.parent / f"{audio_file.stem}_pipeline_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nPipeline complete. Summary saved to: {summary_path}")
    return summary_path


def main():
    audio_file = Path(r"D:\Doctor_23_oct2025\202510271101_HIN_001.mp3")
    output_root = Path(r"D:\pipeline_output")
    segment_output_dir = output_root / "segments"

    output_root.mkdir(parents=True, exist_ok=True)
    segment_output_dir.mkdir(parents=True, exist_ok=True)

    run_pipeline(
      audio_file=audio_file,
      min_segment_seconds=30.0,
      segment_output_dir=segment_output_dir,
      skip_language_detection=False,
      language_json=None,
    )


if __name__ == "__main__":
    main()

