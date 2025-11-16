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


def _extract_date_from_filename(filename: str) -> str:
    """Extract date from filename format: YYYYMMDDHHMM_* -> YYYY-MM-DD"""
    stem = Path(filename).stem
    # Try to extract YYYYMMDD from the beginning
    if len(stem) >= 8 and stem[:8].isdigit():
        year = stem[:4]
        month = stem[4:6]
        day = stem[6:8]
        return f"{year}-{month}-{day}"
    return ""


def _extract_audio_name_from_filename(filename: str) -> str:
    """Extract audio name from filename (stem without extension)"""
    stem = Path(filename).stem
    # Extract up to the first underscore after date/time pattern
    # Format: YYYYMMDDHHMM_LANG_CODE -> YYYYMMDDHHMM_LANG_CODE
    # Or if it has Segment: YYYYMMDDHHMM_LANG_CODE_Segment_XXX -> YYYYMMDDHHMM_LANG_CODE
    if "_Segment_" in stem:
        return stem.split("_Segment_")[0]
    return stem


def _get_language_name_lowercase(language_code: Optional[str], language_name: Optional[str]) -> str:
    """Get lowercase language name from code or name"""
    if language_code:
        code_upper = str(language_code).upper()
        if code_upper in LANG_CODE_MAP:
            return LANG_CODE_MAP[code_upper][0].lower()
    if language_name:
        return str(language_name).lower()
    return ""


def _get_language_name_capitalized(language_code: Optional[str], language_name: Optional[str]) -> str:
    """Get capitalized language name from code or name"""
    if language_code:
        code_upper = str(language_code).upper()
        if code_upper in LANG_CODE_MAP:
            return LANG_CODE_MAP[code_upper][0]  # Already capitalized
    if language_name:
        return str(language_name).capitalize()
    return ""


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
    print("\n" + "="*70)
    print("JSON PAYLOAD BEING PASSED TO split_audio.py:")
    print("="*70)
    print(json.dumps(segment_payload, indent=2, ensure_ascii=False))
    print("="*70 + "\n")    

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
            result["segment_file"] = str(segment_path)  # Store segment file path
            # Calculate duration from start/end times if not present
            duration = seg_meta.get("duration")
            if duration is None:
                start_time = seg_meta.get("start_time", 0.0)
                end_time = seg_meta.get("end_time", 0.0)
                duration = end_time - start_time
            result["duration"] = duration
            per_segment_results.append(result)
    finally:
        processor.cleanup_temp()

    # Determine majority language by calculating total duration per language
    from collections import defaultdict
    language_durations = defaultdict(float)
    for seg_payload in segment_payload:
        lang_code = seg_payload.get("language_code")
        lang_name = seg_payload.get("language")
        lang_lower = _get_language_name_lowercase(lang_code, lang_name)
        duration = seg_payload.get("duration", 0.0)
        if lang_lower:
            language_durations[lang_lower] += duration
    
    # Get the majority language (language with most total duration)
    majority_language_lower = ""
    if language_durations:
        majority_language_lower = max(language_durations.items(), key=lambda x: x[1])[0]
    
    # Get capitalized version of majority language
    majority_language_capitalized = ""
    if majority_language_lower and segment_payload:
        # Find the first segment with this language to get code/name
        for seg_payload in segment_payload:
            lang_code = seg_payload.get("language_code")
            lang_name = seg_payload.get("language")
            lang_lower = _get_language_name_lowercase(lang_code, lang_name)
            if lang_lower == majority_language_lower:
                majority_language_capitalized = _get_language_name_capitalized(lang_code, lang_name)
                break

    # Extract date and audio name from original filename
    date_str = _extract_date_from_filename(str(audio_file))
    audio_name = _extract_audio_name_from_filename(str(audio_file))
    total_segments = len(per_segment_results)
    main_audio_link = str(audio_file)

    # Build new JSON structure for each segment
    segment_outputs = []
    for idx, result in enumerate(per_segment_results, 1):
        segment_language_code = result.get("language_code")
        segment_language_name = result.get("language")
        segment_language_capitalized = _get_language_name_capitalized(segment_language_code, segment_language_name)
        
        # multilingual_to is always the segment's own language (capitalized)
        multilingual_to = segment_language_capitalized if segment_language_capitalized else ""

        segment_output = {
            "date": date_str,
            "audio": result.get("segment_file", ""),
            "text": result.get("transcription_text", ""),
            "language": majority_language_capitalized,  # Always majority language
            "multilingual_to": multilingual_to,  # Segment's own language
            "audio_name": audio_name,
            "segment_no": idx,
            "total_segments": total_segments,
            "audio_duration": result.get("duration", 0.0),
            "word_count": result.get("word_count", 0),
            "main_audio_link": main_audio_link,
        }
        segment_outputs.append(segment_output)

    summary = {
        "audio_file": str(audio_file),
        "language_segments": segment_payload,
        "segment_outputs": segment_outputs,
    }

    summary_path = segment_output_dir.parent / f"{audio_file.stem}_pipeline_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nPipeline complete. Summary saved to: {summary_path}")
    return summary_path


def main():
    audio_file = Path(r"D:\Doctor_23_oct2025\202510232017_HIN_001.mp3")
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

