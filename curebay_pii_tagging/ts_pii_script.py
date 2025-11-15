import os
import json
import tempfile
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from dotenv import load_dotenv
import google.generativeai as genai
from datetime import datetime
import pandas as pd

# Language code mapping
LANG_CODE_MAP = {
    "HIN": ("Hindi", "Devanagari"),
    "MAR": ("Marathi", "Devanagari"),
    "BEN": ("Bengali", "Bengali"),
    "BNG": ("Bengali", "Bengali"),
    "TAM": ("Tamil", "Tamil"),
    "TML": ("Tamil", "Tamil"),
    "ODI": ("Odia", "Odia"),
    "ORI": ("Odia", "Odia"),
    "GUJ": ("Gujarati", "Gujarati"),
    "TEL": ("Telugu", "Telugu"),
    "KAN": ("Kannada", "Kannada"),
    "ENG": ("English", "Latin"),
}

# Whisper language codes mapping
WHISPER_LANG_MAP = {
    "Hindi": "hi",
    "Marathi": "mr",
    "Bengali": "bn",
    "Tamil": "ta",
    "Odia": "or",
    "Gujarati": "gu",
    "Telugu": "te",
    "Kannada": "kn",
    "English": "en",
}

# Few-shot examples for word-level timestamps
FEW_SHOT_EXAMPLES = {
    "Hindi": [
        [
            {"word": "नमस्कार", "start_time": 0.00, "end_time": 0.45},
            {"word": "आप", "start_time": 0.50, "end_time": 0.65},
            {"word": "कैसे", "start_time": 0.70, "end_time": 1.00},
            {"word": "हैं", "start_time": 1.05, "end_time": 1.25}
        ],
        [
            {"word": "आज", "start_time": 0.00, "end_time": 0.25},
            {"word": "का", "start_time": 0.30, "end_time": 0.45},
            {"word": "मौसम", "start_time": 0.50, "end_time": 0.85},
            {"word": "बहुत", "start_time": 0.90, "end_time": 1.20},
            {"word": "सुहावना", "start_time": 1.25, "end_time": 1.75},
            {"word": "है", "start_time": 1.80, "end_time": 2.00}
        ]
    ],
    "Marathi": [
        [
            {"word": "नमस्कार", "start_time": 0.00, "end_time": 0.50},
            {"word": "तुम्ही", "start_time": 0.55, "end_time": 0.80},
            {"word": "कसे", "start_time": 0.85, "end_time": 1.15},
            {"word": "आहात", "start_time": 1.20, "end_time": 1.50}
        ],
        [
            {"word": "आज", "start_time": 0.00, "end_time": 0.25},
            {"word": "खूप", "start_time": 0.30, "end_time": 0.55},
            {"word": "छान", "start_time": 0.60, "end_time": 0.90},
            {"word": "हवामान", "start_time": 0.95, "end_time": 1.45},
            {"word": "आहे", "start_time": 1.50, "end_time": 1.70}
        ]
    ],
    "Bengali": [
        [
            {"word": "নমস্কার", "start_time": 0.00, "end_time": 0.55},
            {"word": "আপনি", "start_time": 0.60, "end_time": 0.90},
            {"word": "কেমন", "start_time": 0.95, "end_time": 1.30},
            {"word": "আছেন", "start_time": 1.35, "end_time": 1.65}
        ],
        [
            {"word": "আজ", "start_time": 0.00, "end_time": 0.25},
            {"word": "আকাশ", "start_time": 0.30, "end_time": 0.65},
            {"word": "সুন্দর", "start_time": 0.70, "end_time": 1.15}
        ]
    ],
    "Tamil": [
        [
            {"word": "வணக்கம்", "start_time": 0.00, "end_time": 0.45},
            {"word": "நீங்கள்", "start_time": 0.50, "end_time": 0.80},
            {"word": "எப்படி", "start_time": 0.85, "end_time": 1.20},
            {"word": "இருக்கிறீர்கள்", "start_time": 1.25, "end_time": 1.80}
        ],
        [
            {"word": "இன்று", "start_time": 0.00, "end_time": 0.35},
            {"word": "வானம்", "start_time": 0.40, "end_time": 0.75},
            {"word": "அழகானது", "start_time": 0.80, "end_time": 1.40}
        ]
    ],
    "Odia": [
        [
            {"word": "ନମସ୍କାର", "start_time": 0.00, "end_time": 0.50},
            {"word": "ଆପଣ", "start_time": 0.55, "end_time": 0.85},
            {"word": "କେମିତି", "start_time": 0.90, "end_time": 1.30},
            {"word": "ଅଛନ୍ତି", "start_time": 1.35, "end_time": 1.75}
        ],
        [
            {"word": "ଆଜି", "start_time": 0.00, "end_time": 0.30},
            {"word": "ଆକାଶ", "start_time": 0.35, "end_time": 0.70},
            {"word": "ଖୁବ", "start_time": 0.75, "end_time": 1.00},
            {"word": "ସୁନ୍ଦର", "start_time": 1.05, "end_time": 1.55},
            {"word": "ଅଛି", "start_time": 1.60, "end_time": 1.85}
        ]
    ],
    "Gujarati": [
        [
            {"word": "નમસ્કાર", "start_time": 0.00, "end_time": 0.50},
            {"word": "તમે", "start_time": 0.55, "end_time": 0.75},
            {"word": "કેમ", "start_time": 0.80, "end_time": 1.05},
            {"word": "છો", "start_time": 1.10, "end_time": 1.30}
        ],
        [
            {"word": "આજનું", "start_time": 0.00, "end_time": 0.35},
            {"word": "આકાશ", "start_time": 0.40, "end_time": 0.75},
            {"word": "સુંદર", "start_time": 0.80, "end_time": 1.25},
            {"word": "છે", "start_time": 1.30, "end_time": 1.50}
        ]
    ],
    "English": [
        [
            {"word": "Hello", "start_time": 0.00, "end_time": 0.35},
            {"word": "how", "start_time": 0.40, "end_time": 0.60},
            {"word": "are", "start_time": 0.65, "end_time": 0.75},
            {"word": "you", "start_time": 0.80, "end_time": 1.00}
        ],
        [
            {"word": "The", "start_time": 0.00, "end_time": 0.15},
            {"word": "weather", "start_time": 0.20, "end_time": 0.55},
            {"word": "today", "start_time": 0.60, "end_time": 0.85},
            {"word": "is", "start_time": 0.90, "end_time": 1.00},
            {"word": "pleasant", "start_time": 1.05, "end_time": 1.55}
        ]
    ]
}

# Regex-based PII detection removed. PII is handled via Gemini in pii_detection.py.


class TranscriptionProcessor:
    def __init__(self, model_size="base"):
        """Initialize the transcription processor"""
        # Configure Gemini
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY missing in environment/.env")
        genai.configure(api_key=api_key)
        self.gemini_model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.use_gemini_pii = os.getenv("USE_GEMINI_PII", "1") == "1"
        self.temp_dir = tempfile.mkdtemp(prefix="transcription_")
        print(f"Temporary directory created at: {self.temp_dir}")
    
    def extract_language_from_filename(self, filename: str) -> Optional[Tuple[str, str]]:
        """
        Extract language code from filename and return (language_name, script).
        Auto language detection is disabled; a valid language code in the
        filename is required. Expected format: *_LANGCODE_* (e.g., audio_HIN_001.wav)
        """
        filename = Path(filename).stem.upper()
        
        # Try to find language code in filename
        for lang_code, (lang_name, script) in LANG_CODE_MAP.items():
            if lang_code in filename:
                print(f"Detected language: {lang_name} ({lang_code})")
                return (lang_name, script)
        
        # Auto-detection is not allowed; enforce explicit language via filename
        raise ValueError(
            "No language code detected in filename. Include one of "
            f"{list(LANG_CODE_MAP.keys())} in the filename, e.g., myaudio_HIN_001.wav"
        )
    
    def get_whisper_language_code(self, language_name: str) -> Optional[str]:
        """
        Deprecated: Whisper removed. Kept for backward compatibility.
        """
        return None
        
    def transcribe_audio(self, audio_path: str, language_info: Optional[Tuple[str, str]] = None) -> Dict[str, Any]:
        """
        Transcribe audio using Gemini and return text and word-level timestamps.
        """
        print(f"Transcribing audio file with Gemini: {audio_path}")

        audio_file = Path(audio_path)
        if not audio_file.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # Build prompt to request JSON with words and timestamps
        lang_name = language_info[0] if language_info else "Auto-detect"
        script = language_info[1] if language_info else ""
        prompt = (
            f"You are a precise ASR system for {lang_name}. "
            f"Transcribe the audio verbatim in native script {('(' + script + ' script)') if script else ''}. "
            "Preserve code-switching. Return ONLY a single JSON object with keys: "
            "text (full transcription string), words (array of objects with fields 'word', 'start_time', 'end_time' in seconds as floats)."
        )

        # Upload and call model
        model = genai.GenerativeModel(self.gemini_model_name)
        uploaded = genai.upload_file(path=str(audio_file))
        try:
            response = model.generate_content([prompt, uploaded])
        finally:
            try:
                genai.delete_file(uploaded.name)
            except Exception:
                pass

        response_text = getattr(response, "text", "") or str(response)

        # Parse JSON from response
        parsed: Dict[str, Any] = {}
        try:
            import json as _json
            import re as _re
            m = _re.search(r"(\{[\s\S]*\})", response_text)
            if m:
                parsed = _json.loads(m.group(1))
        except Exception as e:
            raise ValueError(f"Failed to parse Gemini response JSON: {e}\nRaw: {response_text[:500]}")

        text = parsed.get("text", "")
        words = parsed.get("words", [])

        # Normalize to expected structure similar to Whisper result
        result: Dict[str, Any] = {
            'text': text,
            'word_timestamps': [
                {
                    'word': w.get('word', '').strip(),
                    'start_time': None if w.get('start_time') is None else float(w.get('start_time')),
                    'end_time': None if w.get('end_time') is None else float(w.get('end_time')),
                }
                for w in words if isinstance(w, dict)
            ]
        }

        if language_info:
            result['detected_language_name'] = language_info[0]
            result['script'] = language_info[1]

        return result
    
    def extract_word_timestamps(self, transcription_result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Extract word-level timestamps from transcription result
        """
        word_timestamps = []
        
        if 'word_timestamps' in transcription_result:
            for w in transcription_result['word_timestamps']:
                start_time = w.get('start_time')
                end_time = w.get('end_time')
                word_timestamps.append({
                    'word': w.get('word', '').strip(),
                    'start_time': None if start_time is None else round(float(start_time), 2),
                    'end_time': None if end_time is None else round(float(end_time), 2)
                })
        elif 'segments' in transcription_result:
            for segment in transcription_result['segments']:
                if 'words' in segment:
                    for word_info in segment['words']:
                        word_timestamps.append({
                            'word': word_info.get('word', '').strip(),
                            'start_time': round(word_info.get('start', 0.0), 2),
                            'end_time': round(word_info.get('end', 0.0), 2)
                        })
        
        return word_timestamps
    
    def save_timestamps_to_temp(self, word_timestamps: List[Dict], audio_filename: str, language_info: Optional[Tuple[str, str]] = None) -> str:
        """
        Save word timestamps to temporary folder with metadata
        """
        base_name = Path(audio_filename).stem
        temp_file_path = os.path.join(self.temp_dir, f"{base_name}_timestamps.json")
        
        # Prepare data with metadata
        data = {
            "filename": audio_filename,
            "language": language_info[0] if language_info else "Unknown",
            "script": language_info[1] if language_info else "Unknown",
            "timestamp": datetime.now().isoformat(),
            "word_count": len(word_timestamps),
            "words": word_timestamps
        }
        
        with open(temp_file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"Word timestamps saved to: {temp_file_path}")
        return temp_file_path

    # def save_timestamps_copy_to_cwd(self, temp_file_path: str) -> str:
    #     """
    #     Save a copy of the timestamps JSON in the current working directory.
    #     """
    #     try:
    #         cwd = os.getcwd()
    #         dest_path = os.path.join(cwd, os.path.basename(temp_file_path))
    #         shutil.copyfile(temp_file_path, dest_path)
    #         print(f"Timestamps copy saved to CWD: {dest_path}")
    #         return dest_path
    #     except Exception as e:
    #         print(f"Warning: could not save timestamps copy to CWD: {e}")
    #         return ""
    
    # Regex-based PII detection and Excel writer removed.
    
    def save_transcription(self, transcription_text: str, audio_filename: str, language_info: Optional[Tuple[str, str]] = None, output_dir: Optional[str] = None) -> str:
        """
        Save complete transcription to text file
        """
        # Determine output directory as the directory of the input audio file
        audio_dir = str(Path(audio_filename).parent)
        target_dir = audio_dir if audio_dir else os.getcwd()
        os.makedirs(target_dir, exist_ok=True)

        # Generate transcription filename based on audio filename in the same folder
        base_name = Path(audio_filename).stem
        txt_filename = f"{base_name}_transcription.txt"
        txt_path = os.path.join(target_dir, txt_filename)
        
        # Save transcription with metadata header
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("="*60 + "\n")
            f.write(f"TRANSCRIPTION: {audio_filename}\n")
            if language_info:
                f.write(f"Language: {language_info[0]} ({language_info[1]} Script)\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*60 + "\n\n")
            f.write(transcription_text)
        
        print(f"Transcription saved to: {txt_path}")
        return txt_path
    
    def save_transcription_excel(
        self,
        transcription_text: str,
        word_timestamps: List[Dict[str, Any]],
        audio_filename: str,
        language_info: Optional[Tuple[str, str]] = None,
        output_dir: Optional[str] = None,
    ) -> str:
        """
        Save transcription data (text + word timestamps) to an Excel workbook.
        """
        audio_dir = str(Path(output_dir)) if output_dir else str(Path(audio_filename).parent)
        os.makedirs(audio_dir, exist_ok=True)

        base_name = Path(audio_filename).stem
        excel_filename = f"{base_name}_Transcription.xlsx"
        excel_path = os.path.join(audio_dir, excel_filename)

        timestamps_df = pd.DataFrame(word_timestamps or [], columns=["word", "start_time", "end_time"])
        metadata = {
            "Property": [
                "Filename",
                "Language",
                "Script",
                "Word Count",
                "Transcript Length",
                "Generated At",
            ],
            "Value": [
                audio_filename,
                language_info[0] if language_info else "Unknown",
                language_info[1] if language_info else "Unknown",
                len(word_timestamps or []),
                len(transcription_text or ""),
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            ],
        }

        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            timestamps_df.to_excel(writer, sheet_name="Word_Timestamps", index=False)
            pd.DataFrame(metadata).to_excel(writer, sheet_name="Metadata", index=False)
            pd.DataFrame({"Transcript": [transcription_text]}).to_excel(writer, sheet_name="Transcript", index=False)

        print(f"Transcription Excel saved to: {excel_path}")
        return excel_path
    
    def process_audio_file(self, audio_path: str, language_info: Optional[Tuple[str, str]] = None) -> Dict[str, Any]:
        """
        Complete pipeline: Transcribe -> Extract timestamps -> Detect PII -> Save outputs
        """
        print("\n" + "="*70)
        print(f"Processing: {audio_path}")
        print("="*70)
        
        # Step 1: Extract language from filename
        if language_info is None:
            language_info = self.extract_language_from_filename(audio_path)
        
        # Step 2: Transcribe audio with detected language
        transcription_result = self.transcribe_audio(audio_path, language_info)
        transcription_text = transcription_result['text']
        
        print(f"Transcription complete. Text length: {len(transcription_text)} characters")
        
        # Step 3: Extract word-level timestamps
        word_timestamps = self.extract_word_timestamps(transcription_result)
        print(f"Extracted {len(word_timestamps)} words with timestamps")
        
        # Step 4: Save timestamps to temp folder
        temp_file = self.save_timestamps_to_temp(word_timestamps, audio_path, language_info)
        # Save a copy of timestamps JSON in current working directory (temporary requirement)
        #_ = self.save_timestamps_copy_to_cwd(temp_file)
        
        # Step 5: Detect PII via Gemini only
        if self.use_gemini_pii:
            print("Running Gemini-based PII detection...")
            try:
                from curebay_pii_tagging.pii_detection import process_timestamps_file as gemini_pii
                excel_path, pii_count = gemini_pii(Path(temp_file), self.gemini_model_name, Path("pii_output"))
                pii_excel_path = str(excel_path)
                print(f"Found {pii_count} PII instance(s)")
            except Exception as e:
                print(f"Gemini PII detection failed: {e}")
                pii_excel_path = ""
                pii_count = 0
        else:
            print("USE_GEMINI_PII is disabled. Skipping PII detection.")
            pii_excel_path = ""
            pii_count = 0

        # Delete per-file temp timestamps JSON after PII processing
        try:
            if os.path.exists(temp_file):
                os.remove(temp_file)
        except Exception as e:
            print(f"Warning: could not delete temp file {temp_file}: {e}")
        
        # Step 7: Save complete transcription adjacent to the input audio file
        audio_dir = str(Path(audio_path).parent)
        transcription_path = self.save_transcription(transcription_text, audio_path, language_info, output_dir=audio_dir)
        transcription_excel_path = self.save_transcription_excel(
            transcription_text,
            word_timestamps,
            audio_path,
            language_info,
            output_dir=audio_dir,
        )
        
        print("\n" + "="*70)
        print("✓ Processing Complete!")
        print("="*70)
        
        return {
            'audio_file': audio_path,
            'language': language_info[0] if language_info else 'Auto-detected',
            'script': language_info[1] if language_info else 'Unknown',
            'transcription_file': transcription_path,
            'transcription_excel': transcription_excel_path,
            'pii_excel_file': pii_excel_path,
            'temp_timestamps_file': "",
            'word_count': len(word_timestamps),
            'pii_count': pii_count,
            'transcription_text': transcription_text
        }
    
    def process_multiple_files(self, audio_files: List[str]) -> List[Dict[str, Any]]:
        """
        Process multiple audio files
        """
        results = []
        total_files = len(audio_files)
        
        print(f"\n{'='*70}")
        print(f"BATCH PROCESSING: {total_files} files")
        print(f"{'='*70}\n")
        
        for idx, audio_file in enumerate(audio_files, 1):
            print(f"\n[{idx}/{total_files}] Processing: {audio_file}")
            try:
                result = self.process_audio_file(audio_file)
                results.append(result)
            except Exception as e:
                print(f"ERROR processing {audio_file}: {str(e)}")
                results.append({
                    'audio_file': audio_file,
                    'error': str(e),
                    'status': 'failed'
                })
        
        return results
    
    def cleanup_temp(self):
        """
        Clean up temporary directory
        """
        import shutil
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)
            print(f"Temporary directory cleaned up: {self.temp_dir}")


def main():
    """
    Main execution function
    """
    # Example usage - Single file
    audio_file = "sample_HIN_001.wav"  # Replace with your audio file
    
    # Initialize processor
    processor = TranscriptionProcessor(model_size="base")
    
    try:
        # Process single audio file
        result = processor.process_audio_file(audio_file)
        
        print("\n" + "="*70)
        print("OUTPUT SUMMARY:")
        print("="*70)
        print(f"Audio File: {result['audio_file']}")
        print(f"Language: {result['language']} ({result['script']} Script)")
        print(f"Words Transcribed: {result['word_count']}")
        print(f"PII Detected: {result['pii_count']}")
        print(f"\nOutput Files:")
        print(f"  1. Transcription: {result['transcription_file']}")
        print(f"  2. Transcription Excel: {result['transcription_excel']}")
        print(f"  3. PII Excel: {result['pii_excel_file']}")
        print(f"  4. Temp Timestamps: {result['temp_timestamps_file']}")
        print("="*70)
        
    except Exception as e:
        print(f"Error: {str(e)}")
    
    finally:
        # Optional: Uncomment to clean up temp files after processing
        # processor.cleanup_temp()
        pass


def batch_process_directory(directory_path: str, file_extension: str = ".wav"):
    """
    Process all audio files in a directory
    """
    audio_files = [
        os.path.join(directory_path, f) 
        for f in os.listdir(directory_path) 
        if f.endswith(file_extension)
    ]
    
    if not audio_files:
        print(f"No {file_extension} files found in {directory_path}")
        return
    
    processor = TranscriptionProcessor(model_size="base")
    
    try:
        results = processor.process_multiple_files(audio_files)
        
        # Generate summary report
        print("\n" + "="*70)
        print("BATCH PROCESSING SUMMARY")
        print("="*70)
        
        successful = [r for r in results if 'error' not in r]
        failed = [r for r in results if 'error' in r]
        
        print(f"Total Files: {len(audio_files)}")
        print(f"Successful: {len(successful)}")
        print(f"Failed: {len(failed)}")
        
        if successful:
            total_words = sum(r.get('word_count', 0) for r in successful)
            total_pii = sum(r.get('pii_count', 0) for r in successful)
            print(f"\nTotal Words Transcribed: {total_words}")
            print(f"Total PII Detected: {total_pii}")
        
        if failed:
            print(f"\nFailed files:")
            for r in failed:
                print(f"  - {r['audio_file']}: {r.get('error', 'Unknown error')}")
        
        print("="*70)
        
    finally:
        # processor.cleanup_temp()
        pass


if __name__ == "__main__":
    # Example 1: Process single file
    # main()
    
    # Example 2: Process all files in a directory
    # batch_process_directory("path/to/audio/files", ".wav")
    
    batch_process_directory("D:\PII_testing")