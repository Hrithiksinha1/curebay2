import torch
import torchaudio
from pyannote.audio import Pipeline
from pydub import AudioSegment
import numpy as np
import math
import json
from datetime import datetime
from pathlib import Path
import warnings
import os
import glob
from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Union
warnings.filterwarnings('ignore')

LANGUAGE_CODE_ALIASES = {
    "HINDI": "HIN",
    "HIN": "HIN",
    "HI": "HIN",
    "MARATHI": "MAR",
    "MAR": "MAR",
    "MR": "MAR",
    "BENGALI": "BEN",
    "BANGLA": "BEN",
    "BEN": "BEN",
    "BN": "BEN",
    "TAMIL": "TAM",
    "TAM": "TAM",
    "TA": "TAM",
    "ODIA": "ODI",
    "ORIYA": "ODI",
    "ODI": "ODI",
    "ORI": "ODI",
    "GUJARATI": "GUJ",
    "GUJ": "GUJ",
    "GU": "GUJ",
    "TELUGU": "TEL",
    "TEL": "TEL",
    "TE": "TEL",
    "KANNADA": "KAN",
    "KAN": "KAN",
    "KN": "KAN",
    "ENGLISH": "ENG",
    "ENG": "ENG",
    "EN": "ENG",
}

class AudioSplitterConfig:
    """Default configuration settings for AudioSplitter"""
    DEFAULT_MIN_SILENCE_DURATION = 200  # Pause threshold for detection (ms)
    DEFAULT_MIN_SPEECH_DURATION = 0     # Minimum speech segment duration (ms)
    DEFAULT_MIN_SEGMENT_DURATION = 30.0 # Minimum segment duration (seconds)
    DEFAULT_MAX_SEGMENT_DURATION = 60.0 # Maximum segment duration (seconds)
    DEFAULT_PAUSE_LOOKAHEAD = 15.0     # Pause lookahead window (seconds)
    DEFAULT_PADDING_START = 300        # Padding at start (ms)
    DEFAULT_PADDING_END = 300          # Padding at end (ms)
    DEFAULT_USE_DIARIZATION = False    # Speaker diarization enabled
    DEFAULT_HF_TOKEN = None           # Hugging Face token for diarization
    # Fallback thresholds (ms) to consider a gap a pause when lookahead is enabled
    # First value should typically match DEFAULT_MIN_SILENCE_DURATION
    DEFAULT_SILENCE_DURATION_FALLBACKS = [200, 100]

class AudioSplitter:
    """
    Split audio files based on pauses/silences with detailed reporting.
    Supports multiple speakers and languages.
    """
    
    def __init__(self, 
                min_silence_duration=AudioSplitterConfig.DEFAULT_MIN_SILENCE_DURATION,
                min_speech_duration=AudioSplitterConfig.DEFAULT_MIN_SPEECH_DURATION,
                use_speaker_diarization=AudioSplitterConfig.DEFAULT_USE_DIARIZATION,
                hf_token=AudioSplitterConfig.DEFAULT_HF_TOKEN,
                padding_start_ms=AudioSplitterConfig.DEFAULT_PADDING_START,
                padding_end_ms=AudioSplitterConfig.DEFAULT_PADDING_END,
                min_segment_duration=AudioSplitterConfig.DEFAULT_MIN_SEGMENT_DURATION,
                max_segment_duration=AudioSplitterConfig.DEFAULT_MAX_SEGMENT_DURATION,
                pause_lookahead=AudioSplitterConfig.DEFAULT_PAUSE_LOOKAHEAD,
                silence_duration_fallbacks: List[int] = AudioSplitterConfig.DEFAULT_SILENCE_DURATION_FALLBACKS):
        """
        Initialize the Audio Splitter
        
        Args:
            min_silence_duration (int): Minimum silence duration in milliseconds to split
            min_speech_duration (int): Minimum speech duration in milliseconds to keep
            use_speaker_diarization (bool): Enable speaker diarization with pyannote
            hf_token (str): Hugging Face token for pyannote (required if use_speaker_diarization=True)
            padding_start_ms (int): Padding in milliseconds at the start of each segment
            padding_end_ms (int): Padding in milliseconds at the end of each segment
            min_segment_duration (float): Minimum segment duration in seconds
            max_segment_duration (float): Maximum segment duration in seconds
            pause_lookahead (float): Lookahead window in seconds to search for next pause
        """
        self.min_silence_duration = min_silence_duration
        self.min_speech_duration = min_speech_duration
        self.use_speaker_diarization = use_speaker_diarization
        self.padding_start_ms = padding_start_ms
        self.padding_end_ms = padding_end_ms
        self.min_segment_duration = min_segment_duration
        # Maximum allowed segment duration in seconds. If None, no maximum is enforced.
        self.max_segment_duration = max_segment_duration
        # Lookahead window (seconds) to search for the next pause after min_segment_duration.
        # If None, no lookahead is used and behavior is based solely on pause detection and max_segment_duration.
        self.pause_lookahead = pause_lookahead
        # Ordered list of pause thresholds (ms) to try when searching for a pause
        # within the lookahead window. The first entry should represent the
        # primary threshold; subsequent entries are fallbacks.
        self.silence_duration_fallbacks = list(silence_duration_fallbacks or [min_silence_duration])
        if self.silence_duration_fallbacks and self.silence_duration_fallbacks[0] != self.min_silence_duration:
            # Ensure the current min_silence_duration is the first tried threshold
            self.silence_duration_fallbacks = [self.min_silence_duration] + [t for t in self.silence_duration_fallbacks if t != self.min_silence_duration]
        
        # Load Silero VAD model
        print("Loading Silero VAD model...")
        self.vad_model, self.vad_utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=False
        )
        
        # Load pyannote speaker diarization if needed
        self.diarization_pipeline = None
        if use_speaker_diarization:
            if not hf_token:
                raise ValueError("Hugging Face token required for speaker diarization")
            print("Loading pyannote speaker diarization...")
            self.diarization_pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=hf_token
            )
    
    @staticmethod
    def _sanitize_stem(stem: Optional[str]) -> Optional[str]:
        if stem is None:
            return None
        sanitized = stem.replace(' ', '_')
        sanitized = ''.join(c for c in sanitized if c.isalnum() or c in ('-', '_'))
        return sanitized or None

    @staticmethod
    def _normalize_language_code(language_value: Optional[str]) -> str:
        if not language_value:
            return "UNK"
        upper = str(language_value).strip().upper()
        if not upper:
            return "UNK"

        tokens = (
            upper.replace("-", " ")
            .replace("_", " ")
            .replace("(", " ")
            .replace(")", " ")
            .replace(",", " ")
            .split()
        )

        for token in tokens + [upper]:
            if token in LANGUAGE_CODE_ALIASES:
                return LANGUAGE_CODE_ALIASES[token]

        if len(upper) >= 3:
            return upper[:3]
        return upper

    def load_audio(self, audio_path):
        """Load audio file and convert to proper format"""
        print(f"Loading audio: {audio_path}")
        
        # Load with pydub for easier manipulation
        audio = AudioSegment.from_file(audio_path)
        
        # Convert to mono and 16kHz for VAD
        audio_mono = audio.set_channels(1)
        audio_16k = audio_mono.set_frame_rate(16000)
        
        # Convert to tensor for VAD
        samples = np.array(audio_16k.get_array_of_samples(), dtype=np.float32)
        samples = samples / np.iinfo(audio_16k.array_type).max  # Normalize
        audio_tensor = torch.from_numpy(samples)
        
        return audio, audio_tensor, 16000
    
    def detect_speech_segments(self, audio_tensor, sample_rate=16000):
        """
        Detect speech segments using Silero VAD
        
        Returns:
            List of tuples (start_time, end_time, confidence)
        """
        print("Detecting speech segments with Silero VAD...")
        
        speech_timestamps = self.vad_utils[0](
            audio_tensor,
            self.vad_model,
            sampling_rate=sample_rate,
            min_silence_duration_ms=self.min_silence_duration,
            min_speech_duration_ms=self.min_speech_duration,
            return_seconds=True
        )
        
        return speech_timestamps
    
    def detect_speakers(self, audio_path):
        """
        Detect different speakers using pyannote
        
        Returns:
            Dictionary with speaker timeline
        """
        if not self.diarization_pipeline:
            return None
        
        print("Performing speaker diarization...")
        diarization = self.diarization_pipeline(audio_path)
        
        speaker_segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            speaker_segments.append({
                'start': turn.start,
                'end': turn.end,
                'speaker': speaker
            })
        
        return speaker_segments
    
    def merge_segments_with_speakers(self, speech_segments, speaker_segments):
        """Merge VAD segments with speaker information"""
        if not speaker_segments:
            return speech_segments
        
        merged = []
        for speech in speech_segments:
            start, end = speech['start'], speech['end']
            
            # Find overlapping speakers
            speakers = []
            for spk in speaker_segments:
                if not (spk['end'] < start or spk['start'] > end):
                    speakers.append(spk['speaker'])
            
            speech['speakers'] = list(set(speakers))  # Remove duplicates
            merged.append(speech)
        
        return merged
    
    def create_intelligent_splits(self, speech_segments, audio_duration):
        """
        Create split points based on intelligent pause detection.
        Ensures segments are at least min_segment_duration seconds and splits only at pauses.
        
        Returns:
            List of split information with reasons
        """
        print(f"\nApplying intelligent splitting logic (min segment: {self.min_segment_duration}s, lookahead: {self.pause_lookahead})...")

        splits = []
        if not speech_segments:
            return splits

        n = len(speech_segments)
        idx = 0
        while idx < n:
            # Start time for this candidate segment
            segment_start = speech_segments[idx]['start']

            # Grow until at least min_segment_duration
            j = idx
            while j < n and (speech_segments[j]['end'] - segment_start) < self.min_segment_duration:
                j += 1

            # Decide chosen_end based on lookahead and pauses
            if j >= n:
                chosen_end = max(segment_start + self.min_segment_duration, speech_segments[-1]['end'])
                pause_after = 0
                split_reason = [f"Last segment (duration: {chosen_end - segment_start:.2f}s)"]
            else:
                pause_after = 0
                split_reason = []
                if self.pause_lookahead:
                    look_start = segment_start + self.min_segment_duration
                    look_end = look_start + self.pause_lookahead
                    found_k = None
                    used_threshold_ms = None
                    # Try primary and fallback thresholds to identify a sufficient pause
                    for threshold_ms in self.silence_duration_fallbacks:
                        for k in range(j, n - 1):
                            gap = speech_segments[k + 1]['start'] - speech_segments[k]['end']
                            # Check if the pause starts within the window and meets the threshold
                            if speech_segments[k + 1]['start'] >= look_start and speech_segments[k + 1]['start'] <= look_end and gap >= (threshold_ms / 1000.0):
                                found_k = k
                                used_threshold_ms = threshold_ms
                                break
                        if found_k is not None:
                            break
                    if found_k is not None:
                        chosen_end = max(segment_start + self.min_segment_duration, speech_segments[found_k]['end'])
                        pause_after = speech_segments[found_k + 1]['start'] - speech_segments[found_k]['end']
                        split_reason.append(f"Duration threshold met ({chosen_end - segment_start:.2f}s)")
                        split_reason.append(f"Pause ≥ {used_threshold_ms}ms within lookahead at {chosen_end:.2f}s")
                    else:
                        cap_time = segment_start + self.min_segment_duration + self.pause_lookahead
                        if self.max_segment_duration:
                            cap_time = min(cap_time, segment_start + self.max_segment_duration)
                        chosen_end = max(segment_start + self.min_segment_duration, min(cap_time, audio_duration))
                        split_reason.append(f"No pause ≥ {self.silence_duration_fallbacks[-1]}ms within lookahead; capping at {chosen_end:.2f}s")
                else:
                    # Fall back to original pause-based behavior
                    pause_len = 0
                    if j < n - 1:
                        pause_len = speech_segments[j + 1]['start'] - speech_segments[j]['end']
                    if pause_len >= (self.min_silence_duration / 1000):
                        chosen_end = max(segment_start + self.min_segment_duration, speech_segments[j]['end'])
                        pause_after = pause_len
                        split_reason.append(f"Duration threshold met ({chosen_end - segment_start:.2f}s)")
                        split_reason.append(f"Pause detected after segment: {pause_after*1000:.0f}ms")
                    else:
                        # extend to next significant pause or end
                        found_k = None
                        for k in range(j + 1, n - 1):
                            if speech_segments[k]['start'] - speech_segments[j]['end'] >= (self.min_silence_duration / 1000):
                                found_k = k
                                break
                        if found_k is not None:
                            chosen_end = max(segment_start + self.min_segment_duration, speech_segments[found_k]['end'])
                        else:
                            chosen_end = max(segment_start + self.min_segment_duration, audio_duration)

            # Ensure chosen_end respects min_segment_duration for non-final segments
            if chosen_end - segment_start < self.min_segment_duration and idx + 1 < n:
                chosen_end = segment_start + self.min_segment_duration

            # Enforce max_segment_duration by chunking chosen range while respecting min_segment_duration
            span_start = segment_start
            remaining_duration = chosen_end - span_start
            
            while span_start < chosen_end:
                span_cap = chosen_end
                
                # If this is not the last chunk and there's enough duration left, apply max_segment_duration
                if self.max_segment_duration and remaining_duration > self.max_segment_duration:
                    # Ensure the current chunk is at least min_segment_duration
                    span_cap = min(span_start + self.max_segment_duration, chosen_end)
                    # Ensure remaining duration will be at least min_segment_duration
                    remaining_after_cap = chosen_end - span_cap
                    if remaining_after_cap > 0 and remaining_after_cap < self.min_segment_duration:
                        # Adjust current chunk to leave enough for the next one
                        span_cap = chosen_end - self.min_segment_duration
                
                overlapping = [s for s in speech_segments if not (s['end'] <= span_start or s['start'] >= span_cap)]
                all_speakers = []
                for s in overlapping:
                    all_speakers.extend(s.get('speakers', ['Unknown']))
                unique_speakers = list(set(all_speakers))

                splits.append({
                    'segment_number': len(splits) + 1,
                    'start_time': span_start,
                    'end_time': span_cap,
                    'duration': span_cap - span_start,
                    'speech_count': len(overlapping),
                    'speakers': unique_speakers,
                    'reason': split_reason.copy(),
                    'pause_after': pause_after if span_cap >= chosen_end else 0
                })

                span_start = span_cap

            # Advance idx past speeches included in chosen_end
            next_idx = idx
            while next_idx < n and speech_segments[next_idx]['start'] < chosen_end:
                next_idx += 1
            if next_idx == idx:
                next_idx = idx + 1
            idx = next_idx

        return splits

    def export_segments_with_padding(
        self,
        audio,
        splits,
        output_dir,
        audio_path=None,
        filename_builder=None,
    ):
        """
        Export pydub `audio` segments defined in `splits` to `output_dir` applying padding.

        Returns: (exported_files:list, padding_info:list)
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Determine and sanitize source stem if provided
        source_stem = None
        if audio_path:
            try:
                source_stem = self._sanitize_stem(Path(audio_path).stem)
            except Exception:
                source_stem = None

        exported_files = []
        padding_info = []

        audio_duration_ms = len(audio)

        for split in splits:
            start_ms = int(split['start_time'] * 1000)
            end_ms = int(split['end_time'] * 1000)

            padded_start = max(0, start_ms - self.padding_start_ms)
            padded_end = min(audio_duration_ms, end_ms + self.padding_end_ms)

            actual_start_pad = start_ms - padded_start
            actual_end_pad = padded_end - end_ms

            segment_audio = audio[padded_start:padded_end]

            if filename_builder:
                filename = filename_builder(split)
            elif source_stem:
                filename = f"{source_stem}_Segment_{split['segment_number']:03d}.wav"
            else:
                filename = f"Segment_{split['segment_number']:03d}.wav"

            filepath = output_path / filename
            segment_audio.export(str(filepath), format="wav")

            exported_files.append(str(filepath))
            padding_info.append({
                'start_padding_ms': actual_start_pad,
                'end_padding_ms': actual_end_pad,
                'original_start_ms': start_ms,
                'original_end_ms': end_ms,
                'padded_start_ms': padded_start,
                'padded_end_ms': padded_end
            })

            print(f"  ✓ {filename} ({split['duration']:.2f}s + {(actual_start_pad + actual_end_pad)/1000:.2f}s padding)")

        return exported_files, padding_info
    
    def _allocate_segment_filename(
        self,
        source_stem: str,
        language_code: str,
        language_counts: Dict[str, int],
        export_format: str,
    ) -> str:
        language_counts[language_code] += 1
        return f"{source_stem}_{language_code.lower()}_{language_counts[language_code]:03d}.{export_format}"

    def _export_language_clip(
        self,
        clip_audio: AudioSegment,
        output_dir: Path,
        source_stem: str,
        language_code: str,
        language_counts: Dict[str, int],
        export_format: str,
        start_time: float,
        end_time: float,
        source_segment_start: float,
        source_segment_end: float,
    ) -> Dict[str, Union[str, float]]:
        filename = self._allocate_segment_filename(source_stem, language_code, language_counts, export_format)
        filepath = output_dir / filename
        clip_audio.export(str(filepath), format=export_format)
        print(f"  ✓ {filename} ({end_time - start_time:.2f}s, language={language_code})")
        return {
            "file": str(filepath),
            "language_code": language_code,
            "start_time": round(start_time, 3),
            "end_time": round(end_time, 3),
            "duration": round(end_time - start_time, 3),
            "source_language_start": round(source_segment_start, 3),
            "source_language_end": round(source_segment_end, 3),
        }

    def _segment_language_with_config(
        self,
        segment_audio: AudioSegment,
        segment_tensor: torch.Tensor,
        sample_rate: int,
        output_dir: Path,
        source_stem: str,
        language_code: str,
        language_counts: Dict[str, int],
        offset_seconds: float,
        export_format: str,
    ) -> List[Dict[str, Union[str, float]]]:
        segment_duration = len(segment_audio) / 1000.0
        if segment_duration <= 0:
            return []

        speech_timestamps = self.detect_speech_segments(segment_tensor, sample_rate=sample_rate)
        speech_segments = [
            {'start': ts['start'], 'end': ts['end']}
            for ts in speech_timestamps
        ]

        if not speech_segments:
            return [
                self._export_language_clip(
                    segment_audio,
                    output_dir,
                    source_stem,
                    language_code,
                    language_counts,
                    export_format,
                    start_time=offset_seconds,
                    end_time=offset_seconds + segment_duration,
                    source_segment_start=offset_seconds,
                    source_segment_end=offset_seconds + segment_duration,
                )
            ]

        splits = self.create_intelligent_splits(speech_segments, segment_duration)
        if not splits:
            return [
                self._export_language_clip(
                    segment_audio,
                    output_dir,
                    source_stem,
                    language_code,
                    language_counts,
                    export_format,
                    start_time=offset_seconds,
                    end_time=offset_seconds + segment_duration,
                    source_segment_start=offset_seconds,
                    source_segment_end=offset_seconds + segment_duration,
                )
            ]

        def filename_builder(_split: Dict[str, float]) -> str:
            return self._allocate_segment_filename(
                source_stem, language_code, language_counts, export_format
            )

        exported_files, _padding = self.export_segments_with_padding(
            segment_audio,
            splits,
            output_dir,
            audio_path=None,
            filename_builder=filename_builder,
        )

        metadata: List[Dict[str, Union[str, float]]] = []
        for idx, file_path in enumerate(exported_files):
            split = splits[idx]
            metadata.append({
                "file": file_path,
                "language_code": language_code,
                "start_time": round(split['start_time'] + offset_seconds, 3),
                "end_time": round(split['end_time'] + offset_seconds, 3),
                "duration": round(split['duration'], 3),
                "source_language_start": round(offset_seconds, 3),
                "source_language_end": round(offset_seconds + segment_duration, 3),
            })

        return metadata

    def segment_by_language(
        self,
        audio_path: str,
        language_segments: Sequence[Union[Dict[str, float], object]],
        base_output_dir: str = "language_segments",
        segment_large_with_config: bool = True,
        export_format: Optional[str] = None,
    ) -> List[Dict[str, Union[str, float]]]:
        """
        Segment an audio file using explicit language timestamps.

        Args:
            audio_path: Path to the audio file.
            language_segments: Iterable of dicts or objects with start_time/end_time and language info.
            base_output_dir: Directory for saving segmented audio files.
            segment_large_with_config: If True, segments longer than max_segment_duration
                will be further split using the intelligent splitting logic.
            export_format: Optional override for output format (default: source file extension or wav).

        Returns:
            List of metadata dictionaries describing each exported segment.
        """
        if not language_segments:
            raise ValueError("language_segments is empty; provide at least one segment with timestamps.")

        audio, audio_tensor, sample_rate = self.load_audio(audio_path)
        audio_duration = len(audio) / 1000.0

        source_stem = self._sanitize_stem(Path(audio_path).stem) or "audio_segment"
        chosen_format = (export_format or Path(audio_path).suffix.lower().lstrip(".")) or "wav"
        chosen_format = chosen_format.lower()

        output_dir = Path(base_output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        max_duration = self.max_segment_duration or AudioSplitterConfig.DEFAULT_MAX_SEGMENT_DURATION

        normalized_segments = []
        for seg in language_segments:
            if isinstance(seg, dict):
                start = float(seg.get("start_time", seg.get("start", 0.0)))
                end = float(seg.get("end_time", seg.get("end", 0.0)))
                language_value = seg.get("language_code") or seg.get("language")
            else:
                start = float(getattr(seg, "start_time", 0.0))
                end = float(getattr(seg, "end_time", 0.0))
                language_value = getattr(seg, "language_code", None) or getattr(seg, "language", None)

            start = max(0.0, min(start, audio_duration))
            end = max(start, min(end, audio_duration))

            if end <= start:
                continue

            language_code = self._normalize_language_code(language_value)
            normalized_segments.append({
                "start": start,
                "end": end,
                "language_code": language_code,
                "language_value": language_value,
            })

        if not normalized_segments:
            raise ValueError("No valid language segments provided after normalization.")

        normalized_segments.sort(key=lambda x: x["start"])

        print(f"\nSegmenting {audio_path} using {len(normalized_segments)} language segments…")

        language_counts: Dict[str, int] = defaultdict(int)
        results: List[Dict[str, Union[str, float]]] = []

        for seg in normalized_segments:
            start = seg["start"]
            end = seg["end"]
            language_code = seg["language_code"]
            duration = end - start

            print(f"- Language {language_code}: {duration:.2f}s ({start:.2f}–{end:.2f})")

            start_ms = int(start * 1000)
            end_ms = int(end * 1000)
            segment_audio = audio[start_ms:end_ms]

            start_sample = int(start * sample_rate)
            end_sample = int(end * sample_rate)
            if end_sample <= start_sample:
                continue

            segment_tensor = audio_tensor[start_sample:end_sample].clone()

            if segment_large_with_config and duration > max_duration:
                results.extend(
                    self._segment_language_with_config(
                        segment_audio=segment_audio,
                        segment_tensor=segment_tensor,
                        sample_rate=sample_rate,
                        output_dir=output_dir,
                        source_stem=source_stem,
                        language_code=language_code,
                        language_counts=language_counts,
                        offset_seconds=start,
                        export_format=chosen_format,
                    )
                )
            else:
                clip_metadata = self._export_language_clip(
                    clip_audio=segment_audio,
                    output_dir=output_dir,
                    source_stem=source_stem,
                    language_code=language_code,
                    language_counts=language_counts,
                    export_format=chosen_format,
                    start_time=start,
                    end_time=end,
                    source_segment_start=start,
                    source_segment_end=end,
                )
                results.append(clip_metadata)

        print(f"✓ Created {len(results)} language-aware segments in {output_dir}")
        return results

    def generate_report(self, splits, audio_duration, output_dir, exported_files, padding_info):
        """Generate comprehensive report with padding information"""
        report = {
            'timestamp': datetime.now().isoformat(),
            'settings': {
                'min_silence_duration_ms': self.min_silence_duration,
                'min_speech_duration_ms': self.min_speech_duration,
                'min_segment_duration_seconds': self.min_segment_duration,
                'pause_lookahead_seconds': self.pause_lookahead,
                'silence_duration_fallbacks_ms': self.silence_duration_fallbacks,
                'padding_start_ms': self.padding_start_ms,
                'padding_end_ms': self.padding_end_ms,
                'speaker_diarization_enabled': self.use_speaker_diarization
            },
            'audio_info': {
                'total_duration_seconds': audio_duration,
                'total_segments': len(splits),
            },
            'segments': []
        }
        
        total_speech_time = 0
        for i, split in enumerate(splits):
            total_speech_time += split['duration']
            
            pad_info = padding_info[i] if i < len(padding_info) else {}
            
            segment_info = {
                'segment_number': split['segment_number'],
                'start_time_seconds': round(split['start_time'], 3),
                'end_time_seconds': round(split['end_time'], 3),
                'duration_seconds': round(split['duration'], 3),
                'speech_segments_included': split['speech_count'],
                'speakers': split['speakers'],
                'split_reasons': split['reason'],
                'pause_after_ms': round(split['pause_after'] * 1000, 0),
                'padding': {
                    'start_padding_ms': pad_info.get('start_padding_ms', 0),
                    'end_padding_ms': pad_info.get('end_padding_ms', 0),
                    'original_start_ms': pad_info.get('original_start_ms', 0),
                    'original_end_ms': pad_info.get('original_end_ms', 0),
                    'padded_start_ms': pad_info.get('padded_start_ms', 0),
                    'padded_end_ms': pad_info.get('padded_end_ms', 0)
                },
                'output_file': exported_files[i] if i < len(exported_files) else None
            }
            report['segments'].append(segment_info)
        
        report['audio_info']['total_speech_duration_seconds'] = round(total_speech_time, 3)
        report['audio_info']['silence_duration_seconds'] = round(audio_duration - total_speech_time, 3)
        
        # Save report
        report_path = Path(output_dir) / 'split_report.json'
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        # Print summary
        print("\n" + "="*70)
        print("SPLIT REPORT SUMMARY")
        print("="*70)
        print(f"Total Duration: {audio_duration:.2f}s")
        print(f"Speech Duration: {total_speech_time:.2f}s ({total_speech_time/audio_duration*100:.1f}%)")
        print(f"Silence Duration: {audio_duration - total_speech_time:.2f}s")
        print(f"Number of Segments: {len(splits)}")
        print(f"Average Segment Duration: {total_speech_time/len(splits):.2f}s")
        print(f"Padding Applied: Start {self.padding_start_ms}ms, End {self.padding_end_ms}ms")
        print(f"\nSegment Details:")
        for split in splits:
            print(f"  Segment {split['segment_number']:02d}: {split['duration']:6.2f}s | {', '.join(split['reason'][:2])}")
        print(f"\nDetailed report saved to: {report_path}")
        print("="*70 + "\n")
        
        return report
    
    def process(self, audio_path, output_dir="output_segments"):
        """
        Main processing pipeline for a single audio file
        
        Args:
            audio_path (str): Path to input audio file
            output_dir (str): Directory to save output segments
        
        Returns:
            dict: Processing report
        """
        # Load audio
        audio, audio_tensor, sample_rate = self.load_audio(audio_path)
        audio_duration = len(audio) / 1000.0  # Convert to seconds
        
        # Detect speech segments
        speech_timestamps = self.detect_speech_segments(audio_tensor, sample_rate=sample_rate)
        
        # Convert to dict format
        speech_segments = [
            {'start': ts['start'], 'end': ts['end']} 
            for ts in speech_timestamps
        ]
        
        print(f"Detected {len(speech_segments)} speech segments")
        
        # Detect speakers if enabled
        speaker_segments = None
        if self.use_speaker_diarization:
            speaker_segments = self.detect_speakers(audio_path)
            speech_segments = self.merge_segments_with_speakers(
                speech_segments, speaker_segments
            )
        
        # Create intelligent splits (minimum 10 seconds, split at pauses)
        splits = self.create_intelligent_splits(speech_segments, audio_duration)
        
        # Export segments with padding
        exported_files, padding_info = self.export_segments_with_padding(
            audio, splits, output_dir, audio_path=audio_path
        )
        
        # Generate report
        report = self.generate_report(
            splits, audio_duration, output_dir, exported_files, padding_info
        )
        
        return report
    
    def create_output_folder_name(self, audio_path: str, base_output_dir: str = "output_segments") -> str:
        """
        Create a unique output folder name based on the audio file name
        
        Args:
            audio_path (str): Path to the audio file
            base_output_dir (str): Base directory for outputs
            
        Returns:
            str: Full path to the output directory
        """
        audio_file = Path(audio_path)
        # Remove extension and create folder name
        folder_name = f"{audio_file.stem}_segments"
        return os.path.join(base_output_dir, folder_name)
    
    def process_batch(self, audio_paths: Union[str, List[str]], base_output_dir: str = "output_segments", 
                     continue_on_error: bool = True) -> dict:
        """
        Process multiple audio files with separate output folders
        
        Args:
            audio_paths (str or List[str]): Single audio file path, list of paths, or glob pattern
            base_output_dir (str): Base directory for all outputs
            continue_on_error (bool): Whether to continue processing other files if one fails
            
        Returns:
            dict: Batch processing summary with individual results
        """
        # Handle different input types
        if isinstance(audio_paths, str):
            if '*' in audio_paths or '?' in audio_paths:
                # Glob pattern
                audio_files = glob.glob(audio_paths)
            else:
                # Single file
                audio_files = [audio_paths]
        else:
            # List of files
            audio_files = audio_paths
        
        # Filter to only existing audio files
        valid_audio_files = []
        for file_path in audio_files:
            if os.path.exists(file_path):
                # Check if it's an audio file by extension
                if Path(file_path).suffix.lower() in ['.wav', '.mp3', '.m4a', '.flac', '.ogg', '.aac']:
                    valid_audio_files.append(file_path)
                else:
                    print(f"⚠️  Skipping non-audio file: {file_path}")
            else:
                print(f"⚠️  File not found: {file_path}")
        
        if not valid_audio_files:
            print("❌ No valid audio files found to process!")
            return {'error': 'No valid audio files found'}
        
        print(f"\n🎵 Starting batch processing of {len(valid_audio_files)} audio files...")
        print("="*80)
        
        # Create base output directory
        os.makedirs(base_output_dir, exist_ok=True)
        
        batch_results = {
            'timestamp': datetime.now().isoformat(),
            'total_files': len(valid_audio_files),
            'processed_successfully': 0,
            'failed_files': [],
            'results': []
        }
        
        for i, audio_path in enumerate(valid_audio_files, 1):
            print(f"\n📁 Processing file {i}/{len(valid_audio_files)}: {os.path.basename(audio_path)}")
            print("-" * 60)
            
            try:
                # Create unique output folder for this audio file
                output_dir = self.create_output_folder_name(audio_path, base_output_dir)
                
                # Process the audio file
                report = self.process(audio_path, output_dir)
                
                # Store result
                result = {
                    'input_file': audio_path,
                    'output_directory': output_dir,
                    'status': 'success',
                    'report': report
                }
                batch_results['results'].append(result)
                batch_results['processed_successfully'] += 1
                
                print(f"✅ Successfully processed: {os.path.basename(audio_path)}")
                print(f"📂 Output saved to: {output_dir}")
                
            except Exception as e:
                error_msg = f"Failed to process {audio_path}: {str(e)}"
                print(f"❌ {error_msg}")
                
                result = {
                    'input_file': audio_path,
                    'output_directory': None,
                    'status': 'failed',
                    'error': str(e)
                }
                batch_results['results'].append(result)
                batch_results['failed_files'].append(audio_path)
                
                if not continue_on_error:
                    print("🛑 Stopping batch processing due to error...")
                    break
        
        # Generate batch summary
        self.generate_batch_summary(batch_results, base_output_dir)
        
        return batch_results
    
    def generate_batch_summary(self, batch_results: dict, base_output_dir: str):
        """Generate a summary report for batch processing"""
        summary_path = os.path.join(base_output_dir, 'batch_processing_summary.json')
        
        # Save detailed summary
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(batch_results, f, indent=2, ensure_ascii=False)
        
        # Print summary to console
        print("\n" + "="*80)
        print("🎯 BATCH PROCESSING SUMMARY")
        print("="*80)
        print(f"Total files processed: {batch_results['total_files']}")
        print(f"Successfully processed: {batch_results['processed_successfully']}")
        print(f"Failed files: {len(batch_results['failed_files'])}")
        
        if batch_results['failed_files']:
            print(f"\n❌ Failed files:")
            for failed_file in batch_results['failed_files']:
                print(f"   - {failed_file}")
        
        print(f"\n📁 Output directories created:")
        for result in batch_results['results']:
            if result['status'] == 'success':
                print(f"   - {result['output_directory']}")
        
        print(f"\n📄 Detailed summary saved to: {summary_path}")
        print("="*80 + "\n")


# Example usage
if __name__ == "__main__":
    # Initialize the audio splitter using default configuration
    splitter = AudioSplitter(
        min_silence_duration=AudioSplitterConfig.DEFAULT_MIN_SILENCE_DURATION,
        min_speech_duration=AudioSplitterConfig.DEFAULT_MIN_SPEECH_DURATION,
        min_segment_duration=AudioSplitterConfig.DEFAULT_MIN_SEGMENT_DURATION,
        max_segment_duration=AudioSplitterConfig.DEFAULT_MAX_SEGMENT_DURATION,
        pause_lookahead=AudioSplitterConfig.DEFAULT_PAUSE_LOOKAHEAD,
        padding_start_ms=AudioSplitterConfig.DEFAULT_PADDING_START,
        padding_end_ms=AudioSplitterConfig.DEFAULT_PADDING_END,
        use_speaker_diarization=AudioSplitterConfig.DEFAULT_USE_DIARIZATION,
        hf_token=AudioSplitterConfig.DEFAULT_HF_TOKEN
    )
    
    # Process audio files
    audio_files ="D:/Deepgram_testing/Arabic/*.m4a"
    
    batch_results = splitter.process_batch(
        audio_paths=audio_files,
        base_output_dir="batch_output_arabic",
        continue_on_error=True
    )
    
    # Method 2b: Use glob pattern to process all audio files in current directory
    # batch_results = splitter.process_batch(
    #     audio_paths="*.wav",  # Process all .wav files
    #     base_output_dir="batch_output",
    #     continue_on_error=True
    # )
    
    # Method 2c: Process all audio files with different extensions
    # batch_results = splitter.process_batch(
    #     audio_paths=["*.wav", "*.mp3", "*.m4a"],  # Multiple patterns
    #     base_output_dir="batch_output",
    #     continue_on_error=True
    # )
    
    # OPTION 3: With speaker diarization (requires HF token)
    # splitter_with_speakers = AudioSplitter(
    #     min_silence_duration=500,
    #     min_speech_duration=250,
    #     min_segment_duration=10.0,
    #     padding_start_ms=300,
    #     padding_end_ms=300,
    #     use_speaker_diarization=True,
    #     hf_token="your_huggingface_token"  # Get from huggingface.co/settings/tokens
    # )
    # 
    # batch_results = splitter_with_speakers.process_batch(
    #     audio_paths=["*.wav"],
    #     base_output_dir="output_segments_with_speakers"
    # )