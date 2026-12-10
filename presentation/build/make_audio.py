"""Generate the English narration audio from ``narration.py``.

Pipeline
1. speak each slide with a neural TTS voice (edge-tts, no API key),
2. decode to 24 kHz mono PCM, insert an 0.8 s pause between slides,
3. concatenate into the full WAV, then encode the full MP3 from that PCM,
4. write ``audio/narration_manifest.json`` with measured metadata.

Nothing is faked: every duration, sample rate and bitrate written to the
manifest is read back from the generated files with ``wave``/``mutagen``.

Run:  .venv/Scripts/python.exe presentation/build/make_audio.py
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
import subprocess
import sys
import wave
from pathlib import Path

import edge_tts
import imageio_ffmpeg
from mutagen.mp3 import MP3

sys.path.insert(0, str(Path(__file__).resolve().parent))
import narration  # noqa: E402

PRES = Path(__file__).resolve().parents[1]
AUDIO = PRES / "audio"
SLIDES_DIR = AUDIO / "slides"
BUILD = AUDIO / "_build"

VOICE = "en-US-AndrewNeural"
RATE = "-15%"
VOLUME = "+0%"
GAP_SECONDS = 0.8
SR = 24000

# Tokens the synthesiser would otherwise spell or read wrongly. Applied to the
# spoken text only; the written script keeps its normal typography.
SPEECH_SUBS = [
    (r"AI4I", "A I four I"),
    (r"\bANN\b", "A N N"),
    (r"\bRNN\b", "R N N"),
    (r"\bLSTM\b", "L S T M"),
    (r"\bMLP\b", "M L P"),
    (r"\bUCI\b", "U C I"),
    (r"ROC-AUC", "R O C A U C"),
    (r"\bF1\b", "F one"),
    (r"σ", "sigma"),
    (r"°C", "degrees Celsius"),
    (r"°", " degrees"),
    (r"%", " percent"),
    (r"→", "to"),
    (r"−", "minus"),
    (r"—", ", "),
    (r"\s+", " "),
]


def to_speech(body: str) -> str:
    out = body
    for pat, rep in SPEECH_SUBS:
        out = re.sub(pat, rep, out)
    return out.strip()


def ffmpeg(*args: str) -> None:
    exe = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-y", *args],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr[-800:]}")


def wav_info(path: Path) -> dict:
    with wave.open(str(path), "rb") as w:
        frames = w.getnframes()
        return {
            "sample_rate": w.getframerate(),
            "channels": w.getnchannels(),
            "sample_width_bytes": w.getsampwidth(),
            "frames": frames,
            "seconds": round(frames / w.getframerate(), 3),
        }


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


async def speak_one(text: str, path: Path) -> None:
    await edge_tts.Communicate(text, VOICE, rate=RATE, volume=VOLUME).save(str(path))


async def main() -> int:
    AUDIO.mkdir(parents=True, exist_ok=True)
    SLIDES_DIR.mkdir(parents=True, exist_ok=True)
    BUILD.mkdir(parents=True, exist_ok=True)

    # Resumable: a run interrupted by a timeout or a network drop keeps the
    # slides it already produced and only re-speaks the missing ones.
    script_hash = hashlib.sha256(Path(narration.__file__).read_bytes()).hexdigest()[:16]
    key = f"{VOICE}|{RATE}|{VOLUME}|{script_hash}"
    state_file = BUILD / "state.json"
    reuse = False
    if state_file.exists():
        try:
            reuse = json.loads(state_file.read_text(encoding="utf-8")).get("key") == key
        except Exception:
            reuse = False
    if not reuse:
        for old in list(SLIDES_DIR.glob("Slide_*.mp3")) + list(BUILD.glob("slide_*.wav")):
            old.unlink()
        print("voice/script changed — regenerating every slide", flush=True)
    state_file.write_text(json.dumps({"key": key, "voice": VOICE, "rate": RATE}), encoding="utf-8")

    records = []
    for slide in narration.SLIDES:
        n = slide["n"]
        mp3 = SLIDES_DIR / f"Slide_{n:02d}.mp3"
        text = to_speech(narration.spoken(slide))
        have = mp3.exists() and mp3.stat().st_size > 4000
        if not (reuse and have):
            last_err = None
            for attempt in range(3):
                try:
                    await speak_one(text, mp3)
                    if mp3.exists() and mp3.stat().st_size > 4000:
                        last_err = None
                        break
                except Exception as exc:  # network hiccup, retry
                    last_err = exc
                await asyncio.sleep(1.5)
            if last_err is not None or not mp3.exists():
                raise RuntimeError(f"slide {n}: synthesis failed ({last_err})")
        else:
            print(f"  slide {n:02d}  reused existing audio", flush=True)

        wav = BUILD / f"slide_{n:02d}.wav"
        if not wav.exists() or wav.stat().st_mtime < mp3.stat().st_mtime:
            ffmpeg("-i", str(mp3), "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(wav))
        info = MP3(str(mp3)).info
        words = narration.words(slide)
        secs = round(info.length, 3)
        records.append({
            "slide": n,
            "title": slide["title"],
            "file": f"slides/Slide_{n:02d}.mp3",
            "words": words,
            "seconds": secs,
            "duration": f"{int(secs // 60)}:{secs % 60:05.2f}",
            "wpm": round(words / secs * 60, 1),
            "mp3_bytes": mp3.stat().st_size,
            "mp3_bitrate_kbps": round(info.bitrate / 1000, 1),
            "mp3_sample_rate": info.sample_rate,
            "mp3_channels": info.channels,
            "wav": wav.relative_to(AUDIO).as_posix(),
            "wav_seconds": wav_info(wav)["seconds"],
            "sha256": sha256(mp3),
        })
        print(f"  slide {n:02d}  {secs:6.2f} s  {records[-1]['wpm']:5.1f} wpm  "
              f"{records[-1]['mp3_bytes']} B", flush=True)

    # ---- silence + concatenation ------------------------------------------- #
    silence = BUILD / "silence.wav"
    ffmpeg("-f", "lavfi", "-i", f"anullsrc=r={SR}:cl=mono", "-t", f"{GAP_SECONDS}",
           "-c:a", "pcm_s16le", str(silence))

    inputs, filters, layout = [], [], []
    idx = 0
    for i, rec in enumerate(records):
        inputs += ["-i", str(BUILD / f"slide_{rec['slide']:02d}.wav")]
        filters.append(f"[{idx}:a]")
        layout.append(idx)
        idx += 1
        if i < len(records) - 1:
            inputs += ["-i", str(silence)]
            filters.append(f"[{idx}:a]")
            layout.append(idx)
            idx += 1

    full_wav = AUDIO / "Smart_Factory_AI_Full_Narration.wav"
    stream = "".join(f"[{i}:a]" for i in range(idx))
    ffmpeg(*inputs, "-filter_complex", f"{stream}concat=n={idx}:v=0:a=1[out]", "-map", "[out]",
           "-ar", str(SR), "-ac", "1", "-c:a", "pcm_s16le", str(full_wav))

    full_mp3 = AUDIO / "Smart_Factory_AI_Full_Narration.mp3"
    ffmpeg("-i", str(full_wav), "-c:a", "libmp3lame", "-b:a", "96k", str(full_mp3))

    wav_meta = wav_info(full_wav)
    mp3_meta = MP3(str(full_mp3)).info
    total_words = sum(r["words"] for r in records)

    manifest = {
        "generated_with": "edge-tts neural text-to-speech (Microsoft Edge read-aloud voices)",
        "voice": VOICE,
        "voice_style": "professional academic presenter, neutral international English",
        "settings": {"rate": RATE, "volume": VOLUME, "gap_between_slides_seconds": GAP_SECONDS,
                     "speech_engine": f"edge-tts {getattr(edge_tts, '__version__', '7.x')}"},
        "script_source": "presentation/build/narration.py (same text as notes and SPEAKER_SCRIPT.md)",
        "text_normalisation": "acronyms spelled out for the synthesiser (ANN, RNN, LSTM, MLP, ROC-AUC, AI4I); "
                              "symbols expanded (°C, %, σ, −, —)",
        "total_words": total_words,
        "total_seconds": round(mp3_meta.length, 3),
        "total_duration": f"{int(mp3_meta.length // 60)}:{mp3_meta.length % 60:05.2f}",
        "overall_wpm": round(total_words / mp3_meta.length * 60, 1),
        "full_wav": {"file": full_wav.name, "bytes": full_wav.stat().st_size, **wav_meta,
                     "encoding": "PCM signed 16-bit little-endian mono"},
        "full_mp3": {"file": full_mp3.name, "bytes": full_mp3.stat().st_size,
                     "bitrate_kbps": round(mp3_meta.bitrate / 1000, 1),
                     "sample_rate": mp3_meta.sample_rate, "channels": mp3_meta.channels,
                     "seconds": round(mp3_meta.length, 3), "encoding": "MPEG-1 Layer III"},
        "per_slide": records,
        "checks": {},
    }

    sum_slides = sum(r["seconds"] for r in records)
    expect = sum_slides + GAP_SECONDS * (len(records) - 1)
    manifest["checks"] = {
        "all_files_non_empty": all(r["mp3_bytes"] > 4000 for r in records)
        and full_wav.stat().st_size > 1_000_000 and full_mp3.stat().st_size > 1_000_000,
        "per_slide_durations_within_25pct_of_word_estimate": all(
            abs(r["seconds"] - narration.estimate_seconds(next(s for s in narration.SLIDES
                                                               if s["n"] == r["slide"])))
            / narration.estimate_seconds(next(s for s in narration.SLIDES if s["n"] == r["slide"])) < 0.25
            for r in records),
        "sum_of_slides_plus_gaps_matches_full": abs(expect - mp3_meta.length) <= 0.35,
        "full_wav_is_24k_mono_16bit": wav_meta["sample_rate"] == SR and wav_meta["channels"] == 1
        and wav_meta["sample_width_bytes"] == 2,
        "inside_10_to_15_minutes": 600 <= mp3_meta.length <= 900,
    }

    (AUDIO / "narration_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print()
    print(f"total {manifest['total_duration']}  ({mp3_meta.length:.1f} s)  {manifest['overall_wpm']} wpm")
    print(f"wav  {wav_meta['seconds']} s  {wav_meta['sample_rate']} Hz  {wav_meta['channels']} ch  "
          f"{full_wav.stat().st_size/1e6:.2f} MB")
    print(f"mp3  {mp3_meta.length:.1f} s  {mp3_meta.sample_rate} Hz  {mp3_meta.bitrate//1000} kbps  "
          f"{full_mp3.stat().st_size/1e6:.2f} MB")
    for k, v in manifest["checks"].items():
        print(f"  {'PASS' if v else 'FAIL'}  {k}")
    return 0 if all(manifest["checks"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
