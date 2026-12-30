#!/usr/bin/env python3
"""Local GPU voice dictation engine for Wayland (PipeWire + faster-whisper + wl-copy + ydotool)."""

import argparse
import importlib.util
import json
import math
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

VERSION = "1.3.0"


def _default_runtime_dir() -> Path:
    xdg_runtime = os.environ.get("XDG_RUNTIME_DIR")
    if xdg_runtime:
        p = Path(xdg_runtime)
        if p.is_dir() and os.access(p, os.W_OK):
            return p
    return Path("/tmp")


_RUNTIME_DIR = _default_runtime_dir()
PID_FILE = Path(os.environ.get("DICTATE_PID_FILE") or (_RUNTIME_DIR / f"dictate-{os.getuid()}.pid"))
AUDIO_FILE = Path(os.environ.get("DICTATE_AUDIO_FILE") or (_RUNTIME_DIR / f"dictate_recording_{os.getuid()}.wav"))
SOUND_DIR = Path("/usr/share/sounds/freedesktop/stereo")

DEFAULT_CONFIG: dict[str, Any] = {
    "model_size": "base.en",
    "device": "cuda",
    "compute_type": "float16",
    "language": "en",
    "capitalize_first": False,
    "strip_trailing_period": False,
    "min_rms_threshold": 0.005,
    "min_active_frames": 2,
    "suppress_hallucinations": True,
    "hallucination_rms_ceiling": 0.02,
    "max_no_speech_prob": 0.75,
    "restore_clipboard": True,
    "clipboard_restore_delay_ms": 250,
    "max_clipboard_restore_bytes": 1_048_576,
}

# Classic Whisper phantom phrases generated on low-RMS background noise or mic hiss.
HALLUCINATION_PHRASES = frozenset(
    {
        "thank you",
        "thank you very much",
        "thanks for watching",
        "thank you for watching",
        "thanks for listening",
        "thank you for listening",
        "please subscribe",
        "like and subscribe",
        "you",
        "bye",
        "bye bye",
        "goodbye",
        "subtitles by",
        "amara org",
        "blank audio",
        "silence",
        "applause",
        "music",
        "mbc",
    }
)

BRACKETED_NONSPEECH_RE = re.compile(
    r"^\s*(?:[\[\(]\s*(?:blank_audio|silence|music|applause|laughter|inaudible|no speech|noise)\s*[\]\)]|♪+.*?♪+|\.{2,})\s*$",
    re.IGNORECASE,
)

SENSITIVE_CLIPBOARD_MIMES = frozenset(
    {
        "x-kde-passwordmanagerhint",
        "application/x-keepass",
        "application/x-bitwarden",
    }
)

PREFERRED_CLIPBOARD_MIMES = (
    "text/plain;charset=utf-8",
    "text/plain",
    "UTF8_STRING",
    "image/png",
)


def get_config_file() -> Path:
    xdg_config = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg_config) if xdg_config else Path.home() / ".config"
    return base / "dictate" / "config.json"


def _cfg_float(config: dict[str, Any], key: str, default: float, lo: float = 0.0, hi: Optional[float] = None) -> float:
    val = config.get(key, default)
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        return default
    out = float(val)
    if out < lo:
        return default
    if hi is not None and out > hi:
        return default
    return out


def _cfg_int(config: dict[str, Any], key: str, default: int, lo: int = 0, hi: Optional[int] = None) -> int:
    val = config.get(key, default)
    if isinstance(val, bool) or not isinstance(val, int):
        return default
    if val < lo or (hi is not None and val > hi):
        return default
    return val


def _cfg_bool(config: dict[str, Any], key: str, default: bool) -> bool:
    val = config.get(key, default)
    return val if isinstance(val, bool) else default


def validate_config_dict(raw_cfg: Any) -> list[str]:
    """Validate user config types & ranges (rejects bool for numeric fields)."""
    if not isinstance(raw_cfg, dict):
        return ["config root must be a JSON object"]
    errors: list[str] = []

    float_specs: dict[str, tuple[float, Optional[float]]] = {
        "min_rms_threshold": (0.0, 1.0),
        "hallucination_rms_ceiling": (0.0, 1.0),
        "max_no_speech_prob": (0.0, 1.0),
    }
    int_specs: dict[str, tuple[int, Optional[int]]] = {
        "min_active_frames": (1, 1000),
        "clipboard_restore_delay_ms": (0, 10000),
        "max_clipboard_restore_bytes": (0, 100_000_000),
    }
    bool_keys = ("capitalize_first", "strip_trailing_period", "suppress_hallucinations", "restore_clipboard")
    str_keys = ("model_size", "device", "compute_type", "language")

    for k, (lo, hi) in float_specs.items():
        if k in raw_cfg:
            v = raw_cfg[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < lo or (hi is not None and v > hi):
                errors.append(f"invalid {k}={v!r} (expected float in [{lo}, {hi}])")
    for k, (lo, hi) in int_specs.items():
        if k in raw_cfg:
            v = raw_cfg[k]
            if isinstance(v, bool) or not isinstance(v, int) or v < lo or (hi is not None and v > hi):
                errors.append(f"invalid {k}={v!r} (expected int in [{lo}, {hi}])")
    for k in bool_keys:
        if k in raw_cfg and not isinstance(raw_cfg[k], bool):
            errors.append(f"invalid {k}={raw_cfg[k]!r} (expected boolean)")
    for k in str_keys:
        if k in raw_cfg and (not isinstance(raw_cfg[k], str) or not raw_cfg[k].strip()):
            errors.append(f"invalid {k}={raw_cfg[k]!r} (expected non-empty string)")

    return errors


def load_config() -> dict[str, Any]:
    config = dict(DEFAULT_CONFIG)
    config_file = get_config_file()
    if config_file.exists():
        try:
            with open(config_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    for k, v in data.items():
                        if k in DEFAULT_CONFIG and not validate_config_dict({k: v}):
                            config[k] = v
                        elif k not in DEFAULT_CONFIG:
                            config[k] = v
        except Exception:
            pass
    return config


def play_sound(sound_name: str) -> None:
    sound_path = SOUND_DIR / f"{sound_name}.oga"
    if sound_path.exists() and shutil.which("pw-play"):
        subprocess.Popen(
            ["pw-play", str(sound_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def notify(summary: str, body: str = "", icon: str = "microphone", expire_ms: int = 2000) -> None:
    if shutil.which("notify-send"):
        subprocess.Popen(
            ["notify-send", "-a", "Dictation", "-i", icon, "-t", str(expire_ms), summary, body],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def is_recording_alive() -> bool:
    if not PID_FILE.exists():
        return False
    try:
        pid = int(PID_FILE.read_text(encoding="utf-8").strip())
        os.kill(pid, 0)
        return True
    except (ValueError, OSError):
        PID_FILE.unlink(missing_ok=True)
        return False


def start_recording() -> None:
    AUDIO_FILE.unlink(missing_ok=True)
    proc = subprocess.Popen(
        ["pw-record", "--rate", "16000", "--channels", "1", str(AUDIO_FILE)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    PID_FILE.write_text(str(proc.pid), encoding="utf-8")
    play_sound("message")
    notify("🎙️ Listening...", "Speak now. Press hotkey again to finish.", expire_ms=2500)
    print("Recording started. PID:", proc.pid)


def load_audio_16k_mono(audio_path: Path):
    """Decode audio to 16 kHz mono float32 ndarray, bypassing faster_whisper's av.open(metadata_errors=...) call."""
    if not Path(audio_path).exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    import numpy as np

    # Fast path for standard 16 kHz mono 16-bit PCM WAV from pw-record
    try:
        with wave.open(str(audio_path), "rb") as wf:
            if (
                wf.getcomptype() == "NONE"
                and wf.getsampwidth() == 2
                and wf.getnchannels() == 1
                and wf.getframerate() == 16000
            ):
                raw = wf.readframes(wf.getnframes())
                return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    except wave.Error:
        pass

    # Fallback for non-standard WAV or other container formats using PyAV without deprecated kwargs
    import av

    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=16000)
    chunks = []
    with av.open(str(audio_path), mode="r") as container:
        for packet in container.decode(audio=0):
            for frame in resampler.resample(packet):
                chunks.append(frame.to_ndarray())
        for frame in resampler.resample(None):
            chunks.append(frame.to_ndarray())

    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks, axis=-1).reshape(-1).astype(np.float32) / 32768.0


def compute_audio_stats(
    audio: Any,
    sample_rate: int = 16000,
    frame_ms: int = 100,
    min_rms_threshold: float = 0.005,
) -> dict[str, Any]:
    """Compute global RMS, peak amplitude, and windowed active-frame stats (numpy or Python sequence)."""
    n = len(audio)
    if n == 0:
        return {
            "samples": 0,
            "duration_sec": 0.0,
            "rms": 0.0,
            "peak": 0.0,
            "max_frame_rms": 0.0,
            "active_frames": 0,
            "total_frames": 0,
        }

    frame_len = max(1, int(sample_rate * frame_ms / 1000))

    # Fast vectorized path when numpy ndarray is provided
    if hasattr(audio, "dtype") and hasattr(audio, "reshape") and hasattr(audio, "mean"):
        import numpy as np

        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        rms = float(np.sqrt(np.mean(arr * arr)))
        peak = float(np.max(np.abs(arr)))
        num_full = len(arr) // frame_len
        max_frame_rms = rms
        active_frames = 0
        total_frames = num_full
        if num_full > 0:
            frames = arr[: num_full * frame_len].reshape(num_full, frame_len)
            frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
            max_frame_rms = float(np.max(frame_rms))
            active_frames = int(np.sum(frame_rms >= min_rms_threshold))
            rem = arr[num_full * frame_len :]
            if rem.size > 0:
                total_frames += 1
                rem_rms = float(np.sqrt(np.mean(rem * rem)))
                if rem_rms > max_frame_rms:
                    max_frame_rms = rem_rms
                if rem_rms >= min_rms_threshold:
                    active_frames += 1
        else:
            total_frames = 1
            active_frames = 1 if rms >= min_rms_threshold else 0
    else:
        sq_sum = 0.0
        peak = 0.0
        for s in audio:
            v = float(s)
            av_v = abs(v)
            if av_v > peak:
                peak = av_v
            sq_sum += v * v
        rms = math.sqrt(sq_sum / n)
        max_frame_rms = 0.0
        active_frames = 0
        total_frames = 0
        for idx in range(0, n, frame_len):
            chunk = audio[idx : idx + frame_len]
            if not chunk:
                continue
            total_frames += 1
            c_rms = math.sqrt(sum(float(x) * float(x) for x in chunk) / len(chunk))
            if c_rms > max_frame_rms:
                max_frame_rms = c_rms
            if c_rms >= min_rms_threshold:
                active_frames += 1

    return {
        "samples": n,
        "duration_sec": round(n / float(sample_rate), 4),
        "rms": round(rms, 6),
        "peak": round(peak, 6),
        "max_frame_rms": round(max_frame_rms, 6),
        "active_frames": active_frames,
        "total_frames": total_frames,
    }


def is_low_rms_silence(
    audio: Any,
    config: dict[str, Any],
    sample_rate: int = 16000,
) -> tuple[bool, dict[str, Any]]:
    """Return (True, stats) when audio is effectively silent or a single brief key-click impulse."""
    threshold = _cfg_float(config, "min_rms_threshold", float(DEFAULT_CONFIG["min_rms_threshold"]), 0.0, 1.0)
    min_active_frames = _cfg_int(config, "min_active_frames", int(DEFAULT_CONFIG["min_active_frames"]), 1, 1000)
    stats = compute_audio_stats(audio, sample_rate=sample_rate, frame_ms=100, min_rms_threshold=threshold)

    if stats["samples"] == 0:
        return True, stats
    if threshold <= 0.0:
        return False, stats

    # Very short clips (<200ms) fall back to direct RMS gate
    if stats["total_frames"] < min_active_frames:
        return stats["rms"] < threshold, stats

    # Suppress quiet hiss/silence AND isolated single-frame hotkey clicks
    if stats["max_frame_rms"] < threshold or stats["active_frames"] < min_active_frames:
        return True, stats

    return False, stats


def _normalize_phrase(text: str) -> str:
    lowered = text.lower()
    cleaned = re.sub(r"[^\w\s]", " ", lowered, flags=re.UNICODE)
    cleaned = cleaned.replace("_", " ")
    return re.sub(r"\s+", " ", cleaned).strip()


def filter_hallucination(
    segments: list[Any],
    audio_stats: dict[str, Any],
    config: dict[str, Any],
) -> tuple[str, bool]:
    """Filter Whisper silence hallucinations and high no_speech_prob segments.

    Preserves Unicode / non-Latin dictation while filtering punctuation-only output.
    Returns (cleaned_text, was_suppressed).
    """
    suppress_enabled = _cfg_bool(config, "suppress_hallucinations", True)
    max_no_speech_prob = _cfg_float(config, "max_no_speech_prob", float(DEFAULT_CONFIG["max_no_speech_prob"]), 0.0, 1.0)
    rms_ceiling = _cfg_float(config, "hallucination_rms_ceiling", float(DEFAULT_CONFIG["hallucination_rms_ceiling"]), 0.0, 1.0)

    kept_texts: list[str] = []
    no_speech_probs: list[float] = []
    saw_any_text = False

    for seg in segments:
        raw = (getattr(seg, "text", "") or "").strip()
        if not raw:
            continue
        saw_any_text = True
        nsp = float(getattr(seg, "no_speech_prob", 0.0) or 0.0)
        avg_lp = float(getattr(seg, "avg_logprob", 0.0) or 0.0)

        if suppress_enabled:
            if BRACKETED_NONSPEECH_RE.match(raw):
                continue
            if nsp >= 0.85:
                continue
            if nsp >= max_no_speech_prob and (avg_lp <= -1.0 or _normalize_phrase(raw) in HALLUCINATION_PHRASES):
                continue

        kept_texts.append(raw)
        no_speech_probs.append(nsp)

    text = " ".join(kept_texts).strip()
    if not text:
        return "", saw_any_text

    if suppress_enabled:
        # Drop pure punctuation/symbol-only transcripts, but preserve all Unicode scripts (CJK, Cyrillic, etc.)
        if not any(ch.isalnum() for ch in text):
            return "", True

        norm = _normalize_phrase(text)
        mean_nsp = sum(no_speech_probs) / len(no_speech_probs) if no_speech_probs else 0.0
        audio_rms = float(audio_stats.get("rms", 0.0))
        max_frame_rms = float(audio_stats.get("max_frame_rms", audio_rms))
        is_low_energy = (audio_rms < rms_ceiling and max_frame_rms < rms_ceiling * 1.5)

        if norm in HALLUCINATION_PHRASES and (is_low_energy or mean_nsp >= 0.5):
            return "", True
        if norm.startswith("subtitles by ") and (is_low_energy or mean_nsp >= 0.35):
            return "", True

    return text, False


def format_transcript(text: str, config: dict[str, Any]) -> str:
    if text and not config.get("capitalize_first", False):
        text = text[0].lower() + text[1:]
    if text and config.get("strip_trailing_period", False) and text.endswith("."):
        text = text[:-1]
    return text


def load_whisper_model(model_name: str, device: str, compute_type: str):
    from faster_whisper import WhisperModel

    try:
        return WhisperModel(model_name, device=device, compute_type=compute_type, local_files_only=True)
    except Exception:
        return WhisperModel(model_name, device=device, compute_type=compute_type, local_files_only=False)


def transcribe_audio_file(
    audio_path: Path,
    config: dict[str, Any],
) -> tuple[str, float, dict[str, Any]]:
    t0 = time.time()
    audio_array = load_audio_16k_mono(audio_path)
    is_silent, audio_stats = is_low_rms_silence(audio_array, config)
    if is_silent:
        audio_stats["suppressed_reason"] = "low_rms_silence"
        return "", time.time() - t0, audio_stats

    model = load_whisper_model(
        config.get("model_size", "base.en"),
        config.get("device", "cuda"),
        config.get("compute_type", "float16"),
    )
    segments_iter, _ = model.transcribe(
        audio_array,
        beam_size=5,
        language=config.get("language", "en"),
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=400),
    )
    segments = list(segments_iter)
    text, was_suppressed = filter_hallucination(segments, audio_stats, config)
    if was_suppressed and not text:
        audio_stats["suppressed_reason"] = "whisper_hallucination"
        return "", time.time() - t0, audio_stats

    text = format_transcript(text, config)
    audio_stats["suppressed_reason"] = None
    return text, time.time() - t0, audio_stats


def snapshot_clipboard(
    max_bytes: int = 1_048_576,
    timeout: float = 1.5,
) -> Optional[tuple[str, bytes]]:
    """Safely snapshot current Wayland clipboard content with bounded memory read."""
    if max_bytes <= 0 or not shutil.which("wl-paste"):
        return None
    try:
        listed = subprocess.run(
            ["wl-paste", "--list-types"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None

    if listed.returncode != 0:
        return None

    types = [line.strip() for line in listed.stdout.splitlines() if line.strip()]
    if not types:
        return None

    if any(t.lower() in SENSITIVE_CLIPBOARD_MIMES for t in types):
        return None

    chosen_mime: Optional[str] = None
    for preferred in PREFERRED_CLIPBOARD_MIMES:
        if preferred in types:
            chosen_mime = preferred
            break
    if chosen_mime is None:
        return None

    proc: Optional[subprocess.Popen[bytes]] = None
    try:
        proc = subprocess.Popen(
            ["wl-paste", "--no-newline", "--type", chosen_mime],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        assert proc.stdout is not None
        deadline = time.monotonic() + timeout
        chunks: list[bytes] = []
        total = 0
        limit = max_bytes + 1
        fd = proc.stdout.fileno()

        while total < limit:
            rem = deadline - time.monotonic()
            if rem <= 0:
                proc.kill()
                proc.wait(timeout=0.5)
                return None
            ready, _, _ = select.select([fd], [], [], rem)
            if not ready:
                proc.kill()
                proc.wait(timeout=0.5)
                return None
            chunk = os.read(fd, min(65536, limit - total))
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)

        if total > max_bytes:
            proc.kill()
            proc.wait(timeout=0.5)
            return None

        rem = max(0.05, deadline - time.monotonic())
        rc = proc.wait(timeout=rem)
        if rc != 0 or total == 0:
            return None
        return chosen_mime, b"".join(chunks)
    except (OSError, subprocess.SubprocessError, ValueError):
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=0.5)
            except Exception:
                pass
        return None
    finally:
        if proc is not None and proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass


def copy_to_clipboard(text: str, timeout: float = 3.0) -> None:
    """Copy text to Wayland clipboard without leaving inherited pipes open on forked wl-copy."""
    subprocess.run(
        ["wl-copy", "--", text],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        timeout=timeout,
        check=True,
    )


def restore_clipboard(
    snapshot: Optional[tuple[str, bytes]],
    delay_ms: int = 250,
    timeout: float = 3.0,
) -> bool:
    """Restore previously snapshotted Wayland clipboard content after target app consumes paste."""
    if snapshot is None:
        return False
    mime, data = snapshot
    if delay_ms > 0:
        time.sleep(delay_ms / 1000.0)
    try:
        subprocess.run(
            ["wl-copy", "--type", mime],
            input=data,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=timeout,
            check=True,
        )
        return True
    except (OSError, subprocess.SubprocessError) as exc:
        print("Clipboard restore warning:", exc, file=sys.stderr)
        return False


def paste_text() -> bool:
    """Simulate Ctrl+V into the active window; returns True on success, False otherwise."""
    time.sleep(0.08)
    sock = os.environ.get("YDOTOOL_SOCKET", f"/run/user/{os.getuid()}/.ydotool_socket")
    env = dict(os.environ, YDOTOOL_SOCKET=sock)
    try:
        res = subprocess.run(
            ["ydotool", "key", "-d", "15", "29:1", "47:1", "47:0", "29:0"],
            capture_output=True,
            text=True,
            env=env,
            timeout=3.0,
        )
        if res.returncode == 0:
            return True
        print("ydotool error:", res.stderr)
    except Exception as e:
        print("ydotool paste exception:", e)

    # Fallback to evdev /dev/uinput if ydotool is unavailable
    try:
        import evdev
        from evdev import ecodes

        cap = {ecodes.EV_KEY: [ecodes.KEY_LEFTCTRL, ecodes.KEY_V]}
        ui = evdev.UInput(cap, name="DictatePasteHelper")
        time.sleep(0.05)
        ui.write(ecodes.EV_KEY, ecodes.KEY_LEFTCTRL, 1)
        ui.write(ecodes.EV_KEY, ecodes.KEY_V, 1)
        ui.syn()
        time.sleep(0.05)
        ui.write(ecodes.EV_KEY, ecodes.KEY_V, 0)
        ui.write(ecodes.EV_KEY, ecodes.KEY_LEFTCTRL, 0)
        ui.syn()
        ui.close()
        return True
    except Exception as e:
        print("uinput paste error:", e)
        return False


def stop_and_transcribe() -> None:
    pid = None
    if PID_FILE.exists():
        try:
            pid = int(PID_FILE.read_text(encoding="utf-8").strip())
        except ValueError:
            pass
        PID_FILE.unlink(missing_ok=True)

    if pid:
        try:
            os.kill(pid, signal.SIGINT)
            still_alive = False
            for _ in range(20):
                time.sleep(0.05)
                try:
                    os.kill(pid, 0)
                    still_alive = True
                except OSError:
                    still_alive = False
                    break
            if still_alive:
                try:
                    os.kill(pid, signal.SIGTERM)
                    for _ in range(10):
                        time.sleep(0.05)
                        try:
                            os.kill(pid, 0)
                        except OSError:
                            break
                except OSError:
                    pass
        except OSError:
            pass

    if not AUDIO_FILE.exists() or AUDIO_FILE.stat().st_size < 3000:
        AUDIO_FILE.unlink(missing_ok=True)
        notify("Dictation Stopped", "No audio recorded.", icon="dialog-warning", expire_ms=1500)
        print("No audio recorded.")
        return

    notify("⏳ Transcribing...", "Processing speech on GPU...", icon="emblem-synchronizing", expire_ms=1500)
    config = load_config()

    try:
        text, duration, audio_stats = transcribe_audio_file(AUDIO_FILE, config)
    except ImportError:
        notify("Dictation Error", "faster-whisper not found in environment.", icon="dialog-error")
        AUDIO_FILE.unlink(missing_ok=True)
        return
    except Exception as e:
        print("Transcription error:", e)
        notify("Transcription Error", str(e), icon="dialog-error")
        AUDIO_FILE.unlink(missing_ok=True)
        return

    AUDIO_FILE.unlink(missing_ok=True)

    if not text:
        reason = audio_stats.get("suppressed_reason")
        if reason == "low_rms_silence":
            msg = f"Silence suppressed (RMS={audio_stats.get('rms', 0):.4f})."
        elif reason == "whisper_hallucination":
            msg = "Filtered low-energy Whisper hallucination."
        else:
            msg = "No speech detected."
        notify("Dictation", msg, icon="dialog-information", expire_ms=1500)
        print(msg)
        return

    print(f"Transcribed ({duration:.2f}s): {text}")

    prev_clipboard = None
    restore_enabled = _cfg_bool(config, "restore_clipboard", True)
    if restore_enabled:
        prev_clipboard = snapshot_clipboard(
            max_bytes=_cfg_int(
                config,
                "max_clipboard_restore_bytes",
                int(DEFAULT_CONFIG["max_clipboard_restore_bytes"]),
                0,
                100_000_000,
            )
        )

    try:
        copy_to_clipboard(text)
    except Exception as e:
        print("Clipboard copy error:", e)
        notify("Clipboard Error", str(e), icon="dialog-error")
        return

    pasted = paste_text()
    if pasted and prev_clipboard is not None and restore_enabled:
        restore_clipboard(
            prev_clipboard,
            delay_ms=_cfg_int(
                config,
                "clipboard_restore_delay_ms",
                int(DEFAULT_CONFIG["clipboard_restore_delay_ms"]),
                0,
                10000,
            ),
        )

    play_sound("complete")
    preview = text if len(text) <= 50 else text[:47] + "..."
    if pasted:
        notify("✅ Dictation Inserted", preview, icon="dialog-ok", expire_ms=2000)
    else:
        notify("📋 Dictation Copied", f"Paste manually (Ctrl+V): {preview}", icon="dialog-information", expire_ms=2500)


def cancel_recording() -> None:
    if PID_FILE.exists():
        try:
            pid = int(PID_FILE.read_text(encoding="utf-8").strip())
            os.kill(pid, signal.SIGINT)
        except (ValueError, OSError):
            pass
        PID_FILE.unlink(missing_ok=True)
    AUDIO_FILE.unlink(missing_ok=True)
    notify("Dictation Cancelled", icon="process-stop", expire_ms=1500)
    print("Dictation cancelled.")


def toggle() -> None:
    if is_recording_alive():
        stop_and_transcribe()
    else:
        start_recording()


def collect_doctor_report() -> dict[str, Any]:
    """Run read-only environment, binary, Python package, and configuration diagnostics."""
    checks: list[dict[str, Any]] = []

    def add_check(name: str, status: str, required: bool, detail: str, hint: str = "") -> None:
        checks.append(
            {
                "name": name,
                "status": status,  # "OK", "WARN", "FAIL"
                "required": required,
                "detail": detail,
                "hint": hint,
            }
        )

    # 1. Wayland session check
    wayland_display = os.environ.get("WAYLAND_DISPLAY", "")
    session_type = os.environ.get("XDG_SESSION_TYPE", "")
    if wayland_display:
        add_check("wayland_session", "OK", False, f"WAYLAND_DISPLAY={wayland_display} (type={session_type or 'unknown'})")
    else:
        add_check(
            "wayland_session",
            "WARN",
            False,
            f"WAYLAND_DISPLAY unset (XDG_SESSION_TYPE={session_type or 'unset'})",
            "Run inside an active Wayland desktop session for live clipboard/paste.",
        )

    # 2. CLI tools
    tool_specs = [
        ("pw-record", True, "PipeWire audio capture", "Install pipewire-utils / pipewire"),
        ("wl-copy", True, "Wayland clipboard writer", "Install wl-clipboard"),
        ("wl-paste", False, "Wayland clipboard snapshot/restore", "Install wl-clipboard for safe clipboard restoration"),
        ("ydotool", False, "Wayland Ctrl+V auto-paste", "Install ydotool and start ydotoold (or grant /dev/uinput for evdev)"),
        ("pw-play", False, "Audio cue feedback", "Install pipewire-utils for start/finish sounds"),
        ("notify-send", False, "Desktop toast notifications", "Install libnotify for desktop notifications"),
    ]
    for bin_name, required, desc, hint in tool_specs:
        found = shutil.which(bin_name)
        if found:
            add_check(f"bin:{bin_name}", "OK", required, f"{found} ({desc})")
        else:
            add_check(
                f"bin:{bin_name}",
                "FAIL" if required else "WARN",
                required,
                f"missing ({desc})",
                hint,
            )

    # 3. Paste backend readiness (ydotool socket OR /dev/uinput + evdev)
    sock = Path(os.environ.get("YDOTOOL_SOCKET", f"/run/user/{os.getuid()}/.ydotool_socket"))
    has_ydotool_sock = sock.exists()
    has_uinput = os.access("/dev/uinput", os.W_OK) and importlib.util.find_spec("evdev") is not None
    if has_ydotool_sock:
        add_check("paste_backend", "OK", False, f"ydotool socket ready at {sock}")
    elif has_uinput:
        add_check("paste_backend", "OK", False, "evdev /dev/uinput fallback writable")
    else:
        add_check(
            "paste_backend",
            "WARN",
            False,
            f"Neither ydotool socket ({sock}) nor writable /dev/uinput+evdev detected",
            "Start ydotoold or grant user access to /dev/uinput; dictation will still copy to clipboard.",
        )

    # 4. Python packages
    dictate_env_py = Path(os.environ.get("DICTATE_ENV", str(Path.home() / ".local/share/dictate-env"))) / "bin/python3"
    venv_hint = f"Run via dictate-toggle or {dictate_env_py}" if dictate_env_py.exists() else "Install into your Python venv"
    pkg_specs = [
        ("numpy", True, "PCM float32 audio decoding & RMS gate"),
        ("faster_whisper", True, "Whisper CTranslate2 speech recognition"),
        ("ctranslate2", False, "GPU/CPU inference backend"),
        ("av", False, "PyAV fallback decoder for non-16kHz containers"),
        ("evdev", False, "Optional uinput paste fallback"),
    ]
    for pkg, required, desc in pkg_specs:
        spec = importlib.util.find_spec(pkg)
        if spec is not None:
            add_check(f"py:{pkg}", "OK", required, f"available ({desc})")
        else:
            add_check(
                f"py:{pkg}",
                "FAIL" if required else "WARN",
                required,
                f"not installed in {sys.executable} ({desc})",
                venv_hint,
            )

    # 5. Config validation
    cfg_path = get_config_file()
    effective_config = dict(DEFAULT_CONFIG)
    if cfg_path.exists():
        try:
            raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            cfg_errors = validate_config_dict(raw_cfg)
            if cfg_errors:
                add_check(
                    "config",
                    "FAIL",
                    True,
                    f"Invalid config values in {cfg_path}: {'; '.join(cfg_errors)}",
                    "Fix field types/ranges in config.json (see config.example.json).",
                )
            else:
                effective_config.update(raw_cfg)
                add_check("config", "OK", True, f"Loaded valid config from {cfg_path}")
        except json.JSONDecodeError as exc:
            add_check("config", "FAIL", True, f"Invalid JSON in {cfg_path}: {exc}", "Fix syntax error in config.json.")
    else:
        add_check("config", "OK", False, f"Using built-in defaults ({cfg_path} not present)")

    # 6. Runtime PID state (strictly read-only)
    if PID_FILE.exists():
        try:
            pid = int(PID_FILE.read_text(encoding="utf-8").strip())
            os.kill(pid, 0)
            add_check("runtime_pid", "OK", False, f"Active recording PID {pid} ({PID_FILE})")
        except (ValueError, OSError):
            add_check("runtime_pid", "WARN", False, f"Stale PID file detected at {PID_FILE}", "Run 'dictate-toggle cancel' to clean up.")
    else:
        add_check("runtime_pid", "OK", False, f"Idle (no active PID file at {PID_FILE})")

    ok = all(c["status"] != "FAIL" for c in checks)
    return {
        "version": VERSION,
        "python": sys.executable,
        "python_version": sys.version.split()[0],
        "ok": ok,
        "checks": checks,
        "config": effective_config,
    }


def run_doctor(as_json: bool = False) -> int:
    report = collect_doctor_report()
    if as_json:
        print(json.dumps(report, indent=2))
    else:
        print(f"wayland-whisper-dictate v{report['version']} doctor (Python {report['python_version']}: {report['python']})")
        for c in report["checks"]:
            tag = f"[{c['status']}]"
            print(f"  {tag:6s} {c['name']}: {c['detail']}")
            if c["hint"] and c["status"] != "OK":
                print(f"         hint: {c['hint']}")
        summary = "PASS" if report["ok"] else "FAIL (missing required dependencies or invalid config)"
        print(f"Overall: {summary}")
    return 0 if report["ok"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Wayland Whisper Dictate engine")
    parser.add_argument("--version", "-V", action="version", version=f"wayland-whisper-dictate v{VERSION}")
    parser.add_argument(
        "action",
        nargs="?",
        default="toggle",
        choices=["toggle", "start", "stop", "cancel"],
        help="Dictation action (default: toggle)",
    )
    parser.add_argument(
        "--doctor",
        action="store_true",
        help="Run read-only dependency, Wayland session, and config diagnostics",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON for --doctor or --transcribe-file",
    )
    parser.add_argument(
        "--transcribe-file",
        type=Path,
        help="Dry-run: decode and transcribe a WAV file without clipboard/paste side effects",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.doctor:
        return run_doctor(as_json=args.json)

    if args.transcribe_file is not None:
        config = load_config()
        try:
            text, duration, stats = transcribe_audio_file(args.transcribe_file, config)
        except (FileNotFoundError, OSError, ImportError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        if args.json:
            print(
                json.dumps(
                    {
                        "version": VERSION,
                        "file": str(args.transcribe_file),
                        "text": text,
                        "duration_seconds": round(duration, 4),
                        "suppressed": stats.get("suppressed_reason") is not None,
                        "audio_stats": stats,
                    },
                    indent=2,
                )
            )
        else:
            print(f"Transcribed ({duration:.2f}s): {text}")
        return 0

    if args.action == "start":
        start_recording()
    elif args.action == "stop":
        stop_and_transcribe()
    elif args.action == "cancel":
        cancel_recording()
    else:
        toggle()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
