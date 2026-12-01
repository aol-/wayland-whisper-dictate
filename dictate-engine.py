#!/usr/bin/env python3
"""Local GPU voice dictation engine for Wayland (PipeWire + faster-whisper + wl-copy + ydotool)."""

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import wave
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

PID_FILE = Path("/tmp/dictate.pid")
AUDIO_FILE = Path("/tmp/dictate_recording.wav")
SOUND_DIR = Path("/usr/share/sounds/freedesktop/stereo")


def get_config_file() -> Path:
    xdg_config = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg_config) if xdg_config else Path.home() / ".config"
    return base / "dictate" / "config.json"


def load_config() -> dict:
    defaults = {
        "model_size": "base.en",
        "device": "cuda",
        "compute_type": "float16",
        "language": "en",
        "capitalize_first": False,
        "strip_trailing_period": False,
    }
    config_file = get_config_file()
    if config_file.exists():
        try:
            with open(config_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                if isinstance(data, dict):
                    defaults.update(data)
        except Exception:
            pass
    return defaults


def play_sound(sound_name: str) -> None:
    sound_path = SOUND_DIR / f"{sound_name}.oga"
    if sound_path.exists():
        subprocess.Popen(
            ["pw-play", str(sound_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def notify(summary: str, body: str = "", icon: str = "microphone", expire_ms: int = 2000) -> None:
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


def load_whisper_model(model_name: str, device: str, compute_type: str):
    from faster_whisper import WhisperModel

    try:
        return WhisperModel(model_name, device=device, compute_type=compute_type, local_files_only=True)
    except Exception:
        return WhisperModel(model_name, device=device, compute_type=compute_type, local_files_only=False)


def transcribe_audio_file(audio_path: Path, config: dict) -> tuple[str, float]:
    t0 = time.time()
    audio_array = load_audio_16k_mono(audio_path)
    if audio_array.size == 0:
        return "", time.time() - t0

    model = load_whisper_model(
        config.get("model_size", "base.en"),
        config.get("device", "cuda"),
        config.get("compute_type", "float16"),
    )
    segments, _ = model.transcribe(
        audio_array,
        beam_size=5,
        language=config.get("language", "en"),
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=400),
    )
    text = " ".join(seg.text.strip() for seg in segments).strip()
    if text and not config.get("capitalize_first", False):
        text = text[0].lower() + text[1:]
    if text and config.get("strip_trailing_period", False) and text.endswith("."):
        text = text[:-1]
    return text, time.time() - t0


def paste_text() -> None:
    time.sleep(0.08)
    sock = os.environ.get("YDOTOOL_SOCKET", f"/run/user/{os.getuid()}/.ydotool_socket")
    env = dict(os.environ, YDOTOOL_SOCKET=sock)
    try:
        res = subprocess.run(
            ["ydotool", "key", "-d", "15", "29:1", "47:1", "47:0", "29:0"],
            capture_output=True,
            text=True,
            env=env,
        )
        if res.returncode == 0:
            return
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
    except Exception as e:
        print("uinput paste error:", e)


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
            for _ in range(20):
                time.sleep(0.05)
                try:
                    os.kill(pid, 0)
                except OSError:
                    break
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
        text, duration = transcribe_audio_file(AUDIO_FILE, config)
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
        notify("Dictation", "No speech detected.", icon="dialog-information", expire_ms=1500)
        print("No speech detected.")
        return

    print(f"Transcribed ({duration:.2f}s): {text}")

    try:
        subprocess.run(["wl-copy", "--", text], check=True)
    except Exception as e:
        print("Clipboard copy error:", e)
        notify("Clipboard Error", str(e), icon="dialog-error")
        return

    paste_text()
    play_sound("complete")
    preview = text if len(text) <= 50 else text[:47] + "..."
    notify("✅ Dictation Inserted", preview, icon="dialog-ok", expire_ms=2000)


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Wayland Whisper Dictate engine")
    parser.add_argument(
        "action",
        nargs="?",
        default="toggle",
        choices=["toggle", "start", "stop", "cancel"],
        help="Dictation action (default: toggle)",
    )
    parser.add_argument(
        "--transcribe-file",
        type=Path,
        help="Dry-run: decode and transcribe a WAV file without clipboard/paste side effects",
    )
    args = parser.parse_args()

    if args.transcribe_file is not None:
        config = load_config()
        text, duration = transcribe_audio_file(args.transcribe_file, config)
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
