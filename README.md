# Wayland Whisper Dictate (`wayland-whisper-dictate`)

Local, offline GPU voice dictation for Linux Wayland. Captures 16 kHz mono audio via `pw-record`, decodes PCM directly to `float32` NumPy arrays (immune to PyAV 19+ `metadata_errors` incompatibilities), gates out low-RMS silence & Whisper hallucinations, transcribes on GPU with `faster-whisper` (`float16` + Silero VAD), pastes via `wl-copy` + `ydotool` (or `evdev` fallback), and safely restores your previous clipboard.

## Features

- **Direct PCM WAV decoding**: Uses Python's stdlib `wave` + `numpy` fast path for 16 kHz mono 16-bit PCM WAV, with a PyAV 19+ compatible fallback (`av.open(path, mode="r")`), avoiding `faster_whisper`'s `metadata_errors` crash.
- **Low-RMS silence & Whisper hallucination suppression**: Pre-transcription windowed RMS gate suppresses quiet room hiss and single-frame hotkey clicks before loading Whisper; post-transcription hallucination filter strips `[BLANK_AUDIO]` tokens, drops high `no_speech_prob` segments, and blocks phantom low-energy boilerplate (`"Thanks for watching!"`, `"Thank you."`) while preserving genuine clear speech.
- **Safe Wayland clipboard restoration**: Snapshots previous clipboard MIME content (`text/plain`, `image/png`) before pasting, skips sensitive password-manager hints (`x-kde-passwordManagerHint`) and oversized payloads (>1 MiB), and restores only when auto-paste succeeds (leaving dictated text in the clipboard if manual `Ctrl+V` is needed).
- **Environment diagnostics (`--doctor`)**: Run `dictate-toggle --doctor [--json]` for a read-only check of Wayland display, `pw-record`, `wl-copy`, `wl-paste`, `ydotool`/uinput, Python ML packages, and `~/.config/dictate/config.json`.
- **Dynamic CUDA library discovery**: `dictate-toggle` resolves `$DICTATE_ENV` (`~/.local/share/dictate-env` by default) and `nvidia/*/lib` wheel directories dynamically across Python versions.

## Install

```bash
install -Dm755 dictate-engine.py dictate-toggle ~/.local/bin/
mkdir -p ~/.config/dictate
cp -n config.example.json ~/.config/dictate/config.json
~/.local/bin/dictate-toggle --doctor
```

Bind `~/.local/bin/dictate-toggle` to a GNOME custom keyboard shortcut (e.g. `Launch6`). Ensure `pw-record`, `pw-play`, `wl-copy`, `wl-paste`, `notify-send`, and `ydotoold` are available.

## Testing

```bash
python3 -m unittest discover -s tests -v
```

## License

GPL-3.0-or-later — [labs.yuup.com](https://labs.yuup.com)
