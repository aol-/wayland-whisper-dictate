# Wayland Whisper Dictate (`wayland-whisper-dictate`)

Local, offline GPU voice dictation for Linux Wayland. Captures 16 kHz mono audio via `pw-record`, decodes PCM directly to `float32` NumPy arrays (immune to PyAV 19+ `metadata_errors` incompatibilities), transcribes on GPU with `faster-whisper` (`float16` + Silero VAD), copies via `wl-copy`, and auto-pastes into the focused window with `ydotool` (or `evdev` fallback).

## Features

- **Direct PCM WAV decoding**: Uses Python's stdlib `wave` + `numpy` fast path for 16 kHz mono 16-bit PCM WAV, with a PyAV 19+ compatible fallback (`av.open(path, mode="r")`), avoiding `faster_whisper`'s `metadata_errors` crash.
- **Instant local model loading**: Attempts `local_files_only=True` first so cached Whisper models load immediately without network round-trips.
- **Dynamic CUDA library discovery**: `dictate-toggle` resolves `$DICTATE_ENV` (`~/.local/share/dictate-env` by default) and `nvidia/*/lib` wheel directories dynamically across Python versions.
- **Configurable formatting**: Customize `model_size`, `device`, `compute_type`, `language`, `capitalize_first`, and `strip_trailing_period` in `~/.config/dictate/config.json`.

## Install

```bash
install -Dm755 dictate-engine.py dictate-toggle ~/.local/bin/
mkdir -p ~/.config/dictate
cp -n config.example.json ~/.config/dictate/config.json
```

Bind `~/.local/bin/dictate-toggle` to a GNOME custom keyboard shortcut (e.g. `Launch6`). Ensure `pw-record`, `pw-play`, `wl-copy`, `notify-send`, and `ydotoold` are available.

## License

GPL-3.0-or-later — [labs.yuup.com](https://yuup.com/labs)
