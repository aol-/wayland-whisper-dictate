#!/usr/bin/env python3
"""Unit tests for wayland-whisper-dictate (v1.3.0) with mocked audio/VAD/transcriber pipeline."""

import importlib.util
import io
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import types
import unittest
import wave
from pathlib import Path
from unittest import mock

REPO_DIR = Path(__file__).resolve().parent.parent
ENGINE_PATH = REPO_DIR / "dictate-engine.py"


def load_engine_module():
    spec = importlib.util.spec_from_file_location("dictate_engine", ENGINE_PATH)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


engine = load_engine_module()


def write_pcm16_wav(path: Path, samples_float: list[float], sample_rate: int = 16000) -> None:
    ints = [max(-32768, min(32767, int(round(s * 32767.0)))) for s in samples_float]
    raw = struct.pack(f"<{len(ints)}h", *ints)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(raw)


def make_sine(duration_sec: float, amp: float, freq_hz: float = 440.0, sr: int = 16000) -> list[float]:
    n = int(round(duration_sec * sr))
    return [amp * math.sin(2.0 * math.pi * freq_hz * i / sr) for i in range(n)]


class FakeSegment:
    def __init__(self, text: str, no_speech_prob: float = 0.05, avg_logprob: float = -0.2):
        self.text = text
        self.no_speech_prob = no_speech_prob
        self.avg_logprob = avg_logprob


class TestConfigAndAudioGate(unittest.TestCase):
    def test_load_config_defaults_and_override(self):
        with tempfile.TemporaryDirectory(prefix="dictate_cfg_") as td:
            cfg_dir = Path(td) / "dictate"
            cfg_dir.mkdir(parents=True)
            (cfg_dir / "config.json").write_text(
                json.dumps({"model_size": "small.en", "min_rms_threshold": 0.01, "restore_clipboard": False}),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": td}):
                cfg = engine.load_config()
            self.assertEqual(cfg["model_size"], "small.en")
            self.assertEqual(cfg["min_rms_threshold"], 0.01)
            self.assertFalse(cfg["restore_clipboard"])
            self.assertTrue(cfg["suppress_hallucinations"])

    def test_load_config_malformed_json_falls_back_cleanly(self):
        with tempfile.TemporaryDirectory(prefix="dictate_badcfg_") as td:
            cfg_dir = Path(td) / "dictate"
            cfg_dir.mkdir(parents=True)
            (cfg_dir / "config.json").write_text("{not valid json", encoding="utf-8")
            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": td}):
                cfg = engine.load_config()
            self.assertEqual(cfg["model_size"], "base.en")

    def test_low_rms_silence_suppresses_quiet_hiss_and_single_keyclick(self):
        cfg = dict(engine.DEFAULT_CONFIG)

        # Pure digital silence (0.5s)
        silent, stats = engine.is_low_rms_silence([0.0] * 8000, cfg)
        self.assertTrue(silent)
        self.assertEqual(stats["rms"], 0.0)

        # Quiet mic floor below threshold (amp=0.002 -> rms ~ 0.0014 < 0.005)
        hiss = make_sine(0.5, amp=0.002)
        silent_hiss, _ = engine.is_low_rms_silence(hiss, cfg)
        self.assertTrue(silent_hiss)

        # Single 10ms hotkey click (160 samples at 0.35) inside 1.0s silence -> only 1 active frame (<2)
        click = [0.0] * 16000
        for i in range(160):
            click[i] = 0.35
        silent_click, click_stats = engine.is_low_rms_silence(click, cfg)
        self.assertTrue(silent_click)
        self.assertEqual(click_stats["active_frames"], 1)

    def test_low_rms_silence_allows_real_speech_and_brief_word_in_silence(self):
        cfg = dict(engine.DEFAULT_CONFIG)

        # Normal clear speech (0.5s at amp 0.08 -> rms ~ 0.056)
        speech = make_sine(0.5, amp=0.08)
        silent, stats = engine.is_low_rms_silence(speech, cfg)
        self.assertFalse(silent)
        self.assertGreater(stats["active_frames"], 2)

        # Brief 300ms spoken word ("yes") inside 2.0s recording
        brief = [0.0] * 12000 + make_sine(0.3, amp=0.05) + [0.0] * 15200
        silent_brief, brief_stats = engine.is_low_rms_silence(brief, cfg)
        self.assertFalse(silent_brief)
        self.assertGreaterEqual(brief_stats["active_frames"], 2)


class TestHallucinationAndTranscribePipeline(unittest.TestCase):
    def test_filter_hallucination_suppresses_low_energy_phantom_preserves_clear_speech(self):
        cfg = dict(engine.DEFAULT_CONFIG)
        low_stats = {"rms": 0.008, "max_frame_rms": 0.01}
        clear_stats = {"rms": 0.08, "max_frame_rms": 0.11}

        # Low-RMS "Thank you." -> suppressed
        txt, suppressed = engine.filter_hallucination([FakeSegment("Thank you.", no_speech_prob=0.2)], low_stats, cfg)
        self.assertEqual(txt, "")
        self.assertTrue(suppressed)

        # Genuine clear spoken "Thank you." -> PRESERVED!
        txt_clear, sup_clear = engine.filter_hallucination(
            [FakeSegment("Thank you.", no_speech_prob=0.05)], clear_stats, cfg
        )
        self.assertEqual(txt_clear, "Thank you.")
        self.assertFalse(sup_clear)

        # Non-Latin / Unicode scripts (Japanese, Cyrillic) MUST be preserved!
        txt_jp, sup_jp = engine.filter_hallucination(
            [FakeSegment("こんにちは世界", no_speech_prob=0.05)], clear_stats, cfg
        )
        self.assertEqual(txt_jp, "こんにちは世界")
        self.assertFalse(sup_jp)

        txt_ru, sup_ru = engine.filter_hallucination(
            [FakeSegment("Привет мир", no_speech_prob=0.05)], clear_stats, cfg
        )
        self.assertEqual(txt_ru, "Привет мир")
        self.assertFalse(sup_ru)

        # Punctuation-only noise is still filtered
        txt_punct, sup_punct = engine.filter_hallucination(
            [FakeSegment("... --- !!!", no_speech_prob=0.1)], clear_stats, cfg
        )
        self.assertEqual(txt_punct, "")
        self.assertTrue(sup_punct)

        # Bracketed non-speech marker -> always stripped
        txt_blank, sup_blank = engine.filter_hallucination(
            [FakeSegment("[BLANK_AUDIO]", no_speech_prob=0.1)], clear_stats, cfg
        )
        self.assertEqual(txt_blank, "")
        self.assertTrue(sup_blank)

        # High no_speech_prob segment dropped while keeping real segment
        txt_mix, _ = engine.filter_hallucination(
            [
                FakeSegment("Thanks for watching!", no_speech_prob=0.92, avg_logprob=-1.4),
                FakeSegment("Deploy the release.", no_speech_prob=0.08, avg_logprob=-0.2),
            ],
            clear_stats,
            cfg,
        )
        self.assertEqual(txt_mix, "Deploy the release.")

    def test_transcribe_pipeline_short_circuits_before_model_on_silence(self):
        cfg = dict(engine.DEFAULT_CONFIG)
        with tempfile.TemporaryDirectory(prefix="dictate_tx_") as td:
            wav_path = Path(td) / "silent.wav"
            write_pcm16_wav(wav_path, [0.0] * 8000)

            with mock.patch.object(engine, "load_audio_16k_mono", return_value=[0.0] * 8000), \
                 mock.patch.object(engine, "load_whisper_model") as mock_load_model:
                text, _dur, stats = engine.transcribe_audio_file(wav_path, cfg)

            self.assertEqual(text, "")
            self.assertEqual(stats["suppressed_reason"], "low_rms_silence")
            mock_load_model.assert_not_called()

    def test_transcribe_pipeline_invokes_vad_and_formats_text(self):
        cfg = dict(engine.DEFAULT_CONFIG, capitalize_first=False, strip_trailing_period=True)
        speech_samples = make_sine(0.5, amp=0.1)

        fake_model = mock.MagicMock()
        fake_model.transcribe.return_value = ([FakeSegment("Hello Wayland world.")], object())

        with tempfile.TemporaryDirectory(prefix="dictate_tx2_") as td:
            wav_path = Path(td) / "speech.wav"
            write_pcm16_wav(wav_path, speech_samples)

            with mock.patch.object(engine, "load_audio_16k_mono", return_value=speech_samples), \
                 mock.patch.object(engine, "load_whisper_model", return_value=fake_model):
                text, _dur, stats = engine.transcribe_audio_file(wav_path, cfg)

        self.assertEqual(text, "hello Wayland world")
        self.assertIsNone(stats["suppressed_reason"])
        _, kwargs = fake_model.transcribe.call_args
        self.assertTrue(kwargs["vad_filter"])
        self.assertEqual(kwargs["vad_parameters"], {"min_silence_duration_ms": 400})

    def test_load_audio_16k_mono_pcm_fast_path(self):
        """Test real PCM WAV decoding (uses real numpy when present, otherwise validates via lightweight mock)."""
        with tempfile.TemporaryDirectory(prefix="dictate_wav_") as td:
            wav_path = Path(td) / "tone.wav"
            samples = make_sine(0.25, amp=0.25)
            write_pcm16_wav(wav_path, samples)

            if importlib.util.find_spec("numpy") is not None:
                arr = engine.load_audio_16k_mono(wav_path)
                self.assertEqual(len(arr), len(samples))
                stats = engine.compute_audio_stats(arr)
                self.assertGreater(stats["rms"], 0.15)
            else:
                # Lightweight fake numpy to exercise the exact wave.open fast path under bare system python3
                class FakeArr(list):
                    def astype(self, _dtype):
                        return self

                    def __truediv__(self, denom):
                        return FakeArr([x / denom for x in self])

                fake_np = types.ModuleType("numpy")
                fake_np.int16 = "int16"
                fake_np.float32 = "float32"
                fake_np.frombuffer = lambda raw, dtype=None: FakeArr(
                    struct.unpack(f"<{len(raw)//2}h", raw)
                )
                with mock.patch.dict(sys.modules, {"numpy": fake_np}):
                    arr = engine.load_audio_16k_mono(wav_path)
                self.assertEqual(len(arr), len(samples))
                stats = engine.compute_audio_stats(arr)
                self.assertGreater(stats["rms"], 0.15)


class TestClipboardRestorationAndStopFlow(unittest.TestCase):
    def test_snapshot_skips_sensitive_and_oversized_clipboards(self):
        # Sensitive password manager hint must be skipped (case-insensitive!)
        with mock.patch.object(engine.shutil, "which", return_value="/usr/bin/wl-paste"), \
             mock.patch.object(
                 engine.subprocess,
                 "run",
                 return_value=subprocess.CompletedProcess(
                     args=[], returncode=0, stdout="text/plain\nX-KDE-PasswordManagerHint\n", stderr=""
                 ),
             ):
            self.assertIsNone(engine.snapshot_clipboard())

        # Oversized payload (>max_bytes) must be terminated and skipped via bounded pipe read
        r_fd, w_fd = os.pipe()
        os.write(w_fd, b"x" * 2048)
        os.close(w_fd)
        fake_proc = mock.MagicMock()
        fake_proc.stdout = os.fdopen(r_fd, "rb")
        fake_proc.poll.return_value = None
        fake_proc.wait.return_value = 0

        with mock.patch.object(engine.shutil, "which", return_value="/usr/bin/wl-paste"), \
             mock.patch.object(
                 engine.subprocess,
                 "run",
                 return_value=subprocess.CompletedProcess(
                     args=[], returncode=0, stdout="text/plain;charset=utf-8\n", stderr=""
                 ),
             ), \
             mock.patch.object(engine.subprocess, "Popen", return_value=fake_proc):
            self.assertIsNone(engine.snapshot_clipboard(max_bytes=1024))
            fake_proc.kill.assert_called_once()

        # Valid bounded payload succeeds and returns exact mime + bytes
        r_fd2, w_fd2 = os.pipe()
        os.write(w_fd2, b"hello clip")
        os.close(w_fd2)
        fake_proc2 = mock.MagicMock()
        fake_proc2.stdout = os.fdopen(r_fd2, "rb")
        fake_proc2.poll.return_value = 0
        fake_proc2.wait.return_value = 0

        with mock.patch.object(engine.shutil, "which", return_value="/usr/bin/wl-paste"), \
             mock.patch.object(
                 engine.subprocess,
                 "run",
                 return_value=subprocess.CompletedProcess(
                     args=[], returncode=0, stdout="text/plain;charset=utf-8\n", stderr=""
                 ),
             ), \
             mock.patch.object(engine.subprocess, "Popen", return_value=fake_proc2):
            snap = engine.snapshot_clipboard(max_bytes=1024)
            self.assertEqual(snap, ("text/plain;charset=utf-8", b"hello clip"))

    def test_stop_and_transcribe_restores_clipboard_only_when_paste_succeeds(self):
        with tempfile.TemporaryDirectory(prefix="dictate_stop_") as td:
            tmp = Path(td)
            pid_file = tmp / "dictate.pid"
            audio_file = tmp / "rec.wav"
            audio_file.write_bytes(b"\x00" * 5000)

            events = []

            def fake_copy(txt):
                events.append(("copy", txt))

            def fake_paste_ok():
                events.append(("paste", True))
                return True

            def fake_restore(snap, delay_ms=250):
                events.append(("restore", snap))
                return True

            with mock.patch.object(engine, "PID_FILE", pid_file), \
                 mock.patch.object(engine, "AUDIO_FILE", audio_file), \
                 mock.patch.object(engine, "load_config", return_value=dict(engine.DEFAULT_CONFIG, restore_clipboard=True)), \
                 mock.patch.object(engine, "transcribe_audio_file", return_value=("dictated hello", 0.25, {"rms": 0.08, "suppressed_reason": None})), \
                 mock.patch.object(engine, "snapshot_clipboard", return_value=("text/plain;charset=utf-8", b"original clip")), \
                 mock.patch.object(engine, "copy_to_clipboard", side_effect=fake_copy), \
                 mock.patch.object(engine, "paste_text", side_effect=fake_paste_ok), \
                 mock.patch.object(engine, "restore_clipboard", side_effect=fake_restore), \
                 mock.patch.object(engine, "notify"), \
                 mock.patch.object(engine, "play_sound"):
                engine.stop_and_transcribe()

            self.assertEqual(
                events,
                [
                    ("copy", "dictated hello"),
                    ("paste", True),
                    ("restore", ("text/plain;charset=utf-8", b"original clip")),
                ],
            )
            self.assertFalse(audio_file.exists())

            # Now simulate paste failure -> MUST NOT restore old clipboard so user keeps dictated text!
            audio_file.write_bytes(b"\x00" * 5000)
            with mock.patch.object(engine, "PID_FILE", pid_file), \
                 mock.patch.object(engine, "AUDIO_FILE", audio_file), \
                 mock.patch.object(engine, "load_config", return_value=dict(engine.DEFAULT_CONFIG, restore_clipboard=True)), \
                 mock.patch.object(engine, "transcribe_audio_file", return_value=("keep this", 0.2, {"rms": 0.08, "suppressed_reason": None})), \
                 mock.patch.object(engine, "snapshot_clipboard", return_value=("text/plain", b"old")), \
                 mock.patch.object(engine, "copy_to_clipboard"), \
                 mock.patch.object(engine, "paste_text", return_value=False), \
                 mock.patch.object(engine, "restore_clipboard") as mock_restore, \
                 mock.patch.object(engine, "notify"), \
                 mock.patch.object(engine, "play_sound"):
                engine.stop_and_transcribe()

            mock_restore.assert_not_called()


class TestDoctorAndCLI(unittest.TestCase):
    def test_doctor_reports_pass_when_all_required_deps_present(self):
        with tempfile.TemporaryDirectory(prefix="dictate_doc_") as td:
            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": td, "WAYLAND_DISPLAY": "wayland-0"}), \
                 mock.patch.object(engine, "PID_FILE", Path(td) / "none.pid"), \
                 mock.patch.object(engine.shutil, "which", side_effect=lambda name: f"/usr/bin/{name}"), \
                 mock.patch.object(engine.importlib.util, "find_spec", return_value=object()):
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = engine.run_doctor(as_json=True)
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["version"], "1.3.0")

    def test_doctor_fails_when_required_binary_or_config_broken(self):
        with tempfile.TemporaryDirectory(prefix="dictate_doc_fail_") as td:
            cfg_dir = Path(td) / "dictate"
            cfg_dir.mkdir(parents=True)
            (cfg_dir / "config.json").write_text("{bad json", encoding="utf-8")
            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": td}), \
                 mock.patch.object(engine, "PID_FILE", Path(td) / "none.pid"), \
                 mock.patch.object(engine.shutil, "which", return_value=None), \
                 mock.patch.object(engine.importlib.util, "find_spec", return_value=None):
                report = engine.collect_doctor_report()
            self.assertFalse(report["ok"])
            failed_names = {c["name"] for c in report["checks"] if c["status"] == "FAIL"}
            self.assertIn("bin:pw-record", failed_names)
            self.assertIn("bin:wl-copy", failed_names)
            self.assertIn("py:faster_whisper", failed_names)
            self.assertIn("config", failed_names)

    def test_doctor_rejects_bool_and_out_of_range_config_fields(self):
        with tempfile.TemporaryDirectory(prefix="dictate_doc_bool_") as td:
            cfg_dir = Path(td) / "dictate"
            cfg_dir.mkdir(parents=True)
            (cfg_dir / "config.json").write_text(
                json.dumps(
                    {
                        "min_rms_threshold": True,
                        "min_active_frames": "oops",
                        "clipboard_restore_delay_ms": -5,
                        "max_no_speech_prob": 1.5,
                    }
                ),
                encoding="utf-8",
            )
            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": td}), \
                 mock.patch.object(engine, "PID_FILE", Path(td) / "none.pid"), \
                 mock.patch.object(engine.shutil, "which", side_effect=lambda name: f"/usr/bin/{name}"), \
                 mock.patch.object(engine.importlib.util, "find_spec", return_value=object()):
                report = engine.collect_doctor_report()
                loaded = engine.load_config()
            self.assertFalse(report["ok"])
            cfg_check = next(c for c in report["checks"] if c["name"] == "config")
            self.assertEqual(cfg_check["status"], "FAIL")
            self.assertIn("min_rms_threshold", cfg_check["detail"])
            self.assertIn("min_active_frames", cfg_check["detail"])
            self.assertIn("clipboard_restore_delay_ms", cfg_check["detail"])
            # Runtime load_config must safely fall back to valid defaults
            self.assertEqual(loaded["min_rms_threshold"], engine.DEFAULT_CONFIG["min_rms_threshold"])
            self.assertEqual(loaded["min_active_frames"], engine.DEFAULT_CONFIG["min_active_frames"])

    def test_cli_help_and_version(self):
        h = subprocess.run([sys.executable, str(ENGINE_PATH), "--help"], capture_output=True, text=True, check=True)
        self.assertIn("--doctor", h.stdout)
        v = subprocess.run([sys.executable, str(ENGINE_PATH), "--version"], capture_output=True, text=True, check=True)
        self.assertIn("v1.3.0", v.stdout)


if __name__ == "__main__":
    unittest.main()
