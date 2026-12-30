"""Standalone Gradio audio-only preview and UI smoke tests."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
import wave
from unittest.mock import patch

from tinyasr_webui import build_ui, preview_audio, VIEWS, AI_AGENT_PROMPT


class PreviewTests(unittest.TestCase):
    def test_ui_has_hidden_audio_player(self):
        ui = build_ui()
        audio = [c for c in ui.config['components'] if c['type'] == 'audio']
        self.assertEqual(len(audio), 1)
        self.assertFalse(audio[0]['props']['autoplay'])  # Existing manual-play behavior
        self.assertFalse(audio[0]['props']['visible'])
        self.assertNotIn('Language pack', str(ui.config))
        self.assertEqual(len(VIEWS), 5)
        self.assertIn("Vertical + Word JSON", str(ui.config))
        self.assertIn("Subtitle Lab", str(ui.config))
        self.assertNotIn("Summary", str(ui.config))

    def test_ai_agent_prompt_contains_all_sources(self):
        ui = build_ui()
        header = str(ui.config)
        self.assertIn("Customize with AI", header)
        self.assertIn("Copy AI Prompt", header)
        self.assertIn("ai-agent-dialog", header)
        for source in (
            "https://github.com/NeuralFalconYT/TinyASR-Local",
            "https://github.com/dkaraush/tinyasr",
            "https://huggingface.co/TelegramMessenger/TinyASR",
        ):
            self.assertIn(source, AI_AGENT_PROMPT)
        self.assertIn("What would you like to build", AI_AGENT_PROMPT)

    def test_preview_upload_and_clear(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'sample.wav'
            with wave.open(str(path), 'wb') as f:
                f.setnchannels(1)
                f.setsampwidth(2)
                f.setframerate(16000)
                f.writeframes(b'\0' * 16000)
            result = preview_audio('', str(path))
            self.assertTrue(result['visible'])
            self.assertEqual(result['value'], str(path))
            result = preview_audio(f'"{path}"', None)
            self.assertTrue(result['visible'])
            copy = Path(result['value'])
            try:
                self.assertEqual(copy.read_bytes(), path.read_bytes())
            finally:
                shutil.rmtree(copy.parent, ignore_errors=True)
            self.assertFalse(preview_audio(str(path), str(path))['visible'])
        self.assertFalse(preview_audio('', None)['visible'])

    def test_video_skips_preview(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'video.mp4'
            path.write_bytes(b'placeholder')
            with patch('tinyasr_webui.subprocess.run') as convert:
                self.assertFalse(preview_audio('', str(path))['visible'])
                self.assertFalse(preview_audio(str(path), None)['visible'])
                self.assertFalse(preview_audio('missing.wav', None)['visible'])
                convert.assert_not_called()

    @unittest.skipUnless(shutil.which('ffmpeg'), 'FFmpeg required')
    def test_other_audio_format_preview(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'audio.aiff'
            subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                            'anullsrc=r=16000:cl=mono', '-t', '0.2', '-c:a', 'pcm_s16be', str(path)],
                           check=True)
            data = preview_audio('', str(path))
            self.assertTrue(data['visible'])
            result = Path(data['value'])
            try:
                self.assertEqual(result.suffix, '.mp3')
                self.assertGreater(result.stat().st_size, 0)
            finally:
                shutil.rmtree(result.parent, ignore_errors=True)


if __name__ == '__main__':
    unittest.main()
