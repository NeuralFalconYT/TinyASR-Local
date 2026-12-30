"""Exercise one-transcription, many-subtitle workflow without a model or audio."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch
from zipfile import ZipFile

import tinyasr_webui as ui
from captions import CaptionFormat
from subtitle_lab import new_session, load_snapshot, format_session


class SubtitleLabTests(TestCase):
    def setUp(self):
        text = "আজ সকালে ঘুম থেকে উঠে দেখি বাইরে খুব বৃষ্টি হচ্ছে"
        words = [dict(word=w, start=i*.35, end=i*.35+.3) for i,w in enumerate(text.split())]
        self.data = dict(source="sample.wav", language="bn", duration=4, text=text, words=words)

    def test_snapshot_roundtrip_and_two_revisions(self):
        with TemporaryDirectory() as folder:
            session = new_session(self.data, folder)
            original = Path(session["snapshot"]).read_bytes()
            default = format_session(session)
            narrow = format_session(session, horizontal_format=CaptionFormat(12,2,1,3),
                                    vertical_format=CaptionFormat(6,1,1,2))
            self.assertNotEqual(default["zip"], narrow["zip"])
            self.assertNotEqual(Path(default["horizontal_sentence"]).read_bytes(),
                                Path(narrow["horizontal_sentence"]).read_bytes())
            self.assertEqual(Path(session["snapshot"]).read_bytes(), original)
            self.assertEqual(load_snapshot(session["snapshot"])["words"], self.data["words"])
            for outputs in (default, narrow):
                with ZipFile(outputs["zip"]) as archive:
                    self.assertIsNone(archive.testzip())
                    self.assertIn(Path(session["snapshot"]).name, archive.namelist())
                    self.assertEqual(archive.read(Path(session["snapshot"]).name), original)
                for key in ("sentence_word_level", "vertical_word_level"):
                    rows = json.loads(Path(outputs[key]).read_bytes())["segments"]
                    self.assertEqual([w for row in rows for w in row["words"]], self.data["words"])

    def test_ui_transcribe_once_then_apply_and_import(self):
        with TemporaryDirectory() as folder:
            def session_for(data):
                return new_session(data, folder)
            with patch.object(ui, "transcribe_native", return_value=self.data) as asr, patch.object(ui, "new_session", side_effect=session_for):
                initial = list(ui.run("", "sample.wav", "Bengali", SimpleNamespace(session_hash="test")))
                self.assertTrue(all(len(row) == 28 for row in initial))
                session = initial[-1][1]
                self.assertTrue(initial[-1][5]["visible"])
                self.assertEqual(initial[-1][2], self.data["text"])
                result1 = ui.apply_formatting(session, *ui.DEFAULT_SETTINGS)
                result2 = ui.apply_formatting(session, 1, 12, 2, 3, 1, 6, 1, 2, False, False)
                self.assertEqual(len(result1), 12)
                self.assertEqual(len(result2), 12)
                self.assertNotEqual(result1[1], result2[1])
                self.assertIn("no ASR", result2[0])
                imported = ui.import_transcript(session["snapshot"])
                self.assertIn("No ASR", imported[0])
                self.assertEqual(imported[1]["native"]["words"], session["native"]["words"])
                asr.assert_called_once()

    def test_bad_snapshot_is_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bad.json"
            path.write_text('{"words":[{"word":"a","start":2,"end":1}]}')
            with self.assertRaises(ValueError):
                load_snapshot(path)


if __name__ == "__main__":
    main()
