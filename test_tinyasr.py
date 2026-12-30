import json
import os
from pathlib import Path
import threading
import unittest
from unittest.mock import patch
from zipfile import ZipFile
import tempfile

if __package__:
    from .language_map import LANGUAGES, resolve, ROOT, AUTO_CODES
    from .captions import srt_time, CaptionFormat, char_count, build_horizontal, build_vertical
    from .tinyasr_asr import generate, transcribe_native, export
else:
    from language_map import LANGUAGES, resolve, ROOT, AUTO_CODES
    from captions import srt_time, CaptionFormat, char_count, build_horizontal, build_vertical
    from tinyasr_asr import generate, transcribe_native, export


class TinyTests(unittest.TestCase):
    def test_languages(self):
        self.assertEqual(len(LANGUAGES), 94)
        self.assertEqual(resolve("Hindi"), ("hi-Deva", "hi-mr-ur.tzf.gz"))
        self.assertEqual(resolve("Hindi + English"), ("hi", "hi-mr-ur.tzf.gz"))
        self.assertEqual(resolve("Chinese")[0], "zh-Hans")
        self.assertEqual(resolve("Marathi")[0], "mr-Deva")
        for language, code in LANGUAGES.items():
            self.assertEqual(resolve(language), resolve(code))
        with self.assertRaises(ValueError):
            resolve("not-a-language")

    def test_auto_candidates(self):
        self.assertIn("hi-Deva", AUTO_CODES)
        self.assertIn("zh-Hans", AUTO_CODES)
        self.assertNotIn("zh-Hant", AUTO_CODES)
        for code in AUTO_CODES:
            self.assertEqual(resolve(code)[0], code)

    def test_auto_selects_pack_and_manual_skips_detector(self):
        module = transcribe_native.__module__
        with patch(module + ".shutil.which", return_value="available"), \
             patch(module + ".detect_language", return_value=("bn", .95)) as detector, \
             patch(module + ".model_manager.ensure", return_value=ROOT / "model") as ensure, \
             patch(module + ".run_worker", return_value=([], 10)):
            result = transcribe_native(ROOT / "languages.json", language="Auto Detect")
            self.assertEqual(result["language"], "bn")
            self.assertEqual(result["language_confidence"], .95)
            self.assertEqual(ensure.call_args.args[0], "bn")
            detector.reset_mock()
            result = transcribe_native(ROOT / "languages.json", language="Hindi")
            detector.assert_not_called()
            self.assertEqual(result["language"], "hi-Deva")

    def test_clean_exports(self):
        words = [dict(word=s, start=i*.5, end=i*.5+.32)
                 for i, s in enumerate("Hello this is a timed test clip.".split())]
        native = dict(words=words, text=" ".join(w["word"] for w in words),
                      language="en", response=[])
        with tempfile.TemporaryDirectory() as folder:
            files = export(native, folder, "example", max_words=2)
            with ZipFile(files["zip"]) as archive:
                self.assertIsNone(archive.testzip())
                self.assertEqual(set(archive.namelist()), {
                    "example_horizontal_sentence.srt", "example_vertical_sentence.srt",
                    "example_word_level.srt", "example_sentence_word_level.json",
                    "example_vertical_word_level.json",
                    "example_transcript.txt",
                })
            payload = json.loads(Path(files["sentence_word_level"]).read_bytes())
            self.assertNotIn("schema_version", payload)
            self.assertEqual([w for r in payload["segments"] for w in r["words"]], words)
            self.assertEqual(set(payload["segments"][0]["words"][0]), {"word", "start", "end"})
            self.assertEqual(payload["segments"][0]["start"], 0)
            self.assertEqual(payload["segments"][-1]["words"][-1]["end"], words[-1]["end"])
            horizontal = Path(files["horizontal_sentence"]).read_text(encoding="utf-8-sig")
            times = [block.splitlines()[1] for block in horizontal.strip().split("\n\n")]
            self.assertEqual(times, [f'{srt_time(row["start"])} --> {srt_time(row["end"])}'
                                     for row in payload["segments"]])
            cues = Path(files["vertical_sentence"]).read_text(encoding="utf-8-sig")
            self.assertTrue(all(len(x.splitlines()[2].split()) <= 2
                                for x in cues.strip().split("\n\n")))
            vertical = json.loads(Path(files["vertical_word_level"]).read_bytes())
            self.assertEqual([w for r in vertical["segments"] for w in r["words"]], words)
            expected = [f'{srt_time(r["start"])} --> {srt_time(r["end"])}' for r in vertical["segments"]]
            self.assertEqual([b.splitlines()[1] for b in cues.strip().split("\n\n")], expected)
            self.assertEqual(["\n".join(b.splitlines()[2:]) for b in cues.strip().split("\n\n")],
                             [r["text"] for r in vertical["segments"]])

    def test_multilingual_one_line_and_two_line(self):
        text = "আজ সকালে ঘুম থেকে উঠে দেখি বাইরে খুব বৃষ্টি হচ্ছে আমি এক কাপ গরম চা বানিয়ে জানালার পাশে বসে পড়লাম"
        words = [dict(word=w, start=i*.3, end=i*.3+.2) for i,w in enumerate(text.split())]
        self.assertLess(char_count("বৃষ্টি"), len("বৃষ্টি"))
        for lines in (1,2):
            fmt = CaptionFormat(max_chars=18, max_words=4, max_lines=lines, max_duration=3)
            for build in (build_horizontal, build_vertical):
                cues = build(words, include_words=True, fmt=fmt)
                self.assertEqual([w for cue in cues for w in cue[3]], words)
                for start,end,text,group in cues:
                    self.assertLessEqual(end-start,3.000001)
                    self.assertLessEqual(len(text.splitlines()), lines)
                    if lines == 1:
                        self.assertNotIn("\n", text)
                    for line in text.splitlines():
                        self.assertLessEqual(char_count(line),18)
                        self.assertLessEqual(len(line.split()),4)
        wide = [dict(word=w,start=i*.3,end=i*.3+.2) for i,w in enumerate("one two three four".split())]
        cues = build_horizontal(wide, fmt=CaptionFormat(max_chars=30,max_words=2,max_lines=2,max_duration=7))
        self.assertEqual(len(cues),1)
        self.assertIn("\n",cues[0][2])
        for sample in ("आज सुबह बाहर बारिश हो रही है", "你好 世界 今天 天气 很好", "This is a short example of subtitles"):
            tokens=[dict(word=w,start=i*.3,end=i*.3+.2) for i,w in enumerate(sample.split())]
            for build in (build_horizontal, build_vertical):
                output=build(tokens,include_words=True,fmt=CaptionFormat(12,2,1,3))
                self.assertEqual([w for cue in output for w in cue[3]],tokens)
                self.assertTrue(all("\n" not in cue[2] for cue in output))

    def test_long_native_token_is_not_cut(self):
        word = dict(word="internationalization", start=0,end=.5)
        fmt=CaptionFormat(5,1,1,1)
        for build in (build_horizontal,build_vertical):
            cue=build([word],include_words=True,fmt=fmt)[0]
            self.assertEqual(cue[3],[word])
            self.assertEqual(cue[2].casefold(),word["word"])

    def test_cancel_before_load(self):
        stop = threading.Event()
        stop.set()
        with self.assertRaises(InterruptedError):
            transcribe_native(ROOT/"languages.json", stop=stop)

    @unittest.skipUnless(os.environ.get("TINYASR_TEST_MEDIA"), "Set TINYASR_TEST_MEDIA for real audio")
    def test_real_media(self):
        with tempfile.TemporaryDirectory() as folder:
            files, data = generate(os.environ["TINYASR_TEST_MEDIA"], folder,
                                   language=os.environ.get("TINYASR_TEST_LANGUAGE", "Auto Detect"))
            self.assertTrue(data["words"])
            self.assertTrue(Path(files["zip"]).is_file())


if __name__ == "__main__":
    unittest.main()

