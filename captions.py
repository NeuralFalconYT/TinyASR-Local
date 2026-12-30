"""Standalone, configurable caption grouping with native word timings."""
import re
from dataclasses import dataclass
import regex

MIN_DURATION = 1.0
MAX_MERGE_DURATION = 5.5
MIN_GAP = 0.04
TAIL = 0.15
PAUSE_SPLIT = 0.80
MIN_WORDS_SPLIT = 3
SHORT_PAUSE = 0.35
SHORT_MIN_DURATION = 0.30
SHORT_HOLD = 0.12
SHORT_GAP = 0.02
SENTENCE_END = re.compile(r"""[.!?।॥。！？]+[\"'”’)\]]*$""")
SOFT_BREAK = re.compile(r"""[,;:—–…]+[\"'”’)\]]*$""")
ABBREV = {"mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.", "vs.", "no."}
WEAK_END = {"a", "an", "the", "and", "but", "or", "so", "to", "of", "in", "on", "at", "for", "with", "my", "your", "his", "her", "our", "their", "is", "are", "was", "were", "i", "we", "you", "he", "she", "it", "they", "if", "that", "because", "than", "as", "by", "from", "le", "la", "les", "un", "une", "de", "du", "des", "et", "el", "los", "las", "una", "y", "en", "der", "die", "das", "und", "ein", "il", "lo", "di", "che", "e"}
WEAK_START = {"and", "but", "or", "so", "because", "that", "which", "who", "when", "if", "while", "then", "et", "mais", "y", "pero", "und", "aber", "e", "ma"}


def srt_time(seconds: float) -> str:
    ms = max(0, int(round(float(seconds) * 1000)))
    h, r = divmod(ms, 3_600_000)
    m, r = divmod(r, 60_000)
    s, ms = divmod(r, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"

def wtext(ws) -> str:
    return " ".join(" ".join(w["word"].split()) for w in ws)

def is_sentence_end(token: str) -> bool:
    t = token.lower()
    if t in ABBREV or t.endswith("...") or t.endswith("…"):
        return False
    return bool(SENTENCE_END.search(token))

def update_quote_state(state: bool, token: str) -> bool:
    for ch in token:
        if ch == "“":
            state = True
        elif ch == "”":
            state = False
        elif ch == '"':
            state = not state
    return state

@dataclass(frozen=True)
class CaptionFormat:
    """Line limits measured in grapheme clusters, not Unicode code points."""
    max_chars: int = 38
    max_words: int = 8
    max_lines: int = 1
    max_duration: float = 7.0

    def __post_init__(self):
        if self.max_chars < 1 or self.max_words < 1 or self.max_lines not in (1, 2) or self.max_duration <= 0:
            raise ValueError("Invalid subtitle formatting limits")


HORIZONTAL_DEFAULT = CaptionFormat()
VERTICAL_DEFAULT = CaptionFormat(max_chars=22, max_words=3, max_lines=1, max_duration=4.0)
_GRAPHEME = regex.compile(r"\X")


def char_count(text):
    return len(_GRAPHEME.findall(text))


def line_fits(tokens, fmt):
    return len(tokens) <= fmt.max_words and char_count(" ".join(tokens)) <= fmt.max_chars


def break_lines(text: str, fmt=HORIZONTAL_DEFAULT):
    toks = text.split()
    if not toks:
        return [""]
    if line_fits(toks, fmt):
        return [" ".join(toks)]
    if fmt.max_lines == 1 or len(toks) > fmt.max_words * fmt.max_lines:
        return None
    best, best_score = None, None
    for i in range(1, len(toks)):
        left, right = toks[:i], toks[i:]
        if not line_fits(left, fmt) or not line_fits(right, fmt):
            continue
        a, b = " ".join(left), " ".join(right)
        score = abs(char_count(a) - char_count(b))
        if a[-1] in ",;:.?!…—":
            score -= 8
        if toks[i - 1].lower().strip(",.;:") in WEAK_END:
            score += 10
        if toks[i].lower() in WEAK_START:
            score -= 4
        if char_count(a) > char_count(b):
            score += 3
        if best_score is None or score < best_score:
            best, best_score = [a, b], score
    return best


def fits(ws, fmt=HORIZONTAL_DEFAULT):
    if ws[-1]["end"] - ws[0]["start"] > fmt.max_duration:
        return False
    if len(ws) > fmt.max_words * fmt.max_lines:
        return False
    return break_lines(wtext(ws), fmt) is not None


def split_score(ws, i: int, fmt=HORIZONTAL_DEFAULT) -> float:
    left, right = ws[:i], ws[i:]
    last = left[-1]["word"]
    score = 0.0
    if is_sentence_end(last):
        score += 30
    elif SOFT_BREAK.search(last):
        score += 12
    gap = right[0]["start"] - left[-1]["end"]
    score += min(gap, 1.0) * 20
    lc, rc = len(wtext(left)), len(wtext(right))
    score -= abs(lc - rc) / max(1, lc + rc) * 25
    if last.lower().strip(",.;:!?") in WEAK_END:
        score -= 15
    if right[0]["word"].lower() in WEAK_START:
        score += 5
    if wtext(left).count('"') % 2 == 1:
        score -= 12
    if fits(left, fmt):
        score += 10
    return score


def split_to_fit(ws, fmt=HORIZONTAL_DEFAULT):
    # Never split an individual ASR token: it has only one native timestamp.
    result, pending = [], [ws]
    while pending:
        group = pending.pop()
        if len(group) < 2 or fits(group, fmt):
            result.append(group)
            continue
        n = len(group)
        cap = fmt.max_words * fmt.max_lines
        m = MIN_WORDS_SPLIT if n >= 2 * MIN_WORDS_SPLIT else 1
        candidates = range(1, min(n - 1, cap) + 1) if n > 2 * cap else range(m, n - m + 1)
        scoring_window = group[:2 * cap] if n > 2 * cap else group
        best_i = max(candidates, key=lambda i: split_score(scoring_window, i, fmt))
        pending.extend((group[best_i:], group[:best_i]))
    return result


def sentence_units(words):
    units, cur, in_quote = [], [], False
    for i, w in enumerate(words):
        cur.append(w)
        in_quote = update_quote_state(in_quote, w["word"])
        boundary = False
        if i + 1 < len(words):
            if words[i + 1]["start"] - w["end"] >= PAUSE_SPLIT:
                boundary = True
            elif is_sentence_end(w["word"]) and not in_quote:
                boundary = True
        if boundary:
            units.append(cur)
            cur, in_quote = [], False
    if cur:
        units.append(cur)
    return units

def build_horizontal(words, *, include_words=False, fmt=HORIZONTAL_DEFAULT):
    if not words:
        return []
    fragments = []
    for unit in sentence_units(words):
        fragments.extend(split_to_fit(unit, fmt))

    groups = []
    for frag in fragments:
        if groups:
            prev = groups[-1]
            gap = frag[0]["start"] - prev[-1]["end"]
            merged = prev + frag
            if (gap < PAUSE_SPLIT and fits(merged, fmt)
                    and merged[-1]["end"] - merged[0]["start"] <= MAX_MERGE_DURATION):
                groups[-1] = merged
                continue
        groups.append(frag)

    cues = []
    for i, g in enumerate(groups):
        start, last_end = g[0]["start"], g[-1]["end"]
        end = min(max(last_end + TAIL, start + MIN_DURATION), max(last_end, start + fmt.max_duration))
        if i + 1 < len(groups):
            end = min(end, groups[i + 1][0]["start"] - MIN_GAP)
        end = max(end, min(last_end, start + 0.2))
        if end <= start:
            end = start + 0.2
        cue = (start, end, "\n".join(break_lines(wtext(g), fmt) or [wtext(g)]))
        cues.append((*cue, g) if include_words else cue)
    return cues

def build_vertical(words, max_words: int = 3, upper: bool = True, strip: bool = True,
                   *, include_words=False, fmt=None):
    if not words:
        return []
    fmt = fmt or CaptionFormat(max_chars=22, max_words=max(1, int(max_words)),
                                max_lines=1, max_duration=4.0)

    def styled_text(group):
        text = " ".join(t for w in group if (t := style_word(" ".join(w["word"].split()), upper, strip)))
        return text or wtext(group)

    def vertical_fits(group):
        return (group[-1]["end"] - group[0]["start"] <= fmt.max_duration
                and break_lines(styled_text(group), fmt) is not None)

    groups, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        nxt = words[i + 1] if i + 1 < len(words) else None
        reason = None
        if nxt is None:
            reason = "last"
        elif nxt["start"] - w["end"] >= SHORT_PAUSE:
            reason = "pause"
        elif is_sentence_end(w["word"]) or SOFT_BREAK.search(w["word"]):
            reason = "punct"
        elif not vertical_fits(cur + [nxt]):
            reason = "size"

        if reason is None:
            continue
        # Avoid a dangling article where possible, but never carry it into an over-limit cue.
        if (reason == "size" and len(cur) > 1 and nxt is not None
                and cur[-1]["word"].lower().strip(",.;:!?") in WEAK_END
                and vertical_fits([cur[-1], nxt])):
            carry = cur.pop()
            groups.append(cur)
            cur = [carry]
        else:
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)

    cues = []
    for i, g in enumerate(groups):
        start, last_end = g[0]["start"], g[-1]["end"]
        nxt_start = groups[i + 1][0]["start"] if i + 1 < len(groups) else None
        end = last_end + SHORT_HOLD
        if nxt_start is not None and nxt_start - last_end < 0.30:
            end = nxt_start - SHORT_GAP
        end = min(max(end, start + SHORT_MIN_DURATION), max(last_end, start + fmt.max_duration))
        if nxt_start is not None:
            end = min(end, nxt_start - SHORT_GAP)
        if end <= start:
            end = start + 0.1
        text = styled_text(g)
        cue = (start, end, "\n".join(break_lines(text, fmt) or [text]))
        cues.append((*cue, g) if include_words else cue)
    return cues


def style_word(text: str, upper: bool, strip: bool) -> str:
    if strip:
        text = text.rstrip(",;:.…।॥。")
    return text.upper() if upper else text

def build_word_level(words, upper: bool = False, strip: bool = False):
    cues = []
    for w in words:
        text = style_word(w["word"], upper, strip)
        if text:
            cues.append((w["start"], w["end"], text))
    return cues
