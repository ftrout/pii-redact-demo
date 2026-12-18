"""Span cleanup, merging, and redacted text."""

import bisect
import re

from pii_demo.regex_redactor import NAME_CUES, NAME_STOP, PATTERNS, TITLES
from pii_demo.regex_redactor import _span_from_match
from pii_demo.regex_redactor import find_spans as regex_spans
from pii_demo.regex_redactor import longest_luhn_span, luhn_ok

HIGH_PRECISION = {"EMAIL", "FINANCIAL", "ID_NUMBER", "NAME"}
LABEL_PRIORITY = {"EMAIL": 3, "FINANCIAL": 2, "ID_NUMBER": 1}
SSN_PATTERN = re.compile(r"\d{3}-\d{2}-\d{4}")
DIGIT_SEPARATORS = "-./"
SEPARATOR_LABELS = {"PHONE", "DATE", "ID_NUMBER", "FINANCIAL"}
# Spaced or parenthesized values a partial span should grow to cover.
# The shape is fixed so the walk stops at the end of the value.
PHONE_WIDEN = re.compile(
    r"(?<![\w])(?:\+\d{1,3}[\s.\-/]+)?"
    r"(?:\(\d{3}\)[\s.\-/]*\d{3}[\s.\-/]*\d{4}"
    r"|\d{3}[\s.\-/]+\d{3}[\s.\-/]+\d{4})"
    r"(?![\w])"
)
ID_WIDEN = re.compile(
    r"(?<![\d])\d{3}[\s.\-/]+\d{2}[\s.\-/]+\d{4}(?![\d])"
)
_CAP_NAME = re.compile(r"[A-Z][A-Za-z]*(?:['-][A-Z][A-Za-z]*)*")
# Most words a NAME span may hold after widening, counting the words the
# model or regex already found. Widening stops growing a name at this size, so
# running it again on its own output changes nothing.
MAX_NAME_WORDS = 4
# Institutional words that sit beside a name and are not part of it.
_CLINICAL_BOUNDARY_WORDS = frozenset(
    {
        "clinic",
        "clinics",
        "department",
        "departments",
        "hospital",
        "hospitals",
        "center",
        "centre",
        "centers",
        "centres",
        "team",
        "teams",
        "unit",
        "units",
        "ward",
        "wards",
        "office",
        "desk",
        "building",
        "service",
        "services",
        "laboratory",
        "lab",
        "floor",
        "room",
        "emergency",
    }
)
# Title and cue patterns only. The broad capitalized pair/trio stays in the
# regex redactor and is not added to the combined output.
_CUE_AND_TITLE_PATTERNS = [
    pattern
    for label, pattern in PATTERNS
    if label == "NAME" and not pattern.pattern.startswith(r"\b[A-Z][a-z]")
]


def _name_boundary_words():
    """Cue words, titles, and other capitalized tokens that are not the name."""
    words = set()
    for piece in NAME_CUES.split("|"):
        for word in re.split(r"[^A-Za-z]+", piece):
            if word:
                words.add(word.lower())
    for title in TITLES.split("|"):
        words.add(title.lower())
    for phrase in NAME_STOP:
        words.update(word.lower() for word in phrase.split())
    words.update(
        {
            "the",
            "this",
            "that",
            "these",
            "those",
            "please",
            "subject",
            "ticket",
            "support",
            "monday",
            "tuesday",
            "wednesday",
            "thursday",
            "friday",
            "saturday",
            "sunday",
        }
    )
    words.update(_CLINICAL_BOUNDARY_WORDS)
    return frozenset(words)


_NAME_BOUNDARY_WORDS = _name_boundary_words()
# Words that can sit immediately left of a surname and are not a given name.
_LOWER_GIVEN_NAME_STOP = _NAME_BOUNDARY_WORDS | frozenset(
    {
        "a",
        "an",
        "the",
        "by",
        "with",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "from",
        "into",
        "onto",
        "over",
        "under",
        "about",
        "after",
        "before",
        "between",
        "through",
        "during",
        "without",
        "within",
        "across",
        "around",
        "near",
        "via",
        "per",
        "as",
        "off",
        "up",
        "down",
        "out",
        "i",
        "me",
        "my",
        "mine",
        "we",
        "us",
        "our",
        "ours",
        "you",
        "your",
        "yours",
        "he",
        "him",
        "his",
        "she",
        "her",
        "hers",
        "they",
        "them",
        "their",
        "theirs",
        "it",
        "its",
        "who",
        "whom",
        "whose",
        "seen",
        "saw",
        "called",
        "met",
        "reported",
        "is",
        "was",
        "were",
        "be",
        "been",
        "being",
        "am",
        "are",
        "have",
        "has",
        "had",
        "do",
        "did",
        "does",
        "call",
        "see",
        "meet",
        "report",
        "said",
        "says",
        "told",
        "asked",
        "noted",
        "reviewed",
        "arrived",
        "left",
        "went",
        "came",
        "patient",
        "patients",
        "nurse",
        "nurses",
        "doctor",
        "doctors",
        "dr",
        "mr",
        "mrs",
        "ms",
        "miss",
        "physician",
    }
)


def _is_word_char(char, label):
    if char.isalnum():
        return True
    if label == "EMAIL" and char in "@._%+-":
        return True
    if label in {"NAME", "USERNAME"} and char in "'-":
        return True
    return False


def _separator_between_digits(text, index):
    return (
        0 < index < len(text) - 1
        and text[index] in DIGIT_SEPARATORS
        and text[index - 1].isdigit()
        and text[index + 1].isdigit()
    )


_WIDEN_PATTERNS = {"PHONE": PHONE_WIDEN, "ID_NUMBER": ID_WIDEN}


def _widened_ranges(text, label):
    """Start and end offsets of every spaced phone or SSN value in the text.

    Only the integer offsets are returned. Callers pass those offsets down for
    one widening call. Nothing here keeps the text.
    """
    starts = []
    ends = []
    for match in _WIDEN_PATTERNS[label].finditer(text):
        starts.append(match.start())
        ends.append(match.end())
    return tuple(starts), tuple(ends)


def _widen_lookups(text, labels):
    """Offsets for each widen label in this text, computed once for the call."""
    return {
        label: _widened_ranges(text, label)
        for label in labels
        if label in _WIDEN_PATTERNS
    }


def _boundary_inside_widened_value(text, left, right, label, widened=None):
    """Whether this edge still sits inside a spaced phone or SSN value."""
    if label not in _WIDEN_PATTERNS:
        return False
    if widened is None or label not in widened:
        starts, ends = _widened_ranges(text, label)
    else:
        starts, ends = widened[label]
    # finditer matches do not overlap, so only the last match starting at or
    # before left can contain this edge.
    index = bisect.bisect_right(starts, left) - 1
    return index >= 0 and right < ends[index]


def _extends(text, left, right, label, widened=None):
    """Whether the boundary between left and right still belongs to one value."""
    if _is_word_char(text[left], label) and _is_word_char(text[right], label):
        return True
    if _boundary_inside_widened_value(text, left, right, label, widened):
        return True
    if label not in SEPARATOR_LABELS:
        return False
    if (
        text[right] in DIGIT_SEPARATORS
        and text[left].isdigit()
        and _separator_between_digits(text, right)
    ):
        return True
    if (
        text[left] in DIGIT_SEPARATORS
        and text[right].isdigit()
        and _separator_between_digits(text, left)
    ):
        return True
    return False


def _capitalized_name_end(text, index):
    """End offset of a capitalized name token starting at index, if it is one."""
    if index < 0 or index >= len(text):
        return None
    match = _CAP_NAME.match(text, index)
    if match is None:
        return None
    token = match.group()
    if len(token) < 2 or not any(char.islower() for char in token):
        return None
    if token.lower() in _NAME_BOUNDARY_WORDS:
        return None
    return match.end()


def _lowercase_given_name_on_the_left(text, start):
    """Start of one lowercase given name immediately left of an existing span."""
    if start == 0 or text[start - 1] not in " \t":
        return None
    index = start - 1
    while index >= 0 and text[index] in " \t":
        index -= 1
    if index < 0 or not text[index].isalpha():
        return None
    token_end = index + 1
    while index >= 0 and text[index].isalpha():
        index -= 1
    token_start = index + 1
    token = text[token_start:token_end]
    if len(token) < 2 or not token.islower():
        return None
    if token in _LOWER_GIVEN_NAME_STOP:
        return None
    return token_start


def _word_count(text, start, end):
    return len(text[start:end].split())


def _capitalized_token_on_the_left(text, start):
    """Start of a capitalized name token immediately left of start, if any."""
    if start == 0 or text[start - 1] not in " \t":
        return None
    index = start - 1
    while index >= 0 and text[index] in " \t":
        index -= 1
    if index < 0:
        return None
    token_start = index
    while token_start >= 0 and (
        text[token_start].isalpha()
        or (
            text[token_start] in "'-"
            and token_start > 0
            and text[token_start - 1].isalpha()
        )
    ):
        token_start -= 1
    token_start += 1
    if _capitalized_name_end(text, token_start) != index + 1:
        return None
    return token_start


# Lowercase words that join parts of a surname, as in "Ludwig van Beethoven".
_SURNAME_PARTICLES = frozenset(
    {
        "al",
        "bin",
        "da",
        "das",
        "de",
        "del",
        "della",
        "den",
        "der",
        "di",
        "dos",
        "du",
        "ibn",
        "la",
        "le",
        "st",
        "ten",
        "ter",
        "van",
        "von",
    }
)
# Lowercase joining words that can sit left of a name and are not part of it.
# Other common words are already in _LOWER_GIVEN_NAME_STOP.
_LOWER_CONJUNCTIONS = frozenset({"and", "or", "nor", "but"})


def _starts_with_particle(text, start, end):
    """Whether text[start:end] begins with a lowercase surname particle."""
    words = text[start:end].split()
    return bool(words) and words[0] in _SURNAME_PARTICLES


def _can_grow_left(text, start, end, words):
    """A NAME span grows left from a capitalized first word, a single word, or
    a lowercase surname particle, as in a partial span "van Beethoven"."""
    return (
        words == 1
        or (start < len(text) and text[start].isupper())
        or _starts_with_particle(text, start, end)
    )


def _extend_name_tokens(text, start, end):
    """Grow a NAME span across adjacent name tokens, up to MAX_NAME_WORDS words.

    Capitalized tokens are added on the right first, then on the left. Last,
    one lowercase given name can be added on the left, as in "gideon
    Fairweather" or "chen wei". A span of two or more words that starts with a
    lowercase word does not grow to the left, so lowercase words cannot chain
    and a capitalized word in front of an absorbed given name stays out. The
    exception is a span that starts with a lowercase surname particle, which
    keeps growing left through particles and into the name in front, but not
    into a conjunction such as "and". These
    rules depend only on the span's own bounds, so applying them to their own
    result adds nothing.
    """
    words = _word_count(text, start, end)
    while words < MAX_NAME_WORDS and end < len(text) and text[end] in " \t":
        index = end
        while index < len(text) and text[index] in " \t":
            index += 1
        token_end = _capitalized_name_end(text, index)
        if token_end is None:
            break
        end = token_end
        words += 1
    while (
        words < MAX_NAME_WORDS or _starts_with_particle(text, start, end)
    ) and _can_grow_left(text, start, end, words):
        token_start = _capitalized_token_on_the_left(text, start)
        if token_start is None:
            break
        start = token_start
        words += 1
    if (
        words < MAX_NAME_WORDS or _starts_with_particle(text, start, end)
    ) and _can_grow_left(text, start, end, words):
        given_name = _lowercase_given_name_on_the_left(text, start)
        if given_name is not None and not (
            words > 1
            and text[start].islower()
            and text[given_name:start].strip() in _LOWER_CONJUNCTIONS
        ):
            start = given_name
    return start, end


def _widen_once(text, start, end, label, widened):
    while start > 0 and start < len(text) and _extends(text, start - 1, start, label, widened):
        start -= 1
    while end > 0 and end < len(text) and _extends(text, end - 1, end, label, widened):
        end += 1
    if label == "NAME":
        start, end = _extend_name_tokens(text, start, end)
    return start, end


def expand_span(text, span, widened=None):
    """Widen a span that cuts through a word, so leftover letters or digits are included.

    A NAME span also grows across adjacent name tokens, up to MAX_NAME_WORDS
    words. Widening repeats until the bounds stop changing, so widening an
    already widened span returns it unchanged.

    widened maps a label to the phone or SSN offsets for this text. When it is
    omitted, those offsets are computed once for this span, not once per edge.
    """
    start = int(span["start"])
    end = int(span["end"])
    label = span["label"]
    original = (start, end)
    if widened is None:
        widened = _widen_lookups(text, (label,))
    elif label in _WIDEN_PATTERNS and label not in widened:
        widened = dict(widened)
        widened[label] = _widened_ranges(text, label)
    while True:
        bounds = _widen_once(text, start, end, label, widened)
        if bounds == (start, end):
            break
        start, end = bounds
    expanded = dict(span)
    expanded["start"] = start
    expanded["end"] = end
    # Once widened, a span stays marked, so widening it again changes nothing.
    expanded["expanded"] = bool(span.get("expanded")) or (start, end) != original
    return expanded


def expand_spans(text, spans):
    widened = _widen_lookups(text, {span["label"] for span in spans})
    return [expand_span(text, span, widened) for span in spans]


def _financial_keep(text, span, value):
    """Keep a card span, trimming to the longest Luhn-valid digit run."""
    if value and all(char.isdigit() or char in " -" for char in value):
        trimmed = longest_luhn_span(text, span["start"], span["end"])
        if trimmed is None:
            return None
        item = dict(span)
        item["start"], item["end"] = trimmed
        return item
    if luhn_ok(value):
        return dict(span)
    return None


def _overlaps_span(span, taken):
    for other in taken:
        if span["start"] < other["end"] and other["start"] < span["end"]:
            return True
    return False


def _last_alpha_token(text, start, end):
    """Return the last alphabetic token inside text[start:end], with its bounds."""
    index = end - 1
    while index >= start and not text[index].isalpha():
        index -= 1
    if index < start:
        return None
    token_end = index + 1
    while index >= start and text[index].isalpha():
        index -= 1
    token_start = index + 1
    return token_start, token_end, text[token_start:token_end]


def _trim_clinical_tail(text, start, end):
    """Drop a trailing Clinic/Department/Hospital-style word from a name span."""
    while end > start:
        token = _last_alpha_token(text, start, end)
        if token is None:
            return None
        token_start, _token_end, word = token
        if word.lower() not in _CLINICAL_BOUNDARY_WORDS:
            break
        end = token_start
        while end > start and text[end - 1] in " \t":
            end -= 1
    if end <= start:
        return None
    titles = {title.lower() for title in TITLES.split("|")}
    personal = False
    index = start
    while index < end:
        if not text[index].isalpha():
            index += 1
            continue
        word_end = index + 1
        while word_end < end and text[word_end].isalpha():
            word_end += 1
        if text[index:word_end].lower() not in titles:
            personal = True
            break
        index = word_end
    if not personal:
        return None
    return start, end


def _cue_and_title_name_spans(text):
    """NAME spans from titles and cue words, not the broad capitalized-pair pattern."""
    found = []
    for pattern in _CUE_AND_TITLE_PATTERNS:
        for match in pattern.finditer(text):
            span = _span_from_match(match, "NAME")
            if span is None:
                continue
            value = text[span["start"] : span["end"]]
            if value in NAME_STOP:
                continue
            trimmed = _trim_clinical_tail(text, span["start"], span["end"])
            if trimmed is None:
                continue
            span["start"], span["end"] = trimmed
            if _overlaps_span(span, found):
                continue
            found.append(span)
    return found


def high_precision_spans(text, regex_found=None):
    """Keep regex emails, cards, SSNs, and cue or title names for the combined output.

    Pass regex_found when the caller already ran the regex redactor on this text,
    including an empty list when that pass found nothing. Cue and title names
    are still scanned here, because they are not the regex redactor's NAME
    hits. The caller's span dicts are not mutated. A kept card can be a new
    dict trimmed to its Luhn-valid run.
    """
    found = regex_spans(text) if regex_found is None else regex_found
    kept = []
    for span in found:
        value = text[span["start"] : span["end"]]
        if span["label"] == "EMAIL":
            kept.append(dict(span))
        elif span["label"] == "FINANCIAL":
            kept_span = _financial_keep(text, span, value)
            if kept_span is not None:
                kept.append(kept_span)
        elif span["label"] == "ID_NUMBER" and SSN_PATTERN.fullmatch(value):
            kept.append(dict(span))
    for span in _cue_and_title_name_spans(text):
        kept.append(dict(span))
    return kept


def _choose_label(left, right):
    left_precise = left.get("source") == "regex" and left["label"] in HIGH_PRECISION
    right_precise = right.get("source") == "regex" and right["label"] in HIGH_PRECISION
    if left_precise and right_precise:
        if LABEL_PRIORITY.get(left["label"], 0) >= LABEL_PRIORITY.get(right["label"], 0):
            return left["label"], "regex"
        return right["label"], "regex"
    if left_precise:
        return left["label"], "regex"
    if right_precise:
        return right["label"], "regex"
    left_len = left["end"] - left["start"]
    right_len = right["end"] - right["start"]
    chosen = left if left_len >= right_len else right
    return chosen["label"], chosen.get("source", "model")


def merge_spans(spans):
    """Merge overlapping spans. Touching spans stay separate unless they overlap."""
    ordered = sorted(spans, key=lambda item: (item["start"], item["end"]))
    merged = []
    for span in ordered:
        current = dict(span)
        if not merged or current["start"] >= merged[-1]["end"]:
            merged.append(current)
            continue
        previous = merged[-1]
        label, source = _choose_label(previous, current)
        previous["end"] = max(previous["end"], current["end"])
        previous["start"] = min(previous["start"], current["start"])
        previous["label"] = label
        previous["source"] = source
        previous["expanded"] = bool(previous.get("expanded") or current.get("expanded"))
    return merged


def combine_spans(text, model_spans, regex_found=None):
    """Union model spans with high-precision regex spans, then merge overlaps.

    regex_found is optional: the regex redactor's spans for this same text.
    """
    combined = []
    for span in expand_spans(text, model_spans):
        item = dict(span)
        item["source"] = "model"
        combined.append(item)
    for span in high_precision_spans(text, regex_found):
        item = dict(span)
        item["source"] = "regex"
        combined.append(item)
    merged = merge_spans(combined)
    # Expansion can make neighbouring spans overlap, so merge once more.
    return merge_spans(expand_spans(text, merged))


def redact_text(text, spans):
    pieces = []
    cursor = 0
    for span in sorted(spans, key=lambda item: (item["start"], item["end"])):
        start = max(0, int(span["start"]))
        end = min(len(text), int(span["end"]))
        if end <= cursor or start >= end:
            continue
        if start < cursor:
            start = cursor
        pieces.append(text[cursor:start])
        pieces.append(f"[{span['label']}]")
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)


def expansion_note(spans):
    expanded = [span for span in spans if span.get("expanded")]
    if not expanded:
        return "No span was widened to a word boundary."
    labels = ", ".join(sorted({span["label"] for span in expanded}))
    return (
        f"{len(expanded)} span(s) were widened to a word boundary "
        f"so leftover letters or digits are included: {labels}."
    )
