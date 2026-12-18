"""Tests for span offsets, windows, widening, merging, regex checks, and scoring.

Everything here uses the Python standard library only: no PyTorch, no
transformers, no saved model, and no dataset. CI runs this file on a clean
interpreter. Tests that need PyTorch are in tests/test_redaction.py.
"""

import contextlib
import io
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import json

from pii_demo import spans as spans_module
from pii_demo.regex_redactor import find_spans, luhn_ok
from pii_demo.spans import (
    combine_spans,
    expand_span,
    expand_spans,
    high_precision_spans,
    merge_spans,
    redact_text,
)
from pii_demo.tagging import (
    MAX_LENGTH,
    WINDOW_OVERLAP,
    spans_from_predictions,
    window_starts,
)
from scripts.evaluate import parse_args, score_rows

STDLIB_MODULES = (
    "pii_demo.regex_redactor",
    "pii_demo.spans",
    "pii_demo.tagging",
    "scripts.evaluate",
)


class StdlibOnlyTests(unittest.TestCase):
    def test_core_modules_do_not_import_the_model_stack(self):
        # A fresh interpreter, so modules other tests imported do not count.
        code = (
            "import importlib, sys\n"
            f"for name in {STDLIB_MODULES!r}:\n"
            "    importlib.import_module(name)\n"
            "heavy = sorted({'torch', 'transformers', 'numpy'} & set(sys.modules))\n"
            "print(','.join(heavy))\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(result.stdout.strip(), "")


class SpanOffsetTests(unittest.TestCase):
    def test_predictions_map_back_to_character_offsets(self):
        text = "Call Jane Doe today"
        offsets = [(0, 0), (0, 4), (5, 9), (10, 13), (14, 19), (0, 0)]
        pred_ids = [0, 0, 1, 2, 0, 0]
        spans = spans_from_predictions(text, offsets, pred_ids)
        self.assertEqual(spans, [{"start": 5, "end": 13, "label": "NAME"}])
        self.assertEqual(text[spans[0]["start"] : spans[0]["end"]], "Jane Doe")

    def test_whitespace_is_trimmed_from_predicted_spans(self):
        text = " Jane "
        offsets = [(0, 1), (1, 5), (5, 6)]
        pred_ids = [1, 2, 2]
        spans = spans_from_predictions(text, offsets, pred_ids)
        self.assertEqual(text[spans[0]["start"] : spans[0]["end"]], "Jane")


class WindowTests(unittest.TestCase):
    def test_short_input_uses_one_window(self):
        self.assertEqual(window_starts(40, 100, 10), [0])

    def test_windows_cover_the_final_token(self):
        window_size = MAX_LENGTH - 2
        token_count = window_size * 3 + 17
        starts = window_starts(token_count, window_size, WINDOW_OVERLAP)
        covered = set()
        for start in starts:
            covered.update(range(start, min(token_count, start + window_size)))
        self.assertEqual(covered, set(range(token_count)))
        self.assertEqual(starts[0], 0)
        self.assertEqual(starts[-1] + window_size, token_count)
        self.assertGreater(token_count, MAX_LENGTH)

    def test_single_window_truncation_would_drop_the_tail(self):
        window_size = MAX_LENGTH - 2
        token_count = window_size + 25
        starts = window_starts(token_count, window_size, WINDOW_OVERLAP)
        self.assertGreater(len(starts), 1)
        self.assertIn(token_count - 1, range(starts[-1], starts[-1] + window_size))

    def test_overlap_must_be_smaller_than_the_window(self):
        with self.assertRaises(ValueError):
            window_starts(1000, 128, 128)
        with self.assertRaises(ValueError):
            window_starts(1000, 128, 200)


class ExpansionAndMergeTests(unittest.TestCase):
    def test_partial_word_is_widened_to_the_word_boundary(self):
        text = "left with omar el-sayed at the gate"
        start = text.index("mar")
        end = text.index("say") + 1
        span = expand_span(text, {"start": start, "end": end, "label": "NAME"})
        self.assertEqual(text[span["start"] : span["end"]], "omar el-sayed")
        self.assertTrue(span["expanded"])

    def test_complete_word_is_left_unchanged(self):
        text = "left with Omar at the gate"
        start = text.index("Omar")
        span = expand_span(text, {"start": start, "end": start + 4, "label": "NAME"})
        self.assertEqual(text[span["start"] : span["end"]], "Omar")
        self.assertFalse(span["expanded"])

    def test_overlapping_spans_merge_into_one_range(self):
        merged = merge_spans(
            [
                {"start": 4, "end": 12, "label": "ADDRESS", "source": "model"},
                {"start": 10, "end": 18, "label": "ADDRESS", "source": "model"},
            ]
        )
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0]["start"], 4)
        self.assertEqual(merged[0]["end"], 18)

    def test_high_precision_regex_label_wins_on_overlap(self):
        merged = merge_spans(
            [
                {"start": 0, "end": 20, "label": "USERNAME", "source": "model"},
                {"start": 2, "end": 18, "label": "EMAIL", "source": "regex"},
            ]
        )
        self.assertEqual(merged[0]["label"], "EMAIL")
        self.assertEqual(merged[0]["start"], 0)
        self.assertEqual(merged[0]["end"], 20)

    def test_redacted_text_replaces_spans_and_keeps_the_rest(self):
        text = "Call Jane at jane@example.com."
        redacted = redact_text(
            text,
            [
                {"start": 5, "end": 9, "label": "NAME"},
                {"start": 13, "end": 29, "label": "EMAIL"},
            ],
        )
        self.assertEqual(redacted, "Call [NAME] at [EMAIL].")
        self.assertNotIn("jane@example.com", redacted)
        self.assertNotIn("Jane", redacted)

    def test_separator_between_digits_is_part_of_the_widened_span(self):
        cases = [
            ("call 555-123-4567 later", "555-123", "555-123-4567", "PHONE", "call [PHONE] later"),
            ("born 2024-01-15 today", "2024-01", "2024-01-15", "DATE", "born [DATE] today"),
            ("id 900-12-3456 end", "900-12", "900-12-3456", "ID_NUMBER", "id [ID_NUMBER] end"),
            (
                "no 4111-1111-1111-1111 end",
                "4111-1111",
                "4111-1111-1111-1111",
                "FINANCIAL",
                "no [FINANCIAL] end",
            ),
            ("call 555.123.4567 later", "555.123", "555.123.4567", "PHONE", "call [PHONE] later"),
            ("on 03/04/1990 please", "03/04", "03/04/1990", "DATE", "on [DATE] please"),
        ]
        for text, partial, full, label, expected in cases:
            with self.subTest(text=text):
                start = text.index(partial)
                span = expand_span(
                    text, {"start": start, "end": start + len(partial), "label": label}
                )
                self.assertEqual(text[span["start"] : span["end"]], full)
                redacted = redact_text(text, [span])
                self.assertEqual(redacted, expected)
                self.assertNotIn(full[len(partial) :], redacted)

        trailed = "call 555-123-4567."
        start = trailed.index("555-123")
        span = expand_span(
            trailed, {"start": start, "end": start + len("555-123"), "label": "PHONE"}
        )
        self.assertEqual(trailed[span["start"] : span["end"]], "555-123-4567")
        self.assertEqual(redact_text(trailed, [span]), "call [PHONE].")

        backward = "call 555-123-4567 later"
        start = backward.index("4567")
        span = expand_span(backward, {"start": start, "end": start + 4, "label": "PHONE"})
        self.assertEqual(backward[span["start"] : span["end"]], "555-123-4567")

    def test_widening_crosses_spaces_inside_phone_id_and_name(self):
        cases = [
            ("call 555 123 4567", "555 123", "555 123 4567", "PHONE", "call [PHONE]"),
            (
                "call 555 123 4567 later",
                "555 123",
                "555 123 4567",
                "PHONE",
                "call [PHONE] later",
            ),
            ("ssn 900 12 3456", "900 12", "900 12 3456", "ID_NUMBER", "ssn [ID_NUMBER]"),
            (
                "ssn 900 12 3456 end",
                "900 12",
                "900 12 3456",
                "ID_NUMBER",
                "ssn [ID_NUMBER] end",
            ),
            ("(555) 123-4567", "123-4567", "(555) 123-4567", "PHONE", "[PHONE]"),
            (
                "reach (555) 123-4567.",
                "123-4567",
                "(555) 123-4567",
                "PHONE",
                "reach [PHONE].",
            ),
            (
                "seen Jane Fairweather today.",
                "Jane",
                "Jane Fairweather",
                "NAME",
                "seen [NAME] today.",
            ),
            (
                "Patient Jane Fairweather arrived.",
                "Jane",
                "Jane Fairweather",
                "NAME",
                "Patient [NAME] arrived.",
            ),
        ]
        for text, partial, full, label, expected in cases:
            with self.subTest(text=text, partial=partial):
                start = text.index(partial)
                span = expand_span(
                    text, {"start": start, "end": start + len(partial), "label": label}
                )
                self.assertEqual(text[span["start"] : span["end"]], full)
                redacted = redact_text(text, [span])
                self.assertEqual(redacted, expected)
                self.assertNotIn(full, redacted)

    def test_spaced_card_span_is_not_widened_across_spaces(self):
        text = "no 4111 1111 1111 1111 123 thanks"
        start = text.index("4111")
        span = expand_span(
            text, {"start": start, "end": start + 4, "label": "FINANCIAL"}
        )
        self.assertEqual(text[span["start"] : span["end"]], "4111")
        self.assertFalse(span["expanded"])

    def test_name_widening_stops_at_a_clinical_word(self):
        text = "Dr. Smith Johnson Clinic visit"
        start = text.index("Smith")
        span = expand_span(
            text, {"start": start, "end": start + len("Smith"), "label": "NAME"}
        )
        self.assertEqual(text[span["start"] : span["end"]], "Smith Johnson")
        self.assertNotIn("Clinic", text[span["start"] : span["end"]])

    def test_lowercase_given_name_left_of_a_surname_is_absorbed(self):
        text = "seen gideon Fairweather today"
        start = text.index("Fairweather")
        span = expand_span(
            text, {"start": start, "end": start + len("Fairweather"), "label": "NAME"}
        )
        self.assertEqual(text[span["start"] : span["end"]], "gideon Fairweather")
        self.assertEqual(redact_text(text, [span]), "seen [NAME] today")
        self.assertNotIn("gideon", redact_text(text, [span]))
        self.assertEqual(redact_text(text, combine_spans(text, [])), text)

        right = "met Fairweather gideon today"
        start = right.index("Fairweather")
        span = expand_span(
            right, {"start": start, "end": start + len("Fairweather"), "label": "NAME"}
        )
        self.assertEqual(right[span["start"] : span["end"]], "Fairweather")
        self.assertEqual(redact_text(right, [span]), "met [NAME] gideon today")

    def test_lowercase_widening_keeps_common_words(self):
        cases = [
            ("seen by Fairweather today", "seen by [NAME] today"),
            ("called with Fairweather", "called with [NAME]"),
            ("the patient Fairweather", "the patient [NAME]"),
        ]
        for text, expected in cases:
            with self.subTest(text=text):
                start = text.index("Fairweather")
                span = expand_span(
                    text,
                    {
                        "start": start,
                        "end": start + len("Fairweather"),
                        "label": "NAME",
                    },
                )
                self.assertEqual(text[span["start"] : span["end"]], "Fairweather")
                self.assertEqual(redact_text(text, [span]), expected)

    def test_name_widening_is_capped_and_stable_across_passes(self):
        text = "met Anna Bella Carla Dana Erin Fay today"
        start = text.index("Erin")
        span = {"start": start, "end": start + len("Erin"), "label": "NAME"}
        once = expand_span(text, span)
        self.assertEqual(text[once["start"] : once["end"]], "Carla Dana Erin Fay")
        self.assertLessEqual(
            len(text[once["start"] : once["end"]].split()), spans_module.MAX_NAME_WORDS
        )
        self.assertEqual(expand_span(text, once), once)
        self.assertEqual(expand_span(text, expand_span(text, once)), once)
        # The app widens in ModelRedactor.find_spans and twice more in
        # combine_spans. The name must not grow past the first pass.
        combined = combine_spans(text, [once])
        self.assertEqual(
            [(span["start"], span["end"]) for span in combined],
            [(once["start"], once["end"])],
        )
        self.assertEqual(redact_text(text, combined), "met Anna Bella [NAME] today")

    def test_lowercase_given_names_do_not_chain(self):
        cases = [
            ("met with alpha beta Fairweather today", "Fairweather", "beta Fairweather"),
            ("xx alpha beta gamma", "gamma", "beta gamma"),
            ("left with chen wei today", "wei", "chen wei"),
            ("met Chen wei today", "wei", "Chen wei"),
            ("Seen gideon Fairweather today", "Fairweather", "gideon Fairweather"),
        ]
        for text, partial, full in cases:
            with self.subTest(text=text):
                start = text.index(partial)
                span = {"start": start, "end": start + len(partial), "label": "NAME"}
                for _ in range(3):
                    span = expand_span(text, span)
                    self.assertEqual(text[span["start"] : span["end"]], full)

    def test_partial_particle_name_spans_grow_left_to_the_full_name(self):
        # (text, partial model span, full name the span must cover)
        cases = [
            ("Seen by Ludwig van Beethoven today.", "van Beethoven", "Ludwig van Beethoven"),
            ("Seen by Ludwig van Beethoven today.", "Beethoven", "Ludwig van Beethoven"),
            ("Seen by Ludwig van Beethoven today.", "van", "Ludwig van Beethoven"),
            (
                "Patient Maria de la Cruz Vega arrived.",
                "Cruz Vega",
                "Maria de la Cruz Vega",
            ),
            (
                "Patient Maria de la Cruz Vega arrived.",
                "de la Cruz Vega",
                "Maria de la Cruz Vega",
            ),
            ("Maria de la Cruz Vega arrived.", "Cruz Vega", "Maria de la Cruz Vega"),
            ("Invoice for Jan van der Berg enclosed.", "Berg", "Jan van der Berg"),
            (
                "Invoice for Jan van der Berg enclosed.",
                "van der Berg",
                "Jan van der Berg",
            ),
            (
                "Dr. Elena de la Rosa met Jean-Luc Picard yesterday.",
                "la Rosa",
                "Elena de la Rosa",
            ),
            ("Ursula von der Leyen spoke.", "von der Leyen", "Ursula von der Leyen"),
            ("Ursula von der Leyen spoke.", "Leyen", "Ursula von der Leyen"),
            ("Osama bin Laden spoke.", "Laden", "Osama bin Laden"),
            ("ludwig van Beethoven wrote it.", "van Beethoven", "ludwig van Beethoven"),
            (
                "Please contact ludwig van beethoven today.",
                "van beethoven",
                "ludwig van beethoven",
            ),
            (
                "invoice for jan van der berg enclosed.",
                "berg",
                "jan van der berg",
            ),
            (
                "Patient maria de la cruz vega arrived.",
                "la cruz vega",
                "maria de la cruz vega",
            ),
        ]
        for text, partial, full in cases:
            with self.subTest(text=text, partial=partial):
                start = text.index(partial)
                span = {"start": start, "end": start + len(partial), "label": "NAME"}
                widened = expand_span(text, span)
                self.assertEqual(text[widened["start"] : widened["end"]], full)
                self.assertEqual(expand_span(text, widened), widened)
                redacted = redact_text(text, combine_spans(text, [span], find_spans(text)))
                for word in full.split():
                    self.assertNotIn(word, redacted.split())

    def test_particle_led_spans_do_not_grow_into_conjunctions(self):
        cases = [
            ("met and van Beethoven today", "van Beethoven"),
            ("met Anna and van Beethoven today", "van Beethoven"),
            ("met Ludwig or van Beethoven today", "van Beethoven"),
            ("seen by van Beethoven today", "van Beethoven"),
            ("met with de la Cruz today", "de la Cruz"),
        ]
        for text, partial in cases:
            with self.subTest(text=text):
                start = text.index(partial)
                span = {"start": start, "end": start + len(partial), "label": "NAME"}
                widened = expand_span(text, span)
                self.assertEqual(text[widened["start"] : widened["end"]], partial)

    def test_lowercase_non_particle_spans_still_do_not_grow_left(self):
        cases = [
            ("met chen wei and gideon Fairweather today", "gideon Fairweather"),
            ("talked to alpha and beta Smith today", "beta Smith"),
            ("xx alpha beta gamma", "beta gamma"),
            ("Seen Anna gideon Fairweather today", "gideon Fairweather"),
        ]
        for text, partial in cases:
            with self.subTest(text=text):
                start = text.index(partial)
                span = {"start": start, "end": start + len(partial), "label": "NAME"}
                for _ in range(3):
                    span = expand_span(text, span)
                    self.assertEqual(text[span["start"] : span["end"]], partial)

    def test_widening_a_widened_span_changes_nothing(self):
        rows = []
        for name in ("train_synthetic.jsonl", "hard_cases.jsonl"):
            with (ROOT / "data" / name).open(encoding="utf-8") as handle:
                rows.extend(json.loads(line) for line in handle if line.strip())
        checked = 0
        for row in rows:
            text = row["text"]
            for gold in row["spans"]:
                start, end = gold["start"], gold["end"]
                words = text[start:end].split()
                for left, right in {
                    (start, end),
                    (start, start + len(words[0])),
                    (end - len(words[-1]), end),
                    (start + 1, max(start + 2, end - 1)),
                }:
                    if not 0 <= left < right <= len(text):
                        continue
                    span = {"start": left, "end": right, "label": gold["label"]}
                    once = expand_span(text, span)
                    self.assertEqual(expand_span(text, once), once, (text, span))
                    checked += 1
        self.assertGreater(checked, 10000)

    def test_overlapping_span_redacts_the_uncovered_remainder(self):
        text = "abcdefghij"
        spans = [
            {"start": 0, "end": 5, "label": "A"},
            {"start": 3, "end": 9, "label": "B"},
        ]
        self.assertEqual(redact_text(text, spans), "[A][B]j")
        for char in text[:9]:
            self.assertNotIn(char, redact_text(text, spans))

        contained = redact_text(
            text,
            [
                {"start": 0, "end": 8, "label": "A"},
                {"start": 2, "end": 4, "label": "B"},
            ],
        )
        self.assertEqual(contained, "[A]ij")


class RegexCheckTests(unittest.TestCase):
    def test_email_is_found(self):
        text = "Write to mira.solano@example.com before noon."
        labels = {(span["label"], text[span["start"] : span["end"]]) for span in find_spans(text)}
        self.assertIn(("EMAIL", "mira.solano@example.com"), labels)

    def test_luhn_accepts_a_valid_card_and_rejects_a_changed_digit(self):
        self.assertTrue(luhn_ok("4111111111111111"))
        self.assertFalse(luhn_ok("4111111111111112"))

    def test_high_precision_keeps_email_card_and_ssn(self):
        text = "Mail mira.solano@example.com, card 4111111111111111, id 900-12-3456."
        found = {
            (span["label"], text[span["start"] : span["end"]])
            for span in high_precision_spans(text)
        }
        self.assertIn(("EMAIL", "mira.solano@example.com"), found)
        self.assertIn(("FINANCIAL", "4111111111111111"), found)
        self.assertIn(("ID_NUMBER", "900-12-3456"), found)

    def test_high_precision_drops_a_card_that_fails_luhn(self):
        # Ones fail Luhn at every length from 13 through 16. A changed Visa
        # test digit (4111111111111112) still contains a valid 13-digit run.
        text = "card 1111111111111111 is not valid."
        found = high_precision_spans(text)
        self.assertFalse(any(span["label"] == "FINANCIAL" for span in found))

    def test_card_subrun_keeps_luhn_digits_beside_extra_digits(self):
        cases = [
            (
                "card 4111 1111 1111 1111 123 thanks",
                "4111 1111 1111 1111",
                "card [FINANCIAL] 123 thanks",
            ),
            (
                "pay 4111111111111111 12/27 ok",
                "4111111111111111",
                "pay [FINANCIAL] 12/27 ok",
            ),
            (
                "ref 98 4111111111111111 ok",
                "4111111111111111",
                "ref 98 [FINANCIAL] ok",
            ),
            ("use 4222222222222 today", "4222222222222", "use [FINANCIAL] today"),
            (
                "use 4111111111111111110 today",
                "4111111111111111110",
                "use [FINANCIAL] today",
            ),
            (
                "use 4111 1111 1111 1111 today",
                "4111 1111 1111 1111",
                "use [FINANCIAL] today",
            ),
            (
                "use 4111-1111-1111-1111 today",
                "4111-1111-1111-1111",
                "use [FINANCIAL] today",
            ),
        ]
        for text, card, expected in cases:
            with self.subTest(text=text):
                spans = [
                    span
                    for span in high_precision_spans(text)
                    if span["label"] == "FINANCIAL"
                ]
                self.assertEqual(
                    [text[span["start"] : span["end"]] for span in spans],
                    [card],
                )
                self.assertEqual(spans[0]["start"], text.index(card))
                self.assertEqual(spans[0]["end"], text.index(card) + len(card))
                redacted = redact_text(text, combine_spans(text, []))
                self.assertEqual(redacted, expected)
                self.assertNotIn(card, redacted)

    def test_luhn_invalid_sixteen_digit_number_is_not_redacted_as_a_card(self):
        text = "card 1111111111111111 is not valid."
        redacted = redact_text(text, combine_spans(text, []))
        self.assertEqual(redacted, text)
        self.assertIn("1111111111111111", redacted)
        self.assertNotIn("[FINANCIAL]", redacted)

    def test_union_adds_an_email_the_model_missed(self):
        text = "Please write to mira.solano@example.com today."
        combined = combine_spans(text, [])
        redacted = redact_text(text, combined)
        self.assertIn("[EMAIL]", redacted)
        self.assertNotIn("mira.solano@example.com", redacted)

    def test_combined_output_redacts_cue_names_the_model_missed(self):
        text = "Patient Jane Doe was seen by Dr. Alan Poe. Caller Priya Nair phoned."
        redacted = redact_text(text, combine_spans(text, []))
        self.assertEqual(
            redacted,
            "Patient [NAME] was seen by [NAME]. Caller [NAME] phoned.",
        )
        for leaked in ("Jane", "Doe", "Alan", "Poe", "Priya", "Nair"):
            self.assertNotIn(leaked, redacted)

    def test_partial_model_name_merges_with_cue_name(self):
        text = "Patient Jane Doe arrived today."
        start = text.index("Jane")
        model_spans = [{"start": start, "end": start + len("Jane"), "label": "NAME"}]
        spans = combine_spans(text, model_spans)
        redacted = redact_text(text, spans)
        self.assertEqual(redacted, "Patient [NAME] arrived today.")
        self.assertEqual(redacted.count("[NAME]"), 1)
        self.assertNotIn("Doe", redacted)
        ordered = sorted(spans, key=lambda item: (item["start"], item["end"]))
        for earlier, later in zip(ordered, ordered[1:]):
            self.assertLessEqual(earlier["end"], later["start"])

    def test_combined_output_keeps_clinical_phrases(self):
        lines = [
            "Chief Complaint: Chest Pain on exertion.",
            "seen in the Emergency Department on Monday",
            "Blue Cross coverage was verified with the Front Desk.",
            "Left Arm",
            "Magnetic Resonance Imaging",
            "Past Medical History",
            "Vital Signs",
            "Review Of Systems",
            "Assessment And Plan",
            "Care Team",
            "History Of Present Illness",
            "High Blood Pressure",
            "Type Two Diabetes",
            "Clinical Summary Note",
            "Morning Clinic",
        ]
        for text in lines:
            with self.subTest(text=text):
                self.assertTrue(
                    any(span["label"] == "NAME" for span in find_spans(text)),
                    "regex-only output should still see the capitalized phrase",
                )
                redacted = redact_text(text, combine_spans(text, []))
                self.assertEqual(redacted, text)
                self.assertNotIn("[NAME]", redacted)

    def test_combined_output_trims_a_clinical_word_after_a_title(self):
        text = "Dr. Smith Johnson Clinic visit"
        redacted = redact_text(text, combine_spans(text, []))
        self.assertEqual(redacted, "[NAME] Clinic visit")
        self.assertNotIn("Smith", redacted)
        self.assertNotIn("Johnson", redacted)


class WidenedValueLookupTests(unittest.TestCase):
    def test_lookup_matches_a_full_scan(self):
        text = (
            "call 555 123 4567 or (555) 123-4567, ssn 900 12 3456; "
            "+1 555 123 4567 and 12 34 then 900-12-3456 again 555 123 4567"
        )
        for label, pattern in (
            ("PHONE", spans_module.PHONE_WIDEN),
            ("ID_NUMBER", spans_module.ID_WIDEN),
        ):
            matches = [(m.start(), m.end()) for m in pattern.finditer(text)]
            self.assertGreater(len(matches), 1)
            for left in range(len(text) - 1):
                expected = any(
                    start <= left and left + 1 < end for start, end in matches
                )
                with self.subTest(label=label, left=left):
                    self.assertEqual(
                        spans_module._boundary_inside_widened_value(
                            text, left, left + 1, label
                        ),
                        expected,
                    )
        self.assertFalse(
            spans_module._boundary_inside_widened_value(text, 5, 6, "NAME")
        )

    def test_combine_reuses_regex_spans_without_changing_them(self):
        text = (
            "Patient Jane Doe, jane@example.com, card 4111 1111 1111 1111, "
            "ssn 900-12-3456, call 555 123 4567."
        )
        regex_found = find_spans(text)
        before = [dict(span) for span in regex_found]
        model_spans = [{"start": 8, "end": 12, "label": "NAME"}]
        self.assertEqual(
            combine_spans(text, model_spans, regex_found),
            combine_spans(text, model_spans),
        )
        self.assertEqual(regex_found, before)


class ScoreRowsTests(unittest.TestCase):
    def test_precomputed_predictions_score_like_predict_fn(self):
        rows = [
            {"id": "a", "text": "Mail jane@example.com now", "spans": [
                {"start": 5, "end": 21, "label": "EMAIL"}
            ]},
            {"id": "b", "text": "Call 555-123-4567", "spans": [
                {"start": 5, "end": 17, "label": "PHONE"}
            ]},
        ]
        calls = []

        def predict(text):
            calls.append(text)
            return find_spans(text)

        expected = score_rows(rows, predict)
        self.assertEqual(len(calls), len(rows))
        predictions = [find_spans(row["text"]) for row in rows]
        self.assertEqual(score_rows(rows, None, predictions=predictions), expected)
        with self.assertRaises(ValueError):
            score_rows(rows, None, predictions=predictions[:1])

    def test_batch_size_option_parses(self):
        self.assertIsNone(parse_args([]).batch_size)
        self.assertEqual(parse_args(["--batch-size", "4"]).batch_size, 4)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parse_args(["--batch-size", "no"])


class TextRetentionTests(unittest.TestCase):
    def test_widening_does_not_retain_the_raw_text(self):
        import sys

        used = "call 555 123 4567 " + ("u" * 80)
        idle = "call 555 123 4567 " + ("i" * 80)
        start = used.index("555")
        span = {"start": start, "end": start + 3, "label": "PHONE"}
        expand_spans(used, [span, {"start": start + 4, "end": start + 7, "label": "PHONE"}])
        expand_span(used, dict(span))
        combine_spans(used, [dict(span)])
        spans_module._boundary_inside_widened_value(used, start, start + 1, "PHONE")
        self.assertFalse(hasattr(spans_module._widened_ranges, "cache_info"))
        for module in (
            spans_module,
            __import__("pii_demo.tagging", fromlist=["tagging"]),
            __import__("pii_demo.regex_redactor", fromlist=["regex_redactor"]),
        ):
            for name, obj in vars(module).items():
                if hasattr(obj, "cache_info") and hasattr(obj, "cache_clear"):
                    self.fail(f"{module.__name__}.{name} memoizes its arguments")
        self.assertEqual(sys.getrefcount(used), sys.getrefcount(idle))

    def test_expand_spans_scans_each_widen_pattern_once(self):
        text = "call 555 123 4567 and 555 987 6543 then ssn 900 12 3456"
        spans = []
        for partial, label in (
            ("555 123", "PHONE"),
            ("987", "PHONE"),
            ("900 12", "ID_NUMBER"),
        ):
            start = text.index(partial)
            spans.append({"start": start, "end": start + len(partial), "label": label})
        calls = {"PHONE": 0, "ID_NUMBER": 0}
        saved = dict(spans_module._WIDEN_PATTERNS)

        class Counting:
            def __init__(self, label, pattern):
                self.label = label
                self.pattern = pattern

            def finditer(self, text):
                calls[self.label] += 1
                return self.pattern.finditer(text)

        spans_module._WIDEN_PATTERNS = {
            label: Counting(label, pattern) for label, pattern in saved.items()
        }
        try:
            widened = spans_module.expand_spans(text, spans)
        finally:
            spans_module._WIDEN_PATTERNS = saved
        self.assertEqual(calls, {"PHONE": 1, "ID_NUMBER": 1})
        self.assertEqual(
            [text[span["start"] : span["end"]] for span in widened],
            ["555 123 4567", "555 987 6543", "900 12 3456"],
        )

    def test_expand_span_scans_its_pattern_once(self):
        text = "call 555 123 4567 later"
        start = text.index("555")
        calls = []
        saved = dict(spans_module._WIDEN_PATTERNS)
        phone = saved["PHONE"]

        class Counting:
            def finditer(self, text):
                calls.append(text)
                return phone.finditer(text)

        spans_module._WIDEN_PATTERNS = dict(saved)
        spans_module._WIDEN_PATTERNS["PHONE"] = Counting()
        try:
            span = expand_span(
                text, {"start": start, "end": start + len("555 123"), "label": "PHONE"}
            )
        finally:
            spans_module._WIDEN_PATTERNS = saved
        self.assertEqual(text[span["start"] : span["end"]], "555 123 4567")
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
