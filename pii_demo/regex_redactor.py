"""Best-effort regex redactor for the eight demo classes."""

import re

MONTHS = (
    r"January|February|March|April|May|June|July|August|September|"
    r"October|November|December|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec"
)

STREET_SUFFIX = (
    r"Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr|"
    r"Court|Ct|Way|Place|Pl|Terrace|Close|Crescent|Square|Sq|Parkway|"
    r"Highway|Hwy|Circle|Cir|Trail|Alley|Walk|Row|Gardens|Grove"
)

US_STATES = (
    r"AL|AK|AZ|AR|CA|CO|CT|DE|FL|GA|HI|ID|IL|IN|IA|KS|KY|LA|ME|MD|"
    r"MA|MI|MN|MS|MO|MT|NE|NV|NH|NJ|NM|NY|NC|ND|OH|OK|OR|PA|RI|SC|"
    r"SD|TN|TX|UT|VT|VA|WA|WV|WI|WY|DC"
)

TITLES = r"Mr|Mrs|Ms|Miss|Dr|Prof|Sir|Madam|Mx"

NAME_CUES = (
    r"my name is|i am|i'm|this is|name:|contact|attn|attention|"
    r"signed|regards|thanks|thank you|from|dear|hello|hi|hey|"
    r"caller|visitor|patient|customer|applicant|employee"
)

DIGIT_WORD = r"zero|one|two|three|four|five|six|seven|eight|nine|oh"

# Patterns are applied in this order. Earlier matches win on overlap.
# Dates are matched before the broad phone pattern so values such as
# 13/03/1970 are not consumed as telephone numbers.
PATTERNS = [
    (
        "EMAIL",
        re.compile(
            r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"
        ),
    ),
    (
        "FINANCIAL",
        re.compile(
            r"\b(?:\d[ \-]?){13,19}\b"
        ),
    ),
    (
        "FINANCIAL",
        re.compile(
            r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b"
        ),
    ),
    (
        "FINANCIAL",
        re.compile(
            r"\b(?:account|acct|iban|routing|card(?:\s+number)?|a/c)"
            r"(?:\s+(?:number|no\.?|num))?\s*[:#]?\s*"
            r"([A-Z0-9][A-Z0-9 \-]{5,34})",
            re.IGNORECASE,
        ),
    ),
    (
        "ID_NUMBER",
        re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    ),
    (
        "ID_NUMBER",
        re.compile(
            r"\b(?:passport|driver'?s?\s+licen[cs]e|licence|license|"
            r"id(?:entity)?(?:\s+card)?|national\s+id|member\s+id|"
            r"document|ssn|social\s+security)"
            r"(?:\s+(?:number|no\.?|num|id))?\s*[:#]?\s*"
            r"([A-Z0-9][A-Z0-9\-]{4,20})",
            re.IGNORECASE,
        ),
    ),
    (
        "DATE",
        re.compile(
            r"\b(?:\d{4}-\d{2}-\d{2}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|"
            r"\d{1,2}\.\d{1,2}\.\d{2,4})\b"
        ),
    ),
    (
        "DATE",
        re.compile(
            rf"\b(?:{MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{2,4}})?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "DATE",
        re.compile(
            rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:{MONTHS})\.?(?:,?\s+\d{{2,4}})?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "DATE",
        re.compile(
            r"\b\d{1,2}:\d{2}(?::\d{2})?\s*(?:am|pm|AM|PM)?\b"
        ),
    ),
    (
        "DATE",
        re.compile(
            r"\b\d{1,2}\s*(?:am|pm|AM|PM)\b"
        ),
    ),
    (
        "DATE",
        re.compile(
            r"\b\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\b"
        ),
    ),
    (
        "PHONE",
        re.compile(
            r"(?<!\w)(?:\+\d{1,3}[\s.\-]?)?(?:\(?\d{2,4}\)?[\s.\-/]?)"
            r"\d{2,4}[\s.\-/]?\d{3,4}(?:\s*(?:ext\.?|x|extension)\s*\d{1,5})?(?!\w)"
        ),
    ),
    (
        "PHONE",
        re.compile(
            rf"\b(?:{DIGIT_WORD})(?:[\s,/\-]+(?:{DIGIT_WORD})){{6,14}}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "USERNAME",
        re.compile(r"(?<!\w)@[A-Za-z0-9_][A-Za-z0-9_.\-]{1,30}\b"),
    ),
    (
        "USERNAME",
        re.compile(
            r"\b(?:username|user\s*name|handle|login\s+name|login)\s*[:#]?\s*"
            r"(?:is\s+)?@?([A-Za-z0-9_][A-Za-z0-9_.\-]{1,30})\b",
            re.IGNORECASE,
        ),
    ),
    (
        "USERNAME",
        re.compile(
            r"\b(?:username|user\s*name|login\s+name|handle)\b.{0,40}?\b(?:is|:)\s*"
            r"@?([A-Za-z][A-Za-z0-9_.\-]{1,30})\b",
            re.IGNORECASE,
        ),
    ),
    (
        "ADDRESS",
        re.compile(
            rf"\b\d{{1,6}}[A-Za-z]?\s+(?:[A-Z][A-Za-z.'\-]+\s+){{0,4}}"
            rf"(?:{STREET_SUFFIX})\b\.?"
            rf"(?:,?\s+[A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+)?)?"
            rf"(?:,?\s+(?:{US_STATES}))?"
            rf"(?:\s+\d{{5}}(?:-\d{{4}})?)?",
        ),
    ),
    (
        "ADDRESS",
        re.compile(
            r"\b\d{1,6}[A-Za-z]?\s+[A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+){0,3}"
            r",\s*[A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+)?,"
            rf"\s*(?:{US_STATES})\s+[A-Z0-9]{{2,4}}\s*[A-Z0-9]{{2,4}}\b"
        ),
    ),
    (
        "ADDRESS",
        re.compile(r"\b\d{5}(?:-\d{4})?\b"),
    ),
    (
        "ADDRESS",
        re.compile(
            r"\b[A-Z]{1,2}\d[A-Z\d]?\s*\d[A-Z]{2}\b"
        ),
    ),
    (
        "ADDRESS",
        re.compile(
            rf"\b[A-Z][A-Za-z.'\-]+(?:\s+[A-Z][A-Za-z.'\-]+)?,\s*(?:{US_STATES})\b"
        ),
    ),
    (
        "NAME",
        re.compile(
            rf"\b(?:{TITLES})\.?\s+[A-Z][a-z]+(?:\s+[A-Z][a-z]+){{0,2}}\b"
        ),
    ),
    (
        "NAME",
        re.compile(
            rf"(?i:\b(?:{NAME_CUES})\b)[:\s,]+"
            r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})"
        ),
    ),
    (
        "NAME",
        re.compile(
            r"\b[A-Z][a-z]{1,20}\s+[A-Z][a-z]{1,20}(?:\s+[A-Z][a-z]{1,20})?\b"
        ),
    ),
]

# Capitalized pairs that are usually not personal names.
NAME_STOP = {
    "United States",
    "New York",
    "Los Angeles",
    "San Francisco",
    "North Carolina",
    "South Carolina",
    "North Dakota",
    "South Dakota",
    "West Virginia",
    "Rhode Island",
    "New Jersey",
    "New Mexico",
    "New Hampshire",
    "Good Morning",
    "Good Afternoon",
    "Thank You",
    "Best Regards",
    "Kind Regards",
    "Last Name",
    "First Name",
    "Additional Last Name",
    "Customer Support",
    "Support Team",
    "Dear Sir",
    "Dear Madam",
}


def luhn_ok(value):
    digits = [int(ch) for ch in value if ch.isdigit()]
    if len(digits) < 13 or len(digits) > 19:
        return False
    checksum = 0
    parity = len(digits) % 2
    for index, digit in enumerate(digits):
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def longest_luhn_span(text, start, end):
    """Return offsets of the longest 13-19 digit Luhn run inside text[start:end].

    The run is a contiguous digit sequence. Spaces and dashes between those
    digits stay inside the span, and the offsets point at the original text.
    """
    positions = [index for index in range(start, end) if text[index].isdigit()]
    count = len(positions)
    if count < 13:
        return None
    for length in range(min(19, count), 12, -1):
        for offset in range(count - length + 1):
            first = positions[offset]
            last = positions[offset + length - 1]
            chunk = text[first : last + 1]
            if any(not (char.isdigit() or char in " -") for char in chunk):
                continue
            if luhn_ok(chunk):
                return first, last + 1
    return None


def _span_from_match(match, label):
    if match.lastindex:
        start, end = match.start(1), match.end(1)
    else:
        start, end = match.start(), match.end()
    while start < end and match.string[start].isspace():
        start += 1
    while end > start and match.string[end - 1] in " \t.,;:":
        end -= 1
    if start >= end:
        return None
    return {"start": start, "end": end, "label": label}


def _overlaps(span, taken):
    for other in taken:
        if span["start"] < other["end"] and other["start"] < span["end"]:
            return True
    return False


def _looks_like_phone(text):
    digits = sum(ch.isdigit() for ch in text)
    if digits == 0:
        words = re.findall(rf"\b(?:{DIGIT_WORD})\b", text, flags=re.IGNORECASE)
        return len(words) >= 7
    return 7 <= digits <= 15


def find_spans(text):
    found = []
    for label, pattern in PATTERNS:
        for match in pattern.finditer(text):
            span = _span_from_match(match, label)
            if span is None:
                continue
            value = text[span["start"] : span["end"]]
            if label == "FINANCIAL" and pattern.pattern.startswith(r"\b(?:\d"):
                trimmed = longest_luhn_span(text, span["start"], span["end"])
                if trimmed is None:
                    continue
                span["start"], span["end"] = trimmed
                value = text[span["start"] : span["end"]]
            if label in {"FINANCIAL", "ID_NUMBER"} and not any(ch.isdigit() for ch in value):
                continue
            if label == "PHONE" and re.fullmatch(r"\d{1,2}[/-]\d{1,2}[/-]\d{2,4}", value):
                continue
            if label == "PHONE" and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
                continue
            if label == "PHONE" and not _looks_like_phone(value):
                continue
            if label == "USERNAME" and value.lower() in {
                "on", "is", "the", "name", "ticket", "a", "an", "for", "to",
            }:
                continue
            if label == "NAME" and value in NAME_STOP:
                continue
            if label == "NAME" and value.split()[0] in {
                "The",
                "This",
                "That",
                "These",
                "Those",
                "Please",
                "Subject",
                "Ticket",
                "Support",
                "Monday",
                "Tuesday",
                "Wednesday",
                "Thursday",
                "Friday",
                "Saturday",
                "Sunday",
            }:
                continue
            if _overlaps(span, found):
                continue
            found.append(span)
    found.sort(key=lambda item: (item["start"], item["end"]))
    return found


def redact(text, spans=None):
    if spans is None:
        spans = find_spans(text)
    pieces = []
    cursor = 0
    for span in sorted(spans, key=lambda item: item["start"]):
        if span["start"] < cursor:
            continue
        pieces.append(text[cursor : span["start"]])
        pieces.append(f"[{span['label']}]")
        cursor = span["end"]
    pieces.append(text[cursor:])
    return "".join(pieces)


if __name__ == "__main__":
    sample = (
        "Please email Jane Doe at jane.doe@example.com or call 415-555-0134 "
        "on March 4, 2024. She lives at 18 Oak Street, Springfield, IL 62704."
    )
    for span in find_spans(sample):
        print(span["label"], repr(sample[span["start"] : span["end"]]))
    print(redact(sample))
