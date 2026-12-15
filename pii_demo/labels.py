"""Map ai4privacy labels onto the eight demo classes."""

from pii_demo import LABELS

SOURCE_TO_CLASS = {
    "GIVENNAME1": "NAME",
    "GIVENNAME2": "NAME",
    "LASTNAME1": "NAME",
    "LASTNAME2": "NAME",
    "LASTNAME3": "NAME",
    "TITLE": "NAME",
    "FIRSTNAME": "NAME",
    "MIDDLENAME": "NAME",
    "LASTNAME": "NAME",
    "PREFIX": "NAME",
    "EMAIL": "EMAIL",
    "TEL": "PHONE",
    "PHONENUMBER": "PHONE",
    "STREET": "ADDRESS",
    "CITY": "ADDRESS",
    "STATE": "ADDRESS",
    "COUNTRY": "ADDRESS",
    "POSTCODE": "ADDRESS",
    "ZIPCODE": "ADDRESS",
    "BUILDING": "ADDRESS",
    "BUILDINGNUMBER": "ADDRESS",
    "SECADDRESS": "ADDRESS",
    "SECONDARYADDRESS": "ADDRESS",
    "GEOCOORD": "ADDRESS",
    "DATE": "DATE",
    "BOD": "DATE",
    "DOB": "DATE",
    "TIME": "DATE",
    "DATEOFBIRTH": "DATE",
    "IDCARD": "ID_NUMBER",
    "IDCARDNUM": "ID_NUMBER",
    "PASSPORT": "ID_NUMBER",
    "PASSPORTNUM": "ID_NUMBER",
    "DRIVERLICENSE": "ID_NUMBER",
    "DRIVERLICENSENUM": "ID_NUMBER",
    "SOCIALNUMBER": "ID_NUMBER",
    "SOCIALNUM": "ID_NUMBER",
    "SSN": "ID_NUMBER",
    "TAXNUM": "ID_NUMBER",
    "USERNAME": "USERNAME",
    "CREDITCARDNUMBER": "FINANCIAL",
    "CREDITCARD": "FINANCIAL",
    "CARDISSUER": "FINANCIAL",
    "ACCOUNTNUM": "FINANCIAL",
    "ACCOUNTNUMBER": "FINANCIAL",
    "IBAN": "FINANCIAL",
    "BIC": "FINANCIAL",
    "PIN": "FINANCIAL",
    "CREDITCARDCVV": "FINANCIAL",
    "BITCOINADDRESS": "FINANCIAL",
    "ETHEREUMADDRESS": "FINANCIAL",
}

IGNORED_SOURCE_LABELS = {"PASS", "PASSWORD", "SEX", "GENDER", "IP", "IPV4", "IPV6"}


def collapse_label(source_label):
    if source_label in SOURCE_TO_CLASS:
        return SOURCE_TO_CLASS[source_label]
    upper = source_label.upper()
    if upper in SOURCE_TO_CLASS:
        return SOURCE_TO_CLASS[upper]
    financial_hints = (
        "CREDIT",
        "CARD",
        "ACCOUNT",
        "IBAN",
        "BIC",
        "BANK",
        "CVV",
        "SWIFT",
    )
    if any(hint in upper for hint in financial_hints):
        return "FINANCIAL"
    return None


def merge_adjacent_spans(text, spans):
    """Merge same-class spans separated only by whitespace."""
    cleaned = []
    for span in spans:
        start = int(span["start"])
        end = int(span["end"])
        label = span["label"]
        if label not in LABELS:
            continue
        if start < 0 or end > len(text) or start >= end:
            continue
        cleaned.append({"start": start, "end": end, "label": label})
    cleaned.sort(key=lambda item: (item["start"], item["end"]))

    merged = []
    for span in cleaned:
        if merged:
            prev = merged[-1]
            gap = text[prev["end"] : span["start"]]
            if (
                prev["label"] == span["label"]
                and span["start"] >= prev["end"]
                and gap.strip() == ""
            ):
                prev["end"] = max(prev["end"], span["end"])
                continue
        merged.append(dict(span))
    return merged


def collapse_privacy_mask(text, privacy_mask):
    spans = []
    ignored = []
    unknown = []
    for item in privacy_mask:
        source_label = item["label"]
        start = int(item["start"])
        end = int(item["end"])
        mapped = collapse_label(source_label)
        if mapped is None:
            if source_label in IGNORED_SOURCE_LABELS or source_label.upper() in IGNORED_SOURCE_LABELS:
                ignored.append({"start": start, "end": end, "label": source_label})
            else:
                unknown.append(source_label)
                ignored.append({"start": start, "end": end, "label": source_label})
            continue
        spans.append({"start": start, "end": end, "label": mapped})
    return merge_adjacent_spans(text, spans), ignored, unknown
