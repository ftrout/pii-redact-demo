"""Generate synthetic PII examples with recorded character spans."""

import random
import re

from faker import Faker

DIGIT_WORDS = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
]

LANDMARKS = [
    "the corner shop",
    "the old bakery",
    "the bus stop",
    "the pharmacy",
    "the church hall",
    "the railway bridge",
    "the red postbox",
    "the community centre",
]

# At least 200 varied templates. Placeholders are filled with Faker values.
TEMPLATES = [
    "Please ask {name} to confirm the booking before Friday.",
    "I spoke with {name} yesterday about the delayed parcel.",
    "Can {name} join the review if the room is free?",
    "Thanks, {name}, for sending the notes after the call.",
    "The ticket was opened by {name} and still needs an owner.",
    "If {name} replies, forward the message to the duty desk.",
    "We should wait until {name} signs off on the draft.",
    "Nobody told {name} that the appointment had moved.",
    "After lunch, {name} left a voicemail about the invoice.",
    "Could you check whether {name} is still on the visitor list?",
    "The form lists {name} as the emergency contact.",
    "I think {name} already collected the spare keys.",
    "Send a reminder to {name} and copy the team inbox.",
    "During standup, {name} mentioned a problem with payroll.",
    "Please welcome {name} when they arrive at reception.",
    "The complaint from {name} needs a written reply.",
    "Ask {name} to bring photo identification to the desk.",
    "I left the folder with {name} near the side entrance.",
    "Has {name} approved the travel request yet?",
    "The note says {name} will cover the evening shift.",
    "Hi, this is {name}. I need help resetting access.",
    "Good morning, {name} here, following up on my earlier chat.",
    "Hey, {name} asked me to pass along the new address.",
    "Just checking in: {name} still has not received the code.",
    "Support ticket: caller {name} cannot open the portal.",
    "Chat log: {name} said the package was left with a neighbour.",
    "Internal note: spoke to {name} about a billing mismatch.",
    "Meeting note: {name} will send the signed page tomorrow.",
    "Visitor form: host is {name}, arrival after noon.",
    "Email draft: Dear team, {name} requested a copy of the receipt.",
    "Please email {email} with the confirmation number.",
    "The reply should go to {email} rather than the shared inbox.",
    "I wrote to {email} and have not heard back.",
    "Forward the invoice to {email} before close of business.",
    "Contact address on file is {email}.",
    "If the bounce continues, try {email} instead.",
    "She asked us to use {email} for appointment reminders.",
    "The signup used {email} and a temporary password.",
    "Drop the files at {email} when the export finishes.",
    "A copy was sent to {email} by mistake.",
    "Call {phone} if the courier cannot find the entrance.",
    "The callback number given was {phone}.",
    "Reach the duty manager on {phone} after six.",
    "They left {phone} as the best number for updates.",
    "Please text {phone} when the order is ready.",
    "The switchboard transferred me from {phone}.",
    "Home phone recorded as {phone} on the intake sheet.",
    "Mobile listed as {phone} beside the signature.",
    "If unanswered, try {phone} and leave a short message.",
    "The old card shows {phone} in the margin.",
    "You can ring me on {phone_odd} this afternoon.",
    "Best number is {phone_odd}, though it sometimes drops.",
    "They wrote {phone_odd} on the back of the envelope.",
    "Try {phone_odd} if the main line is busy.",
    "The handwritten slip says {phone_odd}.",
    "Customer typed {phone_odd} into the comment box.",
    "I saved {phone_odd} under the family contact.",
    "Please use {phone_odd} for the weekend callback.",
    "The number was dictated as {phone_words}.",
    "She spelled the phone number out as {phone_words}.",
    "He said to call {phone_words} after the meeting.",
    "The voicemail repeated {phone_words} twice.",
    "Write down {phone_words} and read it back to me.",
    "I only caught {phone_words} before the line cut out.",
    "The caller gave {phone_words} very slowly.",
    "Note in the margin: ring {phone_words}.",
    "Please deliver to {address} and ask for a signature.",
    "The registered address is {address}.",
    "Send the letter to {address} by recorded post.",
    "Billing address entered as {address}.",
    "The parcel should arrive at {address} on Tuesday.",
    "They moved the account to {address} last month.",
    "Site visit scheduled at {address}.",
    "Return the device to {address} in the original box.",
    "The lease lists {address} as the correspondence address.",
    "Courier notes mention {address} and a gate code.",
    "I am staying at {address_informal} until the repairs finish.",
    "Drop the keys at {address_informal}, the side door is usually open.",
    "They live at {address_informal}, just past the corner.",
    "Meet me at {address_informal} if the office is closed.",
    "The note says leave it at {address_informal}.",
    "We posted the form to {address_informal} last week.",
    "Home for now is {address_informal}, no flat number.",
    "Please find {address_informal} and knock twice.",
    "The directions end at {address_informal}.",
    "She described the place as {address_informal}.",
    "The appointment is on {date} at the front desk.",
    "Please reply by {date} if you still need the documents.",
    "The incident happened on {date} during the evening shift.",
    "Coverage starts {date} according to the letter.",
    "We booked the room for {date}.",
    "The receipt is dated {date}.",
    "Follow up on {date} if payment has not arrived.",
    "The badge expires on {date}.",
    "They asked to reschedule from {date} to the following week.",
    "Born on {date}, according to the intake form.",
    "The identity card number is {id_number}.",
    "Please quote {id_number} when you call back.",
    "Passport reference recorded as {id_number}.",
    "Driver licence shown as {id_number} on the copy.",
    "The national insurance style id is {id_number}.",
    "Member id {id_number} does not match the surname.",
    "Enter {id_number} in the verification box.",
    "The scan shows id {id_number} beside the photo.",
    "Case file cites document {id_number}.",
    "Verification failed for {id_number}.",
    "Charge the card {financial} and send the receipt.",
    "The account number on the form is {financial}.",
    "Please refund to {financial} if the item is returned.",
    "Bank details include {financial}.",
    "The transfer used {financial} as the destination.",
    "Card ending was written in full as {financial}.",
    "Payroll deposited to {financial}.",
    "The invoice asks for payment to {financial}.",
    "They typed {financial} into the billing page.",
    "Keep {financial} off the shared spreadsheet.",
    "The forum post was written by {username}.",
    "Login name on the ticket is {username}.",
    "Please mention {username} in the handover note.",
    "The handle {username} requested a password reset.",
    "Chat display name is {username}.",
    "The account {username} uploaded the attachment.",
    "Moderator note: warn {username} about the duplicate post.",
    "Profile {username} is linked to the support case.",
    "Reply to {username} in the same thread.",
    "The export lists {username} as the author.",
    "Hi {name}, please send the signed form to {email}.",
    "Hello, {name} asked me to confirm {phone} is still current.",
    "Dear support, I am {name} and my email is {email}.",
    "Ticket from {name}: callback on {phone} after {date}.",
    "Note: {name} lives at {address} and prefers email.",
    "Chat: {name} said the parcel should go to {address_informal}.",
    "Form entry: {name}, {email}, {phone}.",
    "Please update {name} at {email} before {date}.",
    "The visitor {name} can be reached on {phone_odd}.",
    "Reminder for {name}: appointment on {date} at {address}.",
    "Support summary: {name} reported a charge on {financial}.",
    "Account recovery for {username} should go to {email}.",
    "The caller {name} spelled the number as {phone_words}.",
    "Handover: {name} left id {id_number} at reception.",
    "Please tell {name} that {username} already replied.",
    "Invoice for {name} should be sent to {address}.",
    "Message from {name}: use {email} and do not call.",
    "The note from {name} includes {phone} and {date}.",
    "Check with {name} whether {financial} is the right account.",
    "Case opened by {name} on {date} from {email}.",
    "I met {name} near {address_informal} on {date}.",
    "Forward {name}'s request to {email} and keep {phone} private.",
    "The roster lists {name} with username {username}.",
    "Please verify {id_number} for {name} before {date}.",
    "Refund {name} to {financial} and confirm by {email}.",
    "Subject: address change. Body: {name} now lives at {address}.",
    "Subject: missing parcel. Body: call {name} on {phone}.",
    "Subject: login issue. Body: user {username} cannot sign in.",
    "Subject: payment query. Body: card {financial} was declined.",
    "Subject: appointment. Body: see {name} on {date}.",
    "Chat 14:02: {name} wrote that the code went to {email}.",
    "Chat 09:18: can you ring {phone_odd} and ask for {name}?",
    "Chat 16:40: leave the envelope at {address_informal}.",
    "Chat 11:05: the number is {phone_words}, please repeat it.",
    "Chat 18:22: {username} says the invoice is wrong.",
    "Ticket 4821: {name} cannot access mail sent to {email}.",
    "Ticket 4822: delivery failed at {address}.",
    "Ticket 4823: caller gave {phone} and asked for a manager.",
    "Ticket 4824: document {id_number} was uploaded twice.",
    "Ticket 4825: charge on {financial} is not recognised.",
    "Note to file: {name} confirmed the date {date}.",
    "Note to file: address given informally as {address_informal}.",
    "Note to file: phone dictated as {phone_words}.",
    "Note to file: username {username} matches the old ticket.",
    "Note to file: id {id_number} was checked against the scan.",
    "Form: full name {name}; contact email {email}.",
    "Form: phone {phone}; preferred date {date}.",
    "Form: address {address}; post to this location.",
    "Form: account {financial}; name on account {name}.",
    "Form: username {username}; recovery email {email}.",
    "Please have {name} review the draft that {name2} started.",
    "Both {name} and {name2} should receive the calendar invite.",
    "If {name} is away, ask {name2} to approve the change.",
    "The handover from {name} to {name2} happens on {date}.",
    "Copy {name} and {name2} when the report is ready.",
    "I will ask {name} whether {name2} still has the badge.",
    "The complaint names {name} and later mentions {name2}.",
    "Reception should expect {name}, accompanied by {name2}.",
    "Send one copy to {name} and another to {name2}.",
    "Neither {name} nor {name2} has signed the sheet.",
    "Following up with {name} after the call with {name2}.",
    "The email from {name} asks {name2} to confirm {email}.",
    "Please let {name} know that {name2} will call {phone}.",
    "Notes say {name} introduced {name2} to the new supplier.",
    "If the line is busy, {name} will try {name2} on {phone_odd}.",
    "The visitor log shows {name} arriving with {name2}.",
    "Ask {name2} to collect the parcel addressed to {name}.",
    "The shift note mentions {name} covering for {name2}.",
    "Both names, {name} and {name2}, appear on the booking.",
    "I left a message for {name} and later spoke to {name2}.",
    "Could {name} confirm the spelling that {name2} used?",
    "The minutes record {name} and {name2} as attendees.",
    "Please thank {name} for covering while {name2} was away.",
    "The shared folder was created by {name} for {name2}.",
    "Write to {email} or call {phone} if the date {date} slips.",
    "The packet includes {id_number}, {email}, and {phone}.",
    "Update the record with {address}, {phone}, and {email}.",
    "Payment from {financial} was confirmed on {date}.",
    "User {username} asked to change the email to {email}.",
    "The slip lists {phone_odd}, {date}, and {address_informal}.",
    "Read back {phone_words} and confirm the name {name}.",
    "Keep {financial} with the file for {name} until {date}.",
    "The export row has {username}, {email}, and {id_number}.",
    "Courier instruction: {address_informal}; phone {phone_words}.",
    "Hello team, {name} here. My number is {phone_odd}.",
    "Good afternoon, this is {name}. Please use {email}.",
    "Hi all, {name} asked whether {date} still works.",
    "Morning, {name} speaking. I live at {address_informal}.",
    "Thanks, {name}. I will email {email} once it ships.",
    "Sorry, {name} cannot take calls on {phone} today.",
    "Welcome, {name}. Your username is {username}.",
    "Regards, {name}. Reach me at {address} after {date}.",
    "Cheers, {name}. The account is {financial}.",
    "Best, {name}. My id for this case is {id_number}.",
    "The receptionist wrote {name} on a sticky note beside {phone}.",
    "A neighbour called {name} accepted the parcel for us.",
    "I overheard {name} giving {email} to the clerk.",
    "Someone named {name} left a card with {phone_odd} on it.",
    "The contractor {name} asked us to invoice {financial}.",
    "My colleague {name} will be at {address} on {date}.",
    "Our tenant {name} reported the fault from {phone}.",
    "The applicant {name} uploaded id {id_number} yesterday.",
    "A parent, {name}, asked for the letter to go to {address}.",
    "The volunteer {name} can be found through {username}.",
    "Please do not publish {email} or the number {phone}.",
    "The spreadsheet still contains {financial} in column C.",
    "Remove {address} from the public notice before Friday.",
    "The screenshot shows {username} and the date {date}.",
    "Do not read {id_number} aloud in the open office.",
    "The draft still names {name} in the second paragraph.",
    "Mask {phone_words} if this note is forwarded.",
    "The map pin is not enough; the note also gives {address_informal}.",
    "A printed label still shows {address} and {name}.",
    "The backup contact is {name2}, reachable at {email}.",
    "If you cannot reach {name}, try {name2} on {phone}.",
    "The second signatory is {name2}, id {id_number}.",
    "Copy {name2} at {email} when {name} replies.",
    "The emergency contact {name2} lives at {address_informal}.",
    "Ask {name2} to confirm the card {financial}.",
    "The alternate login is {username}, owned by {name2}.",
    "Leave the spare set with {name2} at {address}.",
    "The witness statement names {name2} and the date {date}.",
    "Please ring {name2} on {phone_odd} before noon.",
]


def _digits(rng, count):
    return "".join(str(rng.randint(0, 9)) for _ in range(count))


def _phone_standard(fake, rng):
    digits = _digits(rng, 10)
    style = rng.choice(["dash", "dots", "parens", "spaces", "plain", "intl"])
    if style == "dash":
        return f"{digits[:3]}-{digits[3:6]}-{digits[6:]}"
    if style == "dots":
        return f"{digits[:3]}.{digits[3:6]}.{digits[6:]}"
    if style == "parens":
        return f"({digits[:3]}) {digits[3:6]}-{digits[6:]}"
    if style == "spaces":
        return f"{digits[:3]} {digits[3:6]} {digits[6:]}"
    if style == "intl":
        return f"+1 {digits[:3]} {digits[3:6]} {digits[6:]}"
    return digits


def _phone_odd(fake, rng):
    digits = _digits(rng, 10)
    style = rng.choice(["slash", "mixed", "ext", "grouped", "country"])
    if style == "slash":
        return f"{digits[:3]}/{digits[3:6]}/{digits[6:]}"
    if style == "mixed":
        return f"{digits[:3]}.{digits[3:6]} {digits[6:]}"
    if style == "ext":
        return f"({digits[:3]}){digits[3:6]}-{digits[6:]} ext. {rng.randint(10, 99)}"
    if style == "grouped":
        return f"{digits[:2]} {digits[2:5]} {digits[5:8]} {digits[8:]}"
    return f"+44 {digits[:4]} {digits[4:7]} {digits[7:]}"


def _phone_words(fake, rng):
    digits = _digits(rng, 10)
    words = [DIGIT_WORDS[int(digit)] for digit in digits]
    style = rng.choice(["spaces", "commas", "groups"])
    if style == "commas":
        return ", ".join(words)
    if style == "groups":
        return (
            " ".join(words[:3])
            + ", "
            + " ".join(words[3:6])
            + ", "
            + " ".join(words[6:])
        )
    return " ".join(words)


def _formal_address(fake, rng):
    return f"{fake.building_number()} {fake.street_name()}, {fake.city()}, {fake.state_abbr()} {fake.postcode()}"


def _informal_address(fake, rng):
    landmark = rng.choice(LANDMARKS)
    style = rng.choice(["past", "behind", "opposite", "near", "up"])
    street = fake.street_name()
    city = fake.city()
    if style == "past":
        return f"the house just past {landmark} on {street}, {city}"
    if style == "behind":
        return f"behind {landmark}, {street}, {city}"
    if style == "opposite":
        return f"opposite {landmark} on {street} in {city}"
    if style == "near":
        return f"near {landmark}, {street}, {city}"
    return f"up the hill from {landmark}, {street}, {city}"


def _date_value(fake, rng):
    value = fake.date_between(start_date="-8y", end_date="+2y")
    style = rng.choice(["iso", "us", "long", "short"])
    if style == "iso":
        return value.isoformat()
    if style == "us":
        return value.strftime("%m/%d/%Y")
    if style == "long":
        return value.strftime("%B %d, %Y")
    return value.strftime("%d %b %Y")


def _id_number(fake, rng):
    style = rng.choice(["ssn", "passport", "licence", "member"])
    if style == "ssn":
        return fake.ssn()
    if style == "passport":
        return fake.bothify("??######").upper()
    if style == "licence":
        return fake.bothify("?###-####-####").upper()
    return fake.bothify("ID-########")


def _financial(fake, rng):
    style = rng.choice(["card", "iban", "account", "routing"])
    if style == "card":
        return fake.credit_card_number()
    if style == "iban":
        return fake.iban()
    if style == "account":
        return fake.bban()
    return f"{_digits(rng, 9)} / {_digits(rng, 10)}"


def _username(fake, rng):
    handle = fake.user_name()
    if rng.random() < 0.55:
        return "@" + handle
    return handle


def _name(fake, rng):
    if rng.random() < 0.25:
        return f"{fake.prefix()} {fake.name()}"
    if rng.random() < 0.2:
        return fake.first_name()
    return fake.name()


VALUE_BUILDERS = {
    "name": ("NAME", _name),
    "name2": ("NAME", _name),
    "email": ("EMAIL", lambda fake, rng: fake.email()),
    "phone": ("PHONE", _phone_standard),
    "phone_odd": ("PHONE", _phone_odd),
    "phone_words": ("PHONE", _phone_words),
    "address": ("ADDRESS", _formal_address),
    "address_informal": ("ADDRESS", _informal_address),
    "date": ("DATE", _date_value),
    "id_number": ("ID_NUMBER", _id_number),
    "financial": ("FINANCIAL", _financial),
    "username": ("USERNAME", _username),
}

PLACEHOLDER = re.compile(r"\{([a-z0-9_]+)\}")


def render_template(template, fake, rng):
    parts = []
    spans = []
    cursor = 0
    length = 0
    for match in PLACEHOLDER.finditer(template):
        literal = template[cursor : match.start()]
        parts.append(literal)
        length += len(literal)
        key = match.group(1)
        label, builder = VALUE_BUILDERS[key]
        value = str(builder(fake, rng)).strip()
        start = length
        parts.append(value)
        length += len(value)
        spans.append({"start": start, "end": length, "label": label})
        cursor = match.end()
    tail = template[cursor:]
    parts.append(tail)
    text = "".join(parts)
    for span in spans:
        if text[span["start"] : span["end"]] == "":
            raise ValueError("empty synthetic span")
    return text, spans


def generate_synthetic(count=3000, seed=42):
    if len(TEMPLATES) < 200:
        raise RuntimeError(f"need at least 200 templates, found {len(TEMPLATES)}")
    rng = random.Random(seed)
    fake = Faker(["en_US", "en_GB"])
    fake.seed_instance(seed)
    rows = []
    for index in range(count):
        template_index = index % len(TEMPLATES)
        template = TEMPLATES[template_index]
        text, spans = render_template(template, fake, rng)
        rows.append(
            {
                "id": f"syn-{index:04d}",
                "text": text,
                "spans": spans,
                "ignored_spans": [],
                "source": "synthetic",
                "template_id": template_index,
            }
        )
    rng.shuffle(rows)
    return rows


if __name__ == "__main__":
    print("templates", len(TEMPLATES))
    sample = generate_synthetic(3)
    for row in sample:
        print(row["text"])
        for span in row["spans"]:
            print(" ", span["label"], repr(row["text"][span["start"] : span["end"]]))
