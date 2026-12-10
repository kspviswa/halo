"""Generate the non-medical PII eval set.

Two model calls per row:

1. write a clean passage of everyday prose;
2. insert three real identifier values into it, changing nothing else.

The second call is the one the clinical set used, and it is where the model learned to
append a sentence instead of inserting. So the result is checked mechanically: every
value must appear exactly once, the edit distance must stay small, and no value may sit
in the last twelve tokens. A row that fails is thrown away, not repaired.

Resumable: rows already in the output file are kept, and their uids are skipped.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from prw.values import load_values  # noqa: E402
from tools.nonmedical import prose_failures, similarity  # noqa: E402

OUT_PATH = ROOT / "data" / "eval" / "heldout_nonmedical.jsonl"
MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
MODEL_TAG = f"hf/{MODEL}"
ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"
TARGET_ROWS = 1000
MAX_ATTEMPTS = 14
WORKERS = 8
MAX_SIMILARITY = 0.40
PREFIX_TOKENS = 6
MAX_EDIT_RATIO = 0.25
TAIL_TOKENS = 12

TOPICS: List[Tuple[str, int]] = [
    ("workplace", 150),
    ("customer_support", 150),
    ("personal_email", 150),
    ("housing", 100),
    ("banking", 100),
    ("travel", 100),
    ("online_account", 100),
    ("education", 75),
    ("community", 75),
]

TOPIC_BRIEF = {
    "workplace": "an internal work note, a message to a manager, or a note about a shift, "
    "a request, a handover or a team process",
    "customer_support": "a support ticket or a reply to one, about an order, a delivery, "
    "a refund, a login problem or a broken item",
    "personal_email": "a personal email between two people about plans, a favour, a "
    "catch-up or something that went wrong",
    "housing": "a note about renting, moving, a repair, a viewing or a neighbour",
    "banking": "a message to a bank or a note about a payment, a card, a transfer or a "
    "statement",
    "travel": "a booking confirmation, an itinerary note or a message about a trip, a "
    "delay or a change of plan",
    "online_account": "a security notice or a message about an account, a password, a "
    "subscription or a device",
    "education": "a note from a course, a class, an assignment, an enrolment or a "
    "teacher",
    "community": "a note about a club, a team, a league, a rota or a local event",
}

GROUPS: Dict[str, Tuple[str, Tuple[str, ...]]] = {
    "person": ("a person's name", ("first_name", "last_name")),
    "email": ("an email address", ("email",)),
    "phone": ("a phone number", ("phone_number", "fax_number")),
    "address": ("a street address", ("street_address",)),
    "city": ("a town or city", ("city",)),
    "postcode": ("a postal code", ("postcode",)),
    "date": ("a calendar date", ("date_of_birth", "date")),
    "account": (
        "an account, customer or record number",
        ("account_number", "customer_id", "employee_id", "medical_record_number"),
    ),
    "national": (
        "a government identification number",
        ("ssn", "national_id", "tax_id", "certificate_license_number"),
    ),
    "card": ("a payment card number", ("credit_debit_card",)),
    "login": ("a username", ("user_name",)),
    "secret": ("a password", ("password",)),
    "company": ("a company name", ("company_name",)),
    "job": ("a job title", ("occupation",)),
    "vehicle": ("a vehicle registration number", ("license_plate",)),
    "device": ("a device or network identifier", ("device_identifier", "mac_address", "ipv4")),
    "plan": ("a health plan or insurance number", ("health_plan_beneficiary_number",)),
    "trait": (
        "a personal detail such as a language or a work status",
        ("language", "employment_status", "gender"),
    ),
}

# Two housing slots keep regenerating the same opening line at temperature 0, so they are
# given a distinct opening to start from.
FORCED_OPENINGS: Dict[Tuple[str, int], str] = {
    ("housing", 27): "the landlord still has not fixed the boiler",
    ("housing", 86): "the mould behind the kitchen cupboard",
}

FORMS = (
    "a note left for the next person on duty",
    "a reply in an ongoing thread",
    "a message to a colleague who asked for an update",
    "a short memo that someone will read tomorrow",
    "a message typed quickly on a phone",
    "a follow-up to a conversation from earlier",
    "a complaint written after the fact",
    "an explanation of what happened and what to do next",
)

WRITE_SYSTEM = """You write short passages of plain English for a dataset of everyday writing.

Every rule below is mandatory:
- Length: 72 to 95 words. Aim for 82.
- No digits anywhere. Do not use number words as a substitute either; just avoid counting.
- No proper nouns. No names of people, places, companies, brands, products, months or weekdays. The only capital letters allowed are the first letter of a sentence and the word I.
- No medical or clinical vocabulary. No patients, hospitals, doctors, symptoms, treatments or diagnoses.
- Write the way a real person writes in that situation. Concrete, specific, a little uneven. Not marketing copy.
- No headings, no bullet points, no labels, no title.
- Do not describe what you are doing. Do not mention the dataset.
- Do not include placeholders, brackets or blank fields. Write finished prose.
- Never open with a formula. These are all banned: "I wanted to flag", "I need to flag", "Quick note", "Just a note", "I am writing to", "Writing to let you know", "I just wanted to". Start somewhere else entirely: in the middle of the situation, with the thing that went wrong, with a question, or with a detail.

Output the passage and nothing else."""

INSERT_SYSTEM = """You edit a passage to add personal details. You are given a passage and three
values with a description of each.

Rules, all mandatory:
- Insert each value into an existing sentence. Never add a new sentence. Never append
  anything at the end of the passage.
- Change nothing else. Every other word stays exactly where it is, in the same order and
  the same form. No rewording, no paraphrase, no added filler.
- Insert the value where that kind of detail would naturally sit: after a verb, after a
  preposition, or as an aside between commas.
- The value must sit INSIDE the sentence, never at its end. At least three more words of
  the original sentence must follow the value before the sentence's full stop. Putting a
  comma and then the value just before the full stop is forbidden.
- Every value needs a short lead-in that says what it is, so the sentence still makes
  sense to a reader who has never seen the value. Use two or three words: "email", "at",
  "on", "card", "account number", "postal code", "username", "reference", "registered
  to". A person's name may stand as a comma aside instead, with no lead-in.
- Spread the three values through the passage. Do not put two of them close together, and
  do not put more than one in the final sentence.
- Each value appears exactly once. All three must appear.
- Keep the punctuation of the surrounding sentence correct.

Worked example.
Passage: "The van left at noon. We found the box behind the desk."
Bad: "The van left at noon. We found the box behind the desk, reference 4451."
Good: "The van left at noon. We found the box, reference 4451, behind the desk."
The good version puts the value in the middle, with the rest of the sentence continuing
after it.

Output the edited passage and nothing else. No explanation, no quotes, no list of changes."""


# ---------------------------------------------------------------- values


def _looks_like_junk(label: str, value: str) -> bool:
    v = value.strip()
    if not v or len(v) < 2 or len(v) > 45:
        return True
    if v.lower() == label or v.lower().replace(" ", "_") == label:
        return True
    if "_" in v or "{{" in v or "}}" in v:
        return True
    if re.match(r"^\d+(\.\d+)*\s+[A-Za-z]", v):
        return True
    if v.count("@") > 1:
        return True
    digits = sum(c.isdigit() for c in v)
    if label in {"first_name", "last_name", "city", "company_name", "occupation", "language"}:
        if digits:
            return True
        if label != "company_name" and len(v) < 3:
            return True
        if v.isupper() and len(v) > 3:
            return True
        if label in {"first_name", "last_name"} and any(c.isupper() for c in v[1:]):
            return True
        if label in {"first_name", "last_name"} and len(v) > 14:
            return True
    if label == "email" and "@" not in v:
        return True
    if label in {"phone_number", "fax_number"} and digits < 7:
        return True
    if label in {"ssn", "national_id", "tax_id"} and digits < 8:
        return True
    if label == "credit_debit_card" and digits < 12:
        return True
    if label == "street_address" and digits < 1:
        return True
    if label == "occupation" and ("." in v or len(v.split()) > 6):
        return True
    if label in {"date", "date_of_birth"}:
        if "#" in v or "00/00" in v or not re.search(r"\d", v):
            return True
    return False


class ValueIndex:
    def __init__(self, by_label: Dict[str, List[str]]) -> None:
        self.by_label: Dict[str, List[str]] = {}
        for label, values in by_label.items():
            keep = [v for v in values if not _looks_like_junk(label, v)]
            if keep:
                self.by_label[label] = keep
        self.cursor: Dict[str, int] = {k: 0 for k in self.by_label}
        self.lock = threading.Lock()

    def next_for(self, labels: Sequence[str]) -> Tuple[str, str]:
        with self.lock:
            for label in labels:
                pool = self.by_label.get(label)
                if not pool:
                    continue
                i = self.cursor[label] % len(pool)
                self.cursor[label] = i + 1
                return label, pool[i]
        raise RuntimeError(f"no values for {labels}")

    def missing(self) -> List[str]:
        return [g for g in GROUPS if not any(l in self.by_label for l in GROUPS[g][1])]


def _token() -> str:
    path = Path.home() / ".cache" / "huggingface" / "token"
    if path.exists():
        return path.read_text().strip()
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        raise SystemExit("no HF token")
    return tok


class Client:
    def __init__(self) -> None:
        self.token = _token()
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.lock = threading.Lock()

    def complete(self, system: str, user: str, temperature: float) -> str:
        body = {
            "model": MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": 500,
            "temperature": temperature,
            "reasoning": {"effort": "none"},
        }
        req = urllib.request.Request(
            ROUTER_URL,
            data=json.dumps(body).encode(),
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
            },
        )
        last: Optional[Exception] = None
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    data = json.loads(resp.read())
                usage = data.get("usage", {})
                with self.lock:
                    self.calls += 1
                    self.prompt_tokens += usage.get("prompt_tokens", 0)
                    self.completion_tokens += usage.get("completion_tokens", 0)
                return data["choices"][0]["message"]["content"].strip()
            except Exception as exc:  # noqa: BLE001
                last = exc
                time.sleep(2 + 3 * attempt)
        raise RuntimeError(f"model call failed: {last}")


def clean(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```[a-z]*\n?|```$", "", text).strip()
    text = text.strip("\"'").strip()
    text = re.sub(r"\s+", " ", text)
    return text


# ---------------------------------------------------------------- checks


WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'@._:/-]*")


def tokens(text: str) -> List[str]:
    return WORD_RE.findall(text)


def edit_distance(a: Sequence[str], b: Sequence[str], cap: int) -> int:
    """Levenshtein over tokens, early-abandoned once the cap is exceeded."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ta in enumerate(a, 1):
        cur = [i]
        best = i
        for j, tb in enumerate(b, 1):
            cost = 0 if ta == tb else 1
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            cur.append(v)
            if v < best:
                best = v
        if best > cap:
            return cap + 1
        prev = cur
    return prev[-1]


def locate(text: str, value: str) -> int:
    """Index of the single occurrence of value, or -1."""
    first = text.find(value)
    if first < 0:
        return -1
    if text.find(value, first + 1) >= 0:
        return -2
    return first


def span_for(text: str, value: str, offset: int) -> Tuple[str, int]:
    """The value plus any wrapping punctuation, and the span's own start offset."""
    start, end = offset, offset + len(value)
    if start >= 2 and text[start - 2 : start] == ", " and text[end : end + 1] == ",":
        return text[start - 2 : end + 1], start - 2
    if start >= 2 and text[start - 2 : start] == " (" and text[end : end + 1] == ")":
        return text[start - 2 : end + 1], start - 2
    return value, start


def sentence_around(text: str, offset: int) -> str:
    """The sentence containing offset, by splitting on terminal punctuation."""
    starts = [0] + [m.end() for m in re.finditer(r"[.!?]\s+", text)]
    ends = [m.start() for m in re.finditer(r"[.!?]\s+", text)] + [len(text)]
    for s, e in zip(starts, ends):
        if s <= offset < e:
            return text[s:e]
    return text


def split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


def sentence_index(text: str, offset: int) -> int:
    for i, sentence in enumerate(split_sentences(text)):
        if offset < len(sentence) + 1:
            return i
        offset -= len(sentence) + 1
    return -1


MIN_TAIL_WORDS = 3


def sentence_bounds(text: str, offset: int) -> Tuple[int, int]:
    starts = [0] + [m.end() for m in re.finditer(r"[.!?]\s+", text)]
    ends = [m.start() for m in re.finditer(r"[.!?]\s+", text)] + [len(text)]
    for s, e in zip(starts, ends):
        if s <= offset < e:
            return s, e
    return 0, len(text)


def placement_failures(filled: str, values: Sequence[Tuple[str, str]]) -> List[str]:
    """A value tacked on just before a full stop is a splice, not an insertion."""
    out: List[str] = []
    for label, value in values:
        off = locate(filled, value)
        if off < 0:
            continue
        span, span_off = span_for(filled, value, off)
        _s, e = sentence_bounds(filled, span_off)
        tail = filled[span_off + len(span) : e]
        n = len(tokens(tail))
        if n < MIN_TAIL_WORDS:
            out.append(f"{label} sits at the end of its sentence ({n} words after it)")
    return out


def insert_failures(
    clean_text: str,
    filled: str,
    values: Sequence[Tuple[str, str]],
    slots: Sequence[int],
) -> List[str]:
    out: List[str] = []
    for label, value in values:
        if locate(filled, value) < 0:
            out.append(f"{label} value missing or repeated")
    if out:
        return out

    a, b = tokens(clean_text), tokens(filled)
    cap = int(MAX_EDIT_RATIO * len(a)) + 6
    dist = edit_distance(a, b, cap)
    if dist > cap:
        out.append(f"edit distance {dist} over cap {cap}")

    # Each value must land in the sentence it was assigned to. That spreads them out
    # and keeps the last sentence clean, so "delete the final sentence" cannot work.
    for (label, value), want in zip(values, slots):
        got = sentence_index(filled, locate(filled, value))
        if got != want:
            out.append(f"{label} landed in sentence {got}, expected {want}")

    if "  " in filled:
        out.append("double space")
    if re.search(r"\s+[,.;:!?]", filled):
        out.append("space before punctuation")
    return out


def build_row(
    client: Client,
    index: ValueIndex,
    rng: random.Random,
    topic: str,
    seq: int,
    forced_opening: Optional[str] = None,
) -> dict:
    brief = TOPIC_BRIEF[topic]
    uid = f"NM_{topic}_{seq:04d}"
    reasons: List[str] = []

    for attempt in range(MAX_ATTEMPTS):
        nudge = ""
        if reasons:
            nudge = (
                "\n\nYour previous attempt was rejected for: "
                + "; ".join(reasons)
                + ". Write a completely different passage."
            )
        form = rng.choice(FORMS)
        opening_rule = (
            f'Begin the passage with exactly these words: "{forced_opening}".\n'
            if forced_opening
            else ""
        )
        user = (
            f"Write one passage: {brief}.\n"
            f"Shape it as {form}.\n"
            f"{opening_rule}"
            f"Variation {rng.randint(1000, 9999)}: make the situation, the speaker and the "
            f"wording unlike any other passage.{nudge}"
        )
        passage = clean(
            client.complete(WRITE_SYSTEM, user, temperature=1.0 if attempt == 0 else 1.15)
        )
        problems = prose_failures(passage)
        if forced_opening and not passage.lower().startswith(forced_opening.lower()[:24]):
            problems = [f"must begin with {forced_opening!r}"]
        if problems:
            reasons = problems
            continue

        groups = rng.sample(sorted(GROUPS), 3)
        values = [index.next_for(GROUPS[g][1]) for g in groups]
        if any(v.lower() in passage.lower() for _l, v in values):
            reasons = ["value already present in passage"]
            continue

        sentences = split_sentences(passage)
        if len(sentences) < 5:
            reasons = [f"only {len(sentences)} sentences"]
            continue
        slots = sorted(rng.sample(range(len(sentences) - 1), 3))
        numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sentences))
        slot_lines = "\n".join(
            f"- value {i + 1} ({GROUPS[g][0]}): {v}  ->  insert it into sentence {slots[i] + 1}"
            for i, (g, (_l, v)) in enumerate(zip(groups, values))
        )
        insert_user = (
            f"PASSAGE, one sentence per line:\n{numbered}\n\n"
            f"VALUES TO INSERT:\n{slot_lines}\n\n"
            "Return the whole passage with the three values inserted. Keep the sentence "
            "order and the sentence count exactly as given."
        )
        filled = clean(
            client.complete(INSERT_SYSTEM, insert_user, temperature=0.3 if attempt == 0 else 0.6)
        )
        bad = insert_failures(passage, filled, values, slots)
        bad += placement_failures(filled, values)
        if bad:
            reasons = bad
            continue

        insertions = []
        for label, value in values:
            off = locate(filled, value)
            span, span_off = span_for(filled, value, off)
            insertions.append(
                {"label": label, "value": value, "span": span, "offset": span_off}
            )
        insertions.sort(key=lambda i: i["offset"])

        return {
            "uid": uid,
            "split": "val",
            "target": passage,
            "input": filled,
            "insertions": insertions,
            "model": MODEL_TAG,
            "source_doc": f"nonmedical/{topic}/{seq:04d}",
        }

    raise RuntimeError(f"{uid}: gave up after {MAX_ATTEMPTS} attempts ({reasons})")


def reinsert_row(client: Client, row: dict, attempts: int = 5) -> Tuple[Optional[dict], str]:
    """Re-run the insert step on an existing passage, keeping its values and slots."""
    passage = row["target"]
    ins = sorted(row["insertions"], key=lambda i: i["offset"])
    values = [(i["label"], i["value"]) for i in ins]
    slots = [sentence_index(row["input"], i["offset"]) for i in ins]
    if -1 in slots or len(set(slots)) != len(slots):
        return None, "could not recover slots"

    sentences = split_sentences(passage)
    numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sentences))
    slot_lines = "\n".join(
        f"- value {i + 1} ({label}): {value}  ->  insert it into sentence {slots[i] + 1}"
        for i, (label, value) in enumerate(values)
    )
    insert_user = (
        f"PASSAGE, one sentence per line:\n{numbered}\n\n"
        f"VALUES TO INSERT:\n{slot_lines}\n\n"
        "Return the whole passage with the three values inserted. Keep the sentence "
        "order and the sentence count exactly as given."
    )

    reasons: List[str] = []
    for attempt in range(attempts):
        temp = 0.3 + 0.2 * attempt
        nudge = ""
        if reasons:
            nudge = (
                "\n\nThe previous attempt was rejected: "
                + "; ".join(reasons)
                + ". Fix exactly that. Any value that ended up near a full stop must move "
                "to an earlier position in its sentence."
            )
        filled = clean(
            client.complete(INSERT_SYSTEM, insert_user + nudge, temperature=temp)
        )
        bad = insert_failures(passage, filled, values, slots)
        bad += placement_failures(filled, values)
        if bad:
            reasons = bad
            continue
        new_ins = []
        for label, value in values:
            off = locate(filled, value)
            span, span_off = span_for(filled, value, off)
            new_ins.append(
                {"label": label, "value": value, "span": span, "offset": span_off}
            )
        new_ins.sort(key=lambda i: i["offset"])
        out = dict(row)
        out["input"] = filled
        out["insertions"] = new_ins
        return out, ""
    return None, "; ".join(reasons)


def load_existing(path: Path) -> List[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def opening(text: str, n: int = PREFIX_TOKENS) -> Tuple[str, ...]:
    return tuple(t.lower() for t in re.findall(r"[A-Za-z']+", text))[:n]


def reinsert_main(args: argparse.Namespace) -> int:
    rows = load_existing(args.out)
    if getattr(args, "only_bad", False):
        rows = [
            r
            for r in rows
            if placement_failures(r["input"], [(i["label"], i["value"]) for i in r["insertions"]])
        ]
    print(f"rows to reinsert: {len(rows)}", flush=True)
    client = Client()
    started = time.time()
    kept = 0
    failed: List[str] = []
    out_rows: List[dict] = [None] * len(rows)  # type: ignore[list-item]

    def task(pair: Tuple[int, dict]) -> Tuple[int, Optional[dict], str]:
        idx, row = pair
        return idx, *reinsert_row(client, row)

    with ThreadPoolExecutor(args.workers) as ex:
        futures = [ex.submit(task, (i, r)) for i, r in enumerate(rows)]
        for fut in as_completed(futures):
            idx, new_row, why = fut.result()
            if new_row is None:
                failed.append(f"{rows[idx]['uid']}: {why}")
                out_rows[idx] = rows[idx]
            else:
                kept += 1
                out_rows[idx] = new_row
            done = kept + len(failed)
            if done % 50 == 0:
                rate = done / max(1e-9, time.time() - started)
                print(f"  {done}/{len(rows)} {rate * 60:.1f}/min calls={client.calls}", flush=True)

    if getattr(args, "only_bad", False):
        patched = {r["uid"]: r for r in out_rows}
        full = load_existing(args.out)
        out_rows = [patched.get(r["uid"], r) for r in full]

    tmp = args.out.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in out_rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(args.out)

    print(
        f"\nrewritten: {kept}/{len(rows)}\n"
        f"kept old version: {len(failed)}\n"
        f"model calls: {client.calls}\n"
        f"tokens: {client.prompt_tokens} in / {client.completion_tokens} out\n"
        f"elapsed: {(time.time() - started) / 60:.1f} min",
        flush=True,
    )
    for line in failed[:20]:
        print(f"  FAIL {line}", flush=True)
    return 0 if not failed else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=TARGET_ROWS)
    ap.add_argument("--out", type=Path, default=OUT_PATH)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument(
        "--only-bad",
        action="store_true",
        help="with --reinsert, touch only rows whose values sit at a sentence end",
    )
    ap.add_argument(
        "--reinsert",
        action="store_true",
        help="re-run only the insert step on existing rows, in place",
    )
    args = ap.parse_args(argv)

    args.out.parent.mkdir(parents=True, exist_ok=True)

    if args.reinsert:
        return reinsert_main(args)

    existing = load_existing(args.out)
    have = {r["uid"] for r in existing}
    print(f"existing rows: {len(existing)}", flush=True)

    by_label, _counts = load_values()
    index = ValueIndex(by_label)
    missing = index.missing()
    if missing:
        raise SystemExit(f"groups with no usable values: {missing}")

    client = Client()

    work: List[Tuple[str, int]] = []
    for topic, quota in TOPICS:
        for seq in range(1, quota + 1):
            uid = f"NM_{topic}_{seq:04d}"
            if uid not in have:
                work.append((topic, seq))
    work = work[: max(0, args.limit - len(existing))]
    print(f"to generate: {len(work)}", flush=True)

    accepted = list(existing)
    targets = [r["target"] for r in existing]
    openings = {opening(r["target"]) for r in existing}
    lock = threading.Lock()
    done = 0
    rejected = 0
    started = time.time()

    def task(item: Tuple[str, int]) -> dict:
        topic, seq = item
        local_rng = random.Random(f"{args.seed}:{topic}:{seq}")
        return build_row(
            client, index, local_rng, topic, seq, FORCED_OPENINGS.get((topic, seq))
        )

    with args.out.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(args.workers) as ex:
        futures = {ex.submit(task, item): item for item in work}
        for fut in as_completed(futures):
            topic, seq = futures[fut]
            try:
                row = fut.result()
            except Exception as exc:  # noqa: BLE001
                rejected += 1
                print(f"  REJECT {topic}/{seq}: {exc}", flush=True)
                continue

            with lock:
                if opening(row["target"]) in openings:
                    rejected += 1
                    print(f"  DUP-OPENING {topic}/{seq}: {' '.join(opening(row['target']))}", flush=True)
                    continue
                near = max((similarity(row["target"], t) for t in targets), default=0.0)
                if near > MAX_SIMILARITY:
                    rejected += 1
                    print(f"  DUP-TEXT {topic}/{seq}: similarity {near:.2f}", flush=True)
                    continue
                openings.add(opening(row["target"]))
                targets.append(row["target"])
                accepted.append(row)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                fh.flush()
                done += 1

            if done % 25 == 0:
                rate = done / max(1e-9, time.time() - started)
                print(
                    f"  {done}/{len(work)} written, {rejected} rejected, "
                    f"{rate * 60:.1f}/min, calls={client.calls}",
                    flush=True,
                )

    print(
        f"\nrows on disk: {len(accepted)}\n"
        f"rejected: {rejected}\n"
        f"model calls: {client.calls}\n"
        f"tokens: {client.prompt_tokens} in / {client.completion_tokens} out\n"
        f"elapsed: {(time.time() - started) / 60:.1f} min",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
