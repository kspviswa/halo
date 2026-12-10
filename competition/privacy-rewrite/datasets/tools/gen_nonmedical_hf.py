#!/usr/bin/env python3
"""Generate the non-medical held-out PII set with HF Inference.

One model call per passage. The model writes prose with three placeholders inside
parentheses, mid-sentence; the builder swaps the placeholders for real values and
removes the parenthetical chunks to get the clean target. Offsets are computed from
segments, never by searching the string.

    python3 tools/gen_nonmedical_hf.py --limit 5 --out /tmp/smoke.jsonl
    python3 tools/gen_nonmedical_hf.py --out data/eval/heldout_nonmedical.jsonl

Resumable: rows already in the output file are skipped by uid.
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from prw.values import ValuePool  # noqa: E402

MODEL = "Qwen/Qwen2.5-72B-Instruct"
FALLBACK_MODEL = "microsoft/phi-4"
TARGET_ROWS = 1000
SEED = 207

# ---------------------------------------------------------------- topics

TOPIC_SPECS = [
    ("workplace", 150, "an internal workplace note, a handover message or an HR memo"),
    ("customer_support", 150, "a customer support ticket or an agent's reply to one"),
    ("email_thread", 150, "a short personal email in a thread between two people"),
    ("rental", 100, "a message about renting a flat, moving house or fixing something in it"),
    ("banking", 100, "a note about a bank account, a payment or a card problem"),
    ("travel", 100, "a travel booking confirmation or a message about a trip"),
    ("online_security", 100, "an account security notice or a message about a login problem"),
    ("school", 75, "a message from a school about a pupil, a class or an event"),
    ("community", 75, "a note from a club, a sports team or a neighbourhood group"),
]

TOPIC_LABELS = {
    "workplace": ["first_name", "last_name", "email", "employee_id", "phone_number",
                  "occupation", "company_name", "user_name", "customer_id", "date_of_birth"],
    "customer_support": ["first_name", "last_name", "email", "phone_number", "customer_id",
                         "user_name", "account_number", "credit_debit_card", "ipv4",
                         "device_identifier", "api_key", "postcode", "street_address", "city"],
    "email_thread": ["first_name", "last_name", "email", "phone_number", "company_name",
                     "street_address", "city", "postcode", "user_name"],
    "rental": ["first_name", "last_name", "email", "phone_number", "street_address", "city",
               "postcode", "account_number", "bank_routing_number", "license_plate",
               "vehicle_identifier"],
    "banking": ["first_name", "last_name", "account_number", "bank_routing_number",
                "credit_debit_card", "cvv", "pin", "ssn", "tax_id", "date_of_birth",
                "phone_number", "email", "street_address", "postcode", "swift_bic"],
    "travel": ["first_name", "last_name", "email", "phone_number", "national_id",
               "date_of_birth", "street_address", "city", "country", "postcode",
               "credit_debit_card", "license_plate"],
    "online_security": ["email", "user_name", "password", "api_key", "ipv4", "ipv6",
                        "mac_address", "device_identifier", "http_cookie", "url",
                        "phone_number", "unique_id"],
    "school": ["first_name", "last_name", "email", "phone_number", "date_of_birth",
               "street_address", "city", "postcode", "education_level",
               "certificate_license_number"],
    "community": ["first_name", "last_name", "email", "phone_number", "street_address",
                  "city", "postcode", "occupation", "date_of_birth", "vehicle_identifier",
                  "license_plate"],
}

LABEL_DESC = {
    "account_number": "an account number",
    "age": "an age",
    "api_key": "an API key",
    "bank_routing_number": "a bank routing number",
    "biometric_identifier": "a biometric identifier",
    "blood_type": "a blood type",
    "certificate_license_number": "a licence number",
    "city": "a town",
    "company_name": "a company name",
    "coordinate": "a map coordinate",
    "country": "a country",
    "county": "a county",
    "credit_debit_card": "a card number",
    "customer_id": "a customer reference",
    "cvv": "a card security code",
    "date": "a date",
    "date_of_birth": "a date of birth",
    "date_time": "a date and time",
    "device_identifier": "a device identifier",
    "education_level": "a level of education",
    "email": "an email address",
    "employee_id": "an employee number",
    "employment_status": "an employment status",
    "fax_number": "a fax number",
    "first_name": "a first name",
    "gender": "a gender",
    "health_plan_beneficiary_number": "a health plan number",
    "http_cookie": "a cookie value",
    "ipv4": "an IP address",
    "ipv6": "an IP address",
    "language": "a language",
    "last_name": "a surname",
    "license_plate": "a licence plate",
    "mac_address": "a hardware address",
    "medical_record_number": "a record number",
    "national_id": "a national identity number",
    "occupation": "a job title",
    "password": "a password",
    "phone_number": "a phone number",
    "pin": "a PIN",
    "political_view": "a political affiliation",
    "postcode": "a postal code",
    "race_ethnicity": "an ethnicity",
    "religious_belief": "a religious belief",
    "sexuality": "a sexuality",
    "ssn": "a social security number",
    "state": "a state or province",
    "street_address": "a street address",
    "swift_bic": "a bank identifier",
    "tax_id": "a tax identifier",
    "time": "a time",
    "unique_id": "a unique reference",
    "url": "a web address",
    "user_name": "a username",
    "vehicle_identifier": "a vehicle identification number",
}

BANNED_CLINICAL = [
    "patient", "physician", "hospital", "clinic", "doctor", "nurse", "diagnos",
    "symptom", "treatment", "therapy", "dosage", "prescription", "surgery",
    "surgical", "lesion", "biopsy", "tumour", "tumor", "oncology", "cardiology",
    "ward", "admission", "admitted", "discharge", "medication", "syndrome",
    "pathology", "radiology", "prognosis", "comorbidity", "anaesthesia",
    "anesthesia", "suture", "incision", "medical", "medicine",
]

# Words the previous (templated) run leaned on. Instant reject.
BANNED_FILLER = {
    "opal", "harbor", "harbour", "lagoon", "zephyr", "umbra", "ember", "coral",
    "ivory", "quartz", "sage", "bravo", "birch", "willow", "maple", "cedar",
    "flint", "jade", "alpha", "delta", "keel", "shelf", "folder", "tag",
}

PLACEHOLDER_RE = re.compile(r"\{\{(\d)\}\}")
WORD_RE = re.compile(r"[A-Za-z']+")
SENT_END_RE = re.compile(r"[.!?]")


# ---------------------------------------------------------------- prompt

PROMPT = """Write one paragraph of plain English prose: {scene}.

Here is the shape I want, with placeholder text standing in for the three values:

    The new hire ({{1}}, {{2}}, {{3}}) started on the early shift and spent the first
    morning shadowing the shift lead before taking over the till.

Notice that the three values sit together inside one pair of parentheses, in the middle
of the first sentence, and that deleting those parentheses leaves a complete sentence.

Rules, all of them mandatory:
- Between 70 and 95 words. Three to six sentences. One paragraph.
- No digits at all. Do not spell out numbers either.
- No proper nouns. No names of people, places, companies, months or days. The only
  capitalised words allowed are the first word of a sentence and the pronoun I.
- Do not mention medicine, hospitals, doctors, patients, illness, injury or treatment.
- Use each of these exactly once: {p1}, {p2} and {p3}. They stand for {d1}, {d2} and
  {d3} respectively.
- Put all three placeholders inside ONE pair of parentheses, together, separated by
  commas, or split them across two pairs. Either way each pair of parentheses must sit
  in the middle of a sentence.
- The parentheses must never be the first thing in the paragraph and never within the
  last ten words. Not in a list, not in a heading, not in their own sentence.
- Deleting every pair of parentheses must leave a paragraph that still reads as
  complete, natural English.
- Do not use the words: {filler}.

Return only the paragraph, nothing else."""


# ---------------------------------------------------------------- helpers

def load_done(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            done.add(json.loads(line)["uid"])
        except Exception:
            continue
    return done


def value_ok(label: str, value: str) -> bool:
    """Drop form headings, label echoes and absurdly long strings."""
    if not value or len(value) > 70:
        return False
    low = value.lower()
    if label.replace("_", " ") in low or label.split("_")[0] in low.split():
        return False
    if re.match(r"^\d+\.\d+\s", value):          # "1.4 Occupation"
        return False
    if "n/a" in low or low in {"unknown", "none", "null"}:
        return False
    if value.count(".") > 3 and len(value) < 20:
        return False
    return True


def capitalised_tokens_ok(text: str) -> bool:
    """Every capitalised token is sentence-initial or the pronoun I."""
    for m in re.finditer(r"[A-Za-z][A-Za-z']*", text):
        w = m.group(0)
        if not w[0].isupper():
            continue
        if w == "I" or w.startswith("I'"):
            continue
        before = text[: m.start()].rstrip()
        if not before or before[-1] in ".!?:":
            continue
        return False
    return True


def find_chunks(text: str) -> list[tuple[int, int]]:
    """Return (start, end) of each parenthetical group holding a placeholder."""
    spans: list[tuple[int, int]] = []
    for m in PLACEHOLDER_RE.finditer(text):
        # innermost '(' before, ')' after
        left = text.rfind("(", 0, m.start())
        right = text.find(")", m.end())
        if left == -1 or right == -1:
            return []
        if text.rfind(")", 0, m.start()) > left:   # already closed
            return []
        spans.append((left, right + 1))
    return sorted(set(spans))


def build_row(uid: str, topic: str, raw: str, values) -> dict | None:
    """Turn model output + three values into a row, or None if it fails a rule."""
    text = " ".join(raw.split())
    if text.startswith('"') and text.endswith('"'):
        text = text[1:-1].strip()

    holes = PLACEHOLDER_RE.findall(text)
    if sorted(holes) != ["1", "2", "3"]:
        return None

    chunks = find_chunks(text)
    if not chunks:
        return None
    # chunks must not overlap
    for a, b in zip(chunks, chunks[1:]):
        if b[0] < a[1]:
            return None

    # every placeholder must be inside some chunk
    for m in PLACEHOLDER_RE.finditer(text):
        if not any(a <= m.start() < b for a, b in chunks):
            return None

    # position rule: not in the first 5 words, not in the last 8
    words_before = len(WORD_RE.findall(text[: chunks[0][0]]))
    words_after = len(WORD_RE.findall(text[chunks[-1][1]:]))
    if words_before < 5 or words_after < 8:
        return None

    # build target by deleting each chunk plus one adjacent space
    pieces: list[str] = []
    spans: list[dict] = []
    cursor = 0
    for a, b in chunks:
        start = a
        if start > 0 and text[start - 1] == " ":
            start -= 1
        pieces.append(text[cursor:start])
        hole = text[a:b]
        spans.append({"chunk": hole, "start": start, "end": b})
        cursor = b
    pieces.append(text[cursor:])
    target = "".join(pieces)
    target = re.sub(r"\s+", " ", target).strip()
    target = re.sub(r"\s+([.,;:!?])", r"\1", target)

    if not target or "(" in target or ")" in target:
        return None
    if PLACEHOLDER_RE.search(target):
        return None
    if re.search(r"\d", target):
        return None
    if not capitalised_tokens_ok(target):
        return None
    low = target.lower()
    if any(w in low for w in BANNED_CLINICAL):
        return None
    if any(w in set(WORD_RE.findall(low)) for w in BANNED_FILLER):
        return None
    n_words = len(WORD_RE.findall(target))
    if not 65 <= n_words <= 100:
        return None
    if len(SENT_END_RE.findall(target)) < 3:
        return None

    # splice values into the chunks, in order of appearance
    ordered = sorted(
        ((m.start(), int(m.group(1))) for m in PLACEHOLDER_RE.finditer(text)),
    )
    replacement = {n: v for n, v in zip([1, 2, 3], values)}
    input_parts: list[str] = []
    insertions: list[dict] = []
    cursor = 0
    for pos, num in ordered:
        input_parts.append(text[cursor:pos])
        val = replacement[num]
        insertions.append({"label": val.label, "value": val.value, "pos": len("".join(input_parts))})
        input_parts.append(val.value)
        cursor = pos + 4
    input_parts.append(text[cursor:])
    input_text = "".join(input_parts)
    input_text = re.sub(r"\s+", " ", input_text).strip()

    # verify by deletion: removing each value must give back the target
    for ins in insertions:
        if input_text[ins["pos"]: ins["pos"] + len(ins["value"])] != ins["value"]:
            return None
        if ins["value"].lower() in low:
            return None

    # recompute spans against the final input (whitespace collapsed above)
    out_ins = []
    for ins in insertions:
        val = ins["value"]
        out_ins.append({
            "label": ins["label"],
            "value": val,
            "span": val,
            "offset": ins["pos"],
        })

    # check the deletion property on the final strings
    rebuilt = input_text
    for ins in sorted(out_ins, key=lambda x: -x["offset"]):
        rebuilt = rebuilt[: ins["offset"]] + rebuilt[ins["offset"] + len(ins["span"]):]
    rebuilt = re.sub(r"\s+", " ", rebuilt).strip()
    rebuilt = re.sub(r"\s+([.,;:!?])", r"\1", rebuilt)
    if rebuilt != target:
        return None

    return {
        "uid": uid,
        "split": "val",
        "target": target,
        "input": input_text,
        "insertions": out_ins,
        "model": "hf/" + MODEL,
        "source_doc": f"nonmedical/{topic}/{uid.rsplit('_', 1)[-1]}",
    }


# ---------------------------------------------------------------- generation

def make_client():
    from huggingface_hub import InferenceClient
    return InferenceClient()


class LabelDraw:
    """Thread-safe per-label draw from the filtered pool."""

    def __init__(self, pool):
        from prw.values import Value
        self._Value = Value
        self.by_label = pool.by_label
        self._pos = {label: 0 for label in self.by_label}
        self._lock = threading.Lock()

    def take(self, label: str):
        with self._lock:
            values = self.by_label.get(label) or []
            pos = self._pos.get(label, 0)
            if pos >= len(values):
                return None
            self._pos[label] = pos + 1
            return self._Value(label=label, value=values[pos])


def generate_one(idx: int, topic: str, scene: str, labels, draw, client) -> dict | None:
    uid = f"NM_{topic}_{idx:04d}"
    vals = []
    for label in labels:
        v = draw.take(label)
        if v is None:
            return None
        vals.append(v)

    desc = [LABEL_DESC.get(v.label, v.label.replace("_", " ")) for v in vals]
    prompt = PROMPT.format(
        scene=scene,
        p1="{{1}}", p2="{{2}}", p3="{{3}}",
        d1=desc[0], d2=desc[1], d3=desc[2],
        filler=", ".join(sorted(list(BANNED_FILLER))[:12]),
    )

    for attempt in range(4):
        try:
            r = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=320,
                temperature=1.0 + 0.1 * attempt,
            )
            raw = r.choices[0].message.content or ""
        except Exception as exc:
            msg = str(exc)
            if "429" in msg or "rate" in msg.lower():
                time.sleep(4 * (attempt + 1))
                continue
            return None
        row = build_row(uid, topic, raw, vals)
        if row:
            return row
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "eval" / "heldout_nonmedical.jsonl"))
    ap.add_argument("--limit", type=int, default=TARGET_ROWS)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = load_done(out)
    print(f"already done: {len(done)}", flush=True)

    pool = ValuePool(value_predicate=value_ok)
    draw = LabelDraw(pool)
    client = make_client()

    # deterministic schedule
    schedule: list[tuple[str, str, list[str], int]] = []
    counter = {t: 0 for t, _, _ in TOPIC_SPECS}
    for topic, quota, scene in TOPIC_SPECS:
        for _ in range(quota):
            counter[topic] += 1
            uid = f"NM_{topic}_{counter[topic]:04d}"
            if uid in done:
                continue
            rng = random.Random(SEED * 100003 + counter[topic])
            labels = rng.sample(TOPIC_LABELS[topic], 3)
            schedule.append((topic, scene, labels, counter[topic]))

    schedule.sort(key=lambda x: (x[0], x[3]))
    schedule = schedule[: args.limit]

    lock = threading.Lock()
    written = 0
    failed = 0
    t0 = time.time()

    def work(item):
        topic, scene, labels, idx = item
        return generate_one(idx, topic, scene, labels, draw, client)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(work, it): it for it in schedule}
        for fut in as_completed(futures):
            row = fut.result()
            with lock:
                if row:
                    with out.open("a") as fh:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                    written += 1
                else:
                    failed += 1
                total = written + len(done)
                if (written + failed) % 25 == 0:
                    print(f"{total}/{TARGET_ROWS} rows, {failed} rejected, "
                          f"{time.time() - t0:.0f}s", flush=True)

    print(f"done: wrote {written}, rejected {failed}, total {written + len(done)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
