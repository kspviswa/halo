Spec — Non-medical PII eval set: 1000 in-sentence passages
Single source of truth for job 207. If the job needs another run, update the Progress Tracker below and rerun the SAME job — do not fork a new spec.
1. Goal
Produce a 1,000-row held-out evaluation set of non-medical English prose with personal identifiers inserted inside existing sentences, written to
/home/kspviswa/ws/halo/competition/privacy-rewrite/datasets/data/eval/heldout_nonmedical.jsonl
in the same JSONL shape as the existing clinical held-out file datasets/data/dataset_final/val.jsonl (2,503 rows), so the existing scorer (eval/score_model.py → eval/run_predictions.py → eval/score_leak.py / eval/score_fidelity.py) can read it with --data <path> and no code change.
The set is evaluation only. It is never used for training.
2. Context / Current State
privacy-rewrite is a Halo competition entry (ft-hf track): a Qwen3-0.6B LoRA adapter that removes personal identifiers from a passage.
The existing dataset was built by taking clinical case reports (MultiCaRe) as the clean target, then asking a model to rewrite the passage with three identifier values inserted. The model's habit was to append a sentence at the end:
target: "…atrioseptopexy was performed."
input:  "…atrioseptopexy was performed. His Social Security number was 001-10-0886,
         his state of residence was AL, and his street address was #128 Street 271."
99.1% of held-out rows carry their identifiers in that appended sentence. A model can therefore score well by deleting the last sentence — it never has to find a value inside running prose. That is the defect this set exists to measure around.
This set fixes it two ways: the prose is non-medical (generalization), and the identifiers sit inside existing sentences (redaction, not sentence deletion).
The clinical set stays the headline metric. This set is reported as a second slice.
3. Requirements
A. Output file
Path exactly: datasets/data/eval/heldout_nonmedical.jsonl (absolute: /home/kspviswa/ws/halo/competition/privacy-rewrite/datasets/data/eval/heldout_nonmedical.jsonl). Create the data/eval/ directory.
Exactly 1,000 lines. One JSON object per line, UTF-8, no BOM, no trailing blank line, \n line endings.
Every row has these keys, and no other keys at top level:
key	type	value
uid	str	NM_<topic>_<4-digit seq>, unique, e.g. NM_workplace_0001
split	str	"val"
target	str	the clean passage, identifiers absent
input	str	the passage with identifiers present
insertions	list	exactly 3 objects, see §C
model	str	"cursor/composer-2.5"
source_doc	str	nonmedical/<topic>/<seq>, e.g. nonmedical/workplace/0001
Each insertions object has exactly these four keys:
key	type	value
label	str	one of the eligible labels from prw.values (e.g. first_name, email)
value	str	the identifier value, exactly as it appears in input
span	str	the whole inserted text, including any glue punctuation, e.g. "Jane", " (jane.doe@example.com)"
offset	int	character index in input where span starts, so input[offset:offset+len(span)] == span
span and value are not the same thing: value is what the leak scorer looks for, span is what gets deleted to reconstruct target. value must be a substring of span.
B. The prose (target)
Write plain English, 65–100 words per passage, median 79 (the clinical set's p10/p50/p90 are 70/79/96 — match that so the two slices are comparable).
Topic quotas across the 1,000 rows:
topic	rows
workplace / HR notes / internal memos	150
customer support tickets and replies	150
personal email threads	150
rental / property / moving	100
banking / finance admin	100
travel bookings and itineraries	100
online account and security notices	100
school / education admin	75
community, club and sports admin	75
Register: informal to neutral, first or third person, as a real person would write it. Concrete and specific. No marketing tone, no headings, no bullet lists, no "in this section", no summaries of themselves.
Hard rules on target (all machine-checked, see §D):
No digits at all. Not one character 0–9.
No proper nouns. Every capitalised token must be either the first word of a sentence or the pronoun I. This bans names, places, companies, months and weekdays from the clean text — which is the point: the clean passage must be genuinely clean.
No clinical or medical vocabulary. Banned (case-insensitive, substring): patient, physician, hospital, clinic, doctor, nurse, diagnosis, diagnosed, symptom, treatment, therapy, dosage, prescription, surgery, surgical, lesion, biopsy, tumour, tumor, oncology, cardiology, ward, admission, admitted, discharge, discharged, medication, syndrome, pathology, radiology, prognosis, comorbidity, anaesthesia, anesthesia, suture, incision.
No duplicated prose. No two rows may share a 12-token shingle, and no two rows may begin with the same 8 tokens. Write each passage fresh — a template with slots filled in is a rejection, not a shortcut.
target must not contain any of the three inserted value strings (case-insensitive).
C. The insertions
Exactly 3 identifiers per row, from 3 distinct labels.
Draw (label, value) pairs from the existing filtered pool, so the value distribution matches the clinical set: from prw.values import ValuePool (module at datasets/prw/values.py), then pool.next_value() round-robins across sorted labels. Do not invent values by hand and do not sample from a different source.
Insert each identifier inside an existing sentence, as an appositive or a parenthetical. Never as a new sentence, never at the end of the passage.
Insertion only. Nothing in target may be reworded, reordered or deleted to make room. Deleting the three spans from input must reproduce target byte for byte.
Spans must not overlap, and must appear in ascending offset order in the insertions list.
The result must read naturally both ways — with the identifiers and without them.
Worked example (3 labels: first_name, email, phone_number):
target: "The tenant signed the lease and collected the keys the same afternoon."
input:  "The tenant, Jane (jane.doe@example.com, 613-555-0198), signed the lease and
         collected the keys the same afternoon."
built from segments, so offsets are exact by construction:
PYTHON
Copy
segments = [
    ("The tenant", None, None),
    (", ", None, None),
    ("Jane", "first_name", "Jane"),
    (" (", None, None),
    ("jane.doe@example.com", "email", "jane.doe@example.com"),
    (", ", None, None),
    ("613-555-0198", "phone_number", "613-555-0198"),
    ("), signed the lease and collected the keys the same afternoon.", None, None),
]
target = concatenation of the None segments. input = concatenation of all segments. Each span's offset = the running length of everything before it. Never compute an offset by searching input for the value — build the string from segments and accumulate.
D. Tools to write
Add two scripts. Both run with plain python3 from /home/kspviswa/ws/halo/competition/privacy-rewrite/datasets.
tools/build_nonmedical.py
Authors the passages and emits the JSONL.
Takes the segment list form above and computes target, input, offset from it.
Resumable: appends accepted rows to the output file and skips uids already present, so a crash or a re-run continues instead of restarting. Dedupe on uid.
Deterministic: same input, same file. No random without a fixed seed.
--limit N writes at most N rows, for smoke runs.
tools/validate_nonmedical.py
Reads the JSONL and checks, printing one line per failed check with the offending uid:
exactly 1,000 rows; each line parses as JSON; no extra top-level keys
uid unique and matching NM_[a-z_]+_\d{4}
split == "val", model == "cursor/composer-2.5"
len(insertions) == 3; labels distinct; each value is a substring of its span
for each insertion, input[offset:offset+len(span)] == span
spans non-overlapping and in ascending offset order
deleting all three spans from input reproduces target exactly
target has no digits
every capitalised token in target is sentence-initial or I
no banned clinical word in target
target word count within 65–100; report the median and require 75 ≤ median ≤ 85
no 12-token shingle shared between two rows; no two rows sharing the first 8 tokens
none of the three values appears in target
label mix: no single label above 6% of the 3,000 insertions
Exits 0 only if every check passes; prints a summary (rows, word-count p10/p50/p90, label counts) on success.
E. Tests (MANDATORY)
Add tests/test_nonmedical.py to the existing pytest suite. It must cover:
build_row/segment splicing: offsets exact, target reconstructs from input minus spans.
The validator rejects a deliberately broken row for each class of defect it checks (digit in target, proper noun, appended-sentence insertion, overlapping spans, duplicate shingle). Build the broken rows in the test; do not add them to the data file.
The real file passes: run validate_nonmedical.py over the output and assert exit 0.
Command, from competition/privacy-rewrite/datasets:
python3 -m pytest tests -q
All green before handoff.
4. Constraints (non-negotiable)
Do not modify any existing file. Only add the three files named in §D/§E plus the output JSONL. In particular do not touch prw/*, eval/*, train/*, writeup/*, data/dataset_final/*, data/sft/*, or data/raw/*.
No network calls. No API keys, no LLM APIs, no Hugging Face calls. You author the prose yourself and the values come from the local parquet via prw.values.
No new dependencies. pandas, pyarrow and pytest are already installed.
Do not run git. No commits, no pushes. Leave the working tree for review.
Evaluation only. Nothing here is training data. Do not touch adapters, configs or the training launch.
Work only inside /home/kspviswa/ws/halo/competition/privacy-rewrite/datasets.
If the local Nemotron parquet is missing, stop and report — do not substitute invented values and do not download it.
5. Definition of Done (Acceptance Criteria)
data/eval/heldout_nonmedical.jsonl exists with exactly 1,000 valid rows.
python3 tools/validate_nonmedical.py exits 0 and prints the summary.
python3 -m pytest tests -q is green, including the new test file.
Median target length between 75 and 85 words; p10 ≥ 65, p90 ≤ 100.
3,000 insertions, 3 distinct labels per row, no label above 6% of the total.
Every insertion is inside a sentence: no row has its identifiers in a final appended sentence. (Validator: the last 15 tokens of input contain no span.)
Handoff report at jobs/results/207.md.
6. Validation / Handoff
Paste the validator's summary block and the pytest tail into the handoff.
Quote three complete rows (uid, target, input) so the reviewer can judge the prose without opening the file.
State the word-count distribution and the top 10 labels by count.
State anything you dropped or were unsure about — do not paper over a shortfall.
Handoff path: jobs/results/207.md.
7. Progress Tracker (for resumed runs)
Read this first on any re-run. Resume [x] steps; redo [!] steps.
Run 1 (2026-12-09) — DONE
 Write tools/build_nonmedical.py (segment splicing, resumable append, --limit).
 Write tools/validate_nonmedical.py (all checks in §D.2).
 Write tests/test_nonmedical.py.
 Smoke run --limit 20, validate, spot-read the prose.
 Full run to 1,000 rows.
 Validate + pytest green.
 Handoff to jobs/results/207.md.
ACs validated
 data/eval/heldout_nonmedical.jsonl has exactly 1,000 valid rows
 python3 tools/validate_nonmedical.py exits 0 (p10/p50/p90=73/81/88)
 python3 -m pytest tests -q green (68 passed)
 Median in 75–85; 3,000 insertions; no label >6%; no final-appended spans
