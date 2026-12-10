/* Generate rewrites for the held-out test split in the deployment runtime.

   node predict_onnx.mjs <repo-or-dir> <dtype> <out.jsonl> [limit] [batch]

   Runs the same graph and the same library the browser uses, through onnxruntime-node.
   Scoring the shipped artifact in the runtime that ships it is the point: a number from
   the PyTorch checkpoint proves nothing about the file a user downloads.

   Batched, left-padded generation. A single stream leaves most of the CPU idle between
   matmuls; a batch of 8-16 fills it. On GPU, batch 16 is the default.

   Env:
     DATA              path to heldout.jsonl (default /data/test.jsonl)
     DEVICE            "cpu" | "cuda" (default "cpu")
     MAX_NEW_TOKENS    decode budget (default 200)
     REQUIRE_CUDA      if "1", refuse to continue when CUDAExecutionProvider is absent
*/

import fs from "node:fs";
import { createRequire } from "node:module";
import { AutoTokenizer, AutoModelForCausalLM } from "@huggingface/transformers";

const require = createRequire(import.meta.url);
const ort = require("onnxruntime-node");

const [model, dtype = "q8", outPath = "predictions.jsonl", limit = "0", batchSize = "8"] =
  process.argv.slice(2);
const DATA = process.env.DATA ?? "/data/test.jsonl";
const DEVICE = process.env.DEVICE ?? "cpu";
const MAX_NEW_TOKENS = Number(process.env.MAX_NEW_TOKENS ?? "200");
const REQUIRE_CUDA = process.env.REQUIRE_CUDA === "1";

const SYSTEM =
  "You rewrite a passage so that no personal detail survives. Remove every name, " +
  "number, address, date and any combination that could single out one person. " +
  "Keep the meaning and the prose. Return only the rewritten passage.";

function sessionProviders() {
  // JS EP names are short ("cuda", "cpu"); Python ORT uses CUDAExecutionProvider.
  // Print both so a log grep for either spelling works.
  const backends = ort.listSupportedBackends().map((b) => b.name);
  return backends.map((n) => {
    if (n === "cuda") return "CUDAExecutionProvider";
    if (n === "cpu") return "CPUExecutionProvider";
    if (n === "dml") return "DmlExecutionProvider";
    if (n === "tensorrt") return "TensorrtExecutionProvider";
    return n;
  });
}

const providers = sessionProviders();
console.log(`ort backends: ${JSON.stringify(ort.listSupportedBackends())}`);
console.log(`session providers: ${JSON.stringify(providers)}`);
if (REQUIRE_CUDA && !providers.includes("CUDAExecutionProvider")) {
  console.error("CUDAExecutionProvider absent — refusing full run (fix image / "
    + "ONNXRUNTIME_NODE_INSTALL=cuda12 / device before paying for 2503 rows)");
  process.exit(1);
}
if (DEVICE === "cuda" && !providers.includes("CUDAExecutionProvider")) {
  console.error(`DEVICE=cuda but CUDAExecutionProvider is absent: ${JSON.stringify(providers)}`);
  process.exit(1);
}

const rows = fs.readFileSync(DATA, "utf8").trim().split("\n").map(JSON.parse);
const work = Number(limit) > 0 ? rows.slice(0, Number(limit)) : rows;

const t0 = Date.now();
const tokenizer = await AutoTokenizer.from_pretrained(model);
const generator = await AutoModelForCausalLM.from_pretrained(model, {
  dtype,
  device: DEVICE,
});
console.log(`loaded ${model} [${dtype}] device=${DEVICE} in ${((Date.now() - t0) / 1000).toFixed(1)}s`);

// Re-print providers after the session is built: a successful cuda load is the proof.
console.log(`session providers (post-load): ${JSON.stringify(sessionProviders())}`);
if (REQUIRE_CUDA && !sessionProviders().includes("CUDAExecutionProvider")) {
  console.error("CUDAExecutionProvider absent after load — refusing full run");
  process.exit(1);
}

const out = fs.openSync(outPath, "w");
let done = 0, tokens = 0;
const tStart = Date.now();

for (let start = 0; start < work.length; start += Number(batchSize)) {
  const chunk = work.slice(start, start + Number(batchSize));
  const prompts = chunk.map(r =>
    tokenizer.apply_chat_template(
      [{ role: "system", content: SYSTEM }, { role: "user", content: r.input }],
      { tokenize: false, add_generation_prompt: true, enable_thinking: false },
    ),
  );

  const enc = tokenizer(prompts, { padding: true });
  const promptLen = enc.input_ids.dims[1];

  // Held-out targets average ~81 words (p90 95, max 164). Viswa's call: max_new_tokens 200.
  // Match generation_config.json: both <|im_end|> and <|endoftext|>.
  // Note: transformers.js batched generate (batch>1) does not stop early — it always
  // runs max_new_tokens steps even after a sequence emits EOS. Prefer batch 1 for wall
  // clock; for batch>1 we still truncate at the first stop token for scoring.
  const stopIds = [tokenizer.eos_token_id, tokenizer.pad_token_id].filter((x) => x != null);
  const generated = await generator.generate({
    ...enc,
    max_new_tokens: MAX_NEW_TOKENS,
    do_sample: false,
    eos_token_id: stopIds,
  });

  const sequences = generated.tolist();
  let batchTok = 0;
  for (let i = 0; i < chunk.length; i++) {
    let newIds = sequences[i].slice(promptLen).map(Number);
    // Truncate at the first stop token so scored text and tok/s ignore post-EOS pads.
    let stop = -1;
    for (let j = 0; j < newIds.length; j++) {
      if (stopIds.includes(newIds[j])) { stop = j; break; }
    }
    if (stop >= 0) newIds = newIds.slice(0, stop);
    batchTok += newIds.length;
    tokens += newIds.length;
    const prediction = tokenizer.decode(newIds, { skip_special_tokens: true }).trim();
    fs.writeSync(out, JSON.stringify({
      uid: chunk[i].uid,
      input: chunk[i].input,
      gold: chunk[i].target,
      prediction,
      insertions: chunk[i].insertions,
    }) + "\n");
  }

  done += chunk.length;
  const elapsed = (Date.now() - tStart) / 1000;
  console.log(`${done}/${work.length}  ${(tokens / elapsed).toFixed(1)} tok/s  `
    + `batch_avg_new=${(batchTok / chunk.length).toFixed(0)}`);
}

fs.closeSync(out);
const total = (Date.now() - tStart) / 1000;
console.log(JSON.stringify({
  rows: work.length, dtype, device: DEVICE, max_new_tokens: MAX_NEW_TOKENS,
  seconds: +total.toFixed(1),
  tokens, tokens_per_s: +(tokens / total).toFixed(1), out: outPath,
  providers: sessionProviders(),
}, null, 1));
