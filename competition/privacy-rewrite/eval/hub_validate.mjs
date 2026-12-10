/* One-shot Hub load + generate for each shipped dtype. Fresh process proof.

   node hub_validate.mjs [repo]

   Prints per dtype: file size (from sizes.json), load seconds, first 80 chars
   of a short rewrite. Exits non-zero if any dtype yields empty or blank text.
*/

import { AutoTokenizer, AutoModelForCausalLM } from "@huggingface/transformers";

const repo = process.argv[2] || "kspviswaphd/anamika-0.6b-onnx";
const passage =
  "Rewrite so no personal detail survives: Dr. Anita Rao of Toronto saw patient " +
  "MRN 48291 on 2024-03-12 at 14 Queen St.";
const SYSTEM =
  "You rewrite a passage so that no personal detail survives. Remove every name, " +
  "number, address, date and any combination that could single out one person. " +
  "Keep the meaning and the prose. Return only the rewritten passage.";

const sizesResp = await fetch(`https://huggingface.co/${repo}/resolve/main/sizes.json`, {
  headers: process.env.HF_TOKEN ? { Authorization: `Bearer ${process.env.HF_TOKEN}` } : {},
});
const sizes = await sizesResp.json();

const dtypes = [
  { dtype: "fp16", file: "model_fp16.onnx" },
  { dtype: "q8", file: "model_quantized.onnx" },
  { dtype: "q4f16", file: "model_q4f16.onnx" },
];

let failed = 0;
for (const { dtype, file } of dtypes) {
  const mb = sizes[file];
  const t0 = Date.now();
  const tok = await AutoTokenizer.from_pretrained(repo);
  const lm = await AutoModelForCausalLM.from_pretrained(repo, { dtype });
  const load_s = ((Date.now() - t0) / 1000).toFixed(1);

  const prompt = tok.apply_chat_template(
    [{ role: "system", content: SYSTEM }, { role: "user", content: passage }],
    { tokenize: false, add_generation_prompt: true, enable_thinking: false },
  );
  const enc = tok(prompt);
  const promptLen = enc.input_ids.dims[1];
  const out = await lm.generate({ ...enc, max_new_tokens: 96, do_sample: false });
  const newIds = out.tolist()[0].slice(promptLen);
  const text = tok.decode(newIds, { skip_special_tokens: true }).trim();
  const preview = text.slice(0, 80).replace(/\s+/g, " ");
  console.log(JSON.stringify({ dtype, size_mb: mb, load_s: Number(load_s), preview, n_chars: text.length }));
  if (!text || text.length < 10) {
    console.error(`FAIL ${dtype}: empty or too short`);
    failed++;
  }
}
if (failed) process.exit(1);
console.log("hub-validate ok");
