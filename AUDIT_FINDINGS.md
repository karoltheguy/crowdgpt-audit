# CrowdGPT audit findings

Commits: client `c687e7b`, server `34ce013`. Labels and rules are in `AUDIT_PLAN.md`.
"C:" means `CrowdGPT/client.py`; "S:" means `CrowdGPT-Server/server.py`.
Everything here was read from the code. Nothing was run except simple arithmetic.

## Step 1: what really runs

### One default round, end to end

1. **Pool.** The server groups 2 compatible clients (S:1299) and gives the pool a new data chunk,
   a seed and a step count scaled to the smallest card's VRAM (`_activate_pool`, S:2412).
2. **Task.** The server sends batch 2, accumulation 8, base 500 micro-steps (S:1263-1265) and a
   sparse codec at 1/32 density (S:368-369), via `_build_task_payload` (S:2814).
3. **Weights.** Clients use Hugging Face only if its step equals the server's current step
   (S:3517). Otherwise they stream the current weights from the coordinator.
4. **Data.** Pool members read the same 10 MiB slice (C:4699) and draw the same seeded batches
   (C:4828-4829).
5. **Training.** Ordinary backprop with a fresh AdamW at lr 1e-4 each round (C:4748), gradient
   accumulation, clipping at 1.0 (C:4848), and a separate optimizer for the engram table.
6. **Delta.** The client uploads a SparseLoCo-style block (top 1/32, 2-bit values, error feedback
   kept between rounds) plus the changed engram rows.
7. **Check.** The server checks format, NaN/Inf, norm and reported loss on submission, then calls
   the pool cross-check (`_run_pool_cross_check`, S:2901).
8. **Merge.** Each pool is applied as soon as it completes (`"online"` mode, S:282, S:3246), with
   server lr 3.0 (S:1161), cosine decay, Nesterov-style outer momentum 0.9 (S:293), token
   weighting and a per-round weight budget of 1.0 (S:306).
9. **Publish.** Rounds last up to 3 hours (S:1171). Weights go to Hugging Face at round end if
   uploads are enabled.

In short: **the default is DiLoCo-style asynchronous local training with SparseLoCo-style
compression.** This is a recognized family of methods. Whether each part is implemented
correctly is for steps 2-7.

### Default settings

| Setting | Default | Source |
|---|---|---|
| Model | 657,787,392 base parameters + 350,000,640 engram parameters | S:386-420 |
| Inner batch | 2 x 2048 x 8 = 32,768 tokens | S:1263-1264 |
| 8 GB pool | 500 micro-steps, 63 optimizer steps, about 2.05 M tokens per client | S:2412 |
| 24 GB pool | 1500 micro-steps, 188 optimizer steps, about 6.14 M tokens per client | S:2412 |
| Delta without a partner | Applied at weight 0.5 | S:2481, S:2910 |
| Staleness limit | 64 server updates | S:345 |
| External held-out loss check | Off | S:1217 |

### What is default, opt-in or unused

| Part | Status |
|---|---|
| Backprop + AdamW, engram memory | Default |
| Sparse deltas with error feedback | Default, requested by the server |
| Online merge with outer momentum | Default |
| Dense deltas | Still accepted, then cut to the same 1/32 density (S:381) |
| SOLO, MOSAIC, DUST, ReLoRA | Opt-in via `CROWDGPT_PARADIGM` / `--paradigm` (C:3760) |
| MTP | Opt-in via `CROWDGPT_MTP_TOKENS` (C:3701) |
| `CROWDGPT_DILOCO_INNER` | Only reported to the server; does not change client training (C:4887) |
| Anchor step, external loss check | Server opt-in |
| `crowd_diloco.py`, `crowd_jepa.py`, `hivemind_bridge.py` | Not imported by `client.py` or `server.py` |
| Krum (`plan_round`) | Imported by the server but never called |
| `client_legacy.py`, `experiments/` | Not part of the default path |

### Findings

**1.1 CORRECT (default): the overall design is a recognized one.** Local AdamW steps, weight
deltas, and a server-side outer optimizer with momentum is the DiLoCo structure.

**1.2 CORRECT (default): new methods are isolated from the main run.** With no flags set, the
paradigm and MTP hooks return early and training is plain next-token backprop (C:3701, C:3760).

**1.3 CORRECT (default): pool members get the same work.** Same slice, seed, batch size and step
count, so their results are comparable (C:2852, C:4699, C:4828).

**1.4 CORRECT (default): run-size accounting is careful.** Pool weights use tokens, the round's
total weight is capped, and the token estimate survives a restart (S:299-333, S:5166-5194). The
comments record real failures that led to these safeguards.

**1.5 CORRECT (default): error feedback is kept between rounds** for the life of the client
process (`_SPARSE`, `_spk2_residual`). Correctness of the math is for step 5.

**1.6 PROBLEM (default): the cross-check does not reject outliers as shipped.**
- `CROWDGPT_CROSS_CHECK` defaults to `objective`, which needs a held-out evaluator. Nothing in
  either repo registers one: `set_replay_evaluator` (S:4926) has no caller.
- With no evaluator, the fallback is `"accept"` (S:353), so every readable delta is kept.
- The client README says the server "compares the 3 deltas of each pool, drops outliers"
  (`CrowdGPT/README.md:73`). That is not the default behaviour.
- In fairness: the server logs this loudly as UNVERIFIED (S:4973 onward), the reason is
  documented (the old distance check rejected honest clients), and NaN, norm, loss-plausibility,
  token and total-weight-norm checks still run. The old check can be enabled with
  `CROWDGPT_CROSS_CHECK=legacy`.
- Impact: rated in 6.7 (high for safety, none for honest training). It concerns protection from bad updates, not whether honest
  training works.

**1.7 PROBLEM (docs, medium): the READMEs describe an older configuration.**

| Topic | README | Code default |
|---|---|---|
| Accumulation | 32 (131,072-token batch) | 8 (32,768 tokens), S:1264 |
| Pool size | 3 | 2, S:1299 |
| When updates apply | End of round | When each pool completes, S:282 |
| Outlier threshold | 2.0 | 5.0, S:1269 (legacy check only) |
| `HF_TOKEN`, `CROWDGPT_ADMIN_SECRET` | Environment variables | Constants in `server.py`; the environment is not read (S:264, S:1226) |
| `CROWDGPT_CLIENT_OPTIM`, `_ENGRAM_LR`, `_GRAD_CLIP` | Client settings | Not read by `client.py` |

This makes the run hard to reproduce from the docs. It does not by itself make training wrong.

**1.8 PROBLEM (default, low): optimizer-step normalization is inactive.** The server can rescale
a delta by the optimizer steps it took (S:6731), and the README says clients report
`optimizerSteps`. `client.py` never sends it, so the scale is always 1.0. Impact is low because
pool members already run the same step count and pools are weighted by tokens.

**1.9 UNVERIFIED: what the live server runs.** Its constants and environment may differ, and
`data/rounds.jsonl` ends on 2026-11-09, before the current server code. Settled by asking the
operator for the live values and recent logs.
- **Update 2026-12-04: mostly settled.** The maintainer says no environment variables are set and every
  value is in the code, so the code defaults above are the live settings. The live public log agrees where
  it can be checked: server lr 2.99 (3.0 after decay), outer momentum 0.9, cross-check "unmeasured"
  (`public_log.json`, Hugging Face revision `9bf8031`). Still not proven: that the deployed file is exactly
  `34ce013`. At least the Hugging Face token must differ, since it is empty in the repo.

### Leads for later steps (questions, not findings)

- **Step 3:** fresh AdamW every round at constant 1e-4 with no warmup; effect of the final partial
  accumulation group (500 is not divisible by 8).
- **Step 4:** a pool uses up a whole chunk but reads only one 10 MiB slice (1,279 windows), sampled
  with replacement. A 24 GB pool draws 3,000 windows, about 2.3 per available window. A client
  comment says the server sizes the slice to the step budget, but S:2821 sends a fixed size. Need
  the real chunk size and how slices vary between epochs.
- **Step 5:** server decoding of the 2-bit SPK2 block, and what happens to error feedback when an
  upload is rejected or the client restarts.
- **Step 6:** the net step is 3.0 times the token-weighted update. Each delta enters at 5.7 and 2.7
  is taken back on the next update. Check whether 3.0 is justified, and how per-pool momentum
  behaves with noisy, stale pools.
- **Step 6:** an update waits at most 30 seconds for weight downloads to finish (S:3246), so a
  slow download could contain weights from two steps. Check the real effect.
- **Step 8:** `docs/SPARSE_DELTAS.md` says about 18 aggregation tests already fail because they
  test `"round"` mode while the code ships `"online"`.

## Step 2: model architecture

Method: read the model code, then ran the project's own classes on CPU (torch 2.6, no network, on
a scratch copy). Also compared slices of the public live checkpoint (`Vxtzq/Crowd-v1.5`, revision
`97e5972`, step 1209, 2026-12-03) with the server's seeded init. Scripts are in `audit-tests/`.
Not tested: real GPUs, ROCm, DirectML, XPU or MPS.

**Design:** pre-norm decoder, 24 layers, width 1536, grouped-query attention (16 query / 4 KV
heads), RoPE, SwiGLU, tied embeddings, plus a hashed bigram table ("engram") added to the input.

### Correct

**2.1 CORRECT (default): attention is causal.** Changing a token changed earlier outputs by exactly
0, including through the engram table. (C:2529, C:2617)

**2.2 CORRECT (default): RoPE and grouped-query attention are right.** The normal, expanded-KV and
ROCm chunked paths all match an independently written reference to about 2e-7. (C:2504-2600)

**2.3 CORRECT (default): weight tying works** and the shared matrix is uploaded once. (C:2691)

**2.4 CORRECT (default): client and server agree on the weight layout.** Both give 657,787,392
parameters, with matching LayerNorm and residual-projection positions. (S:403, S:428, S:450)

**2.5 CORRECT (default): the memory-saving loss is equivalent.** Loss is identical to plain
cross-entropy and gradients match within 2e-7 relative. It would be slightly off if the sequence
length were not a multiple of the loss chunk, but training uses 2048 and power-of-two chunks.
(C:3420, C:3444)

**2.6 CORRECT (default): the engram trains only the rows it used.** 171 rows expected, the same 171
rows received gradient. (C:2617)

**2.7 CORRECT (default): streaming layers from RAM gives the same output** as running them directly
(difference 0, tested on CPU). (C:2641)

**2.8 CORRECT: the evaluator's separate model copy matches the client** to 3e-6 in logits, so an
external loss check would measure the same model. (`hivemind_loss_check.py:132`)

**2.9 CORRECT (fresh runs): initialization follows standard practice.** N(0, 0.02), LayerNorm at
1/0, and residual outputs scaled by 1/sqrt(2 x layers) as in GPT-2. With it, my simulation of the
residual norm grows 1.1 to 16.6 over 24 blocks, against 1.1 to 119.9 without. The starting loss of
a tiny model was ln(vocabulary), as expected. (S:546)

### Debatable

**2.10 DEBATABLE (live run): v1.5 was started without the residual scaling.** The fix landed on
2026-11-30 (`914c17e`), after v1.5 began, and applies only to new runs. The live weights confirm
it: layer 0 `wo` and `w3` have rms 0.0205 and 0.0206 (scaled init would be 0.0029), and correlate
0.95 and 0.94 with the unscaled seed-42 init.
- For the choice: the model is pre-norm, so it can still train, and restarting would discard
  21.5 B tokens of work.
- Against: this scaling is standard at this depth, and the author documented the problem.
- Its cost to final quality is unmeasured. Rescaling the weights mid-run would change the model, so
  that is not a simple fix.

**2.11 DEBATABLE (default): the engram table is crowded.** In 7.85 M tokens from three data chunks
there were 2.0 M distinct bigrams for 227,865 buckets, about 8.8 per bucket. About 62% of bigram
occurrences were the most common bigram in their bucket. The full corpus will be more crowded.
- For: the hash spreads as well as a random one (0.618 against 0.619), common bigrams dominate,
  and the table is cheap to compute.
- For: the project measured Crowd-v1 at +0.35 nat worse with the engram removed
  (`docs/LLM_JEPA_PROPOSAL.md`). That shows the trained model relies on it, not that a model
  trained without it would be worse.
- Against: 350 M parameters (35% of the total) go to a bigram lookup. No ablation trained without
  it was found.

**2.12 DEBATABLE (default): parameter split.** The tied embedding is 35% of the 658 M base
parameters because of the 151,669-token vocabulary, and the MLP is 1.67x the width, against about
2.67x or more in typical SwiGLU models. This is valid and cheaper per token. I found no experiment
comparing it with alternatives.

### Problem

**2.13 PROBLEM (fresh runs only, low): the engram table starts as a copy of other weights.** The
server resets the seed to 42 before drawing the base weights and again before drawing the engram
(S:553, S:3364, S:6587). I confirmed that equal seeds give identical prefixes, so the first 151,669
engram rows equal the token embeddings at the start of a new run.
- Intended: the reset makes the init reproducible. A different fixed seed for the engram would do
  that too.
- Impact: probably small, since training separates them. Not measured.
- The live run is **not** affected: its engram has no correlation with that draw (-0.0005).

### Corrections and additions to step 1

- **1.9 is now partly answered.** The live run is publicly visible: step 1209, 21.5 B tokens,
  weights and round records published on 2026-12-03. It publishes to Hugging Face although the
  committed `HF_TOKEN` is empty, so the deployed server differs from the repo in at least that
  setting. The other live settings are still unknown.

### Leads for later steps

- **Step 4:** data chunks are about 400-800 MB, but a pool reads 10 MiB of one. All token ids in the
  three samples were inside the vocabulary.
- **Step 6 / 10:** after 21.5 B tokens, the sampled layer 0 matrices still correlate 0.89-0.95 with
  their starting values. Check whether that is normal for this learning rate or a sign of slow
  progress. Do not assume either.
- **Step 7 / 10:** the latest public round record has `"eval": null`. Check whether any live round
  has a measured held-out loss.

## Step 3: local training step

Method: I ran the project's real `run_single_round_wrapper` on a tiny CPU model (125,056 base
parameters) with only the network stubbed, and compared the result with a training loop I wrote
separately (own clipping and AdamW formulas). Scripts: `audit-tests/step3_*.py`.

**Answer: the default local training step is correct.** One confirmed problem, in an opt-in feature.

### Correct

**3.1 CORRECT (default): the whole round does what it should.** The real round's weight update
matched the independent loop to 1e-6 relative for the base and the engram (40 and 20 micro-steps)
and 6e-7 for the base at 500 micro-steps / accumulation 8. The reported loss and token count also
matched. This covers label shift, loss scaling, accumulation, clipping at 1.0, AdamW
(0.9 / 0.95, weight decay 0.01), SparseAdam for the engram and batch seeds.
(C:4747-4853, C:3884, C:3910; label shift in `get_batch`)

**3.2 CORRECT (default): precision.** Weights are trained in fp32 even though they arrive as bf16, so
small updates are not rounded away. bf16 is used through autocast only, and the loss is computed in
fp32 (C:3420). bf16 needs no gradient scaler. In step 2 the bf16 loss agreed with fp32.

**3.3 CORRECT (default where it applies): optimizer offload.** `_OffloadAdamW` gave exactly the same
weights as PyTorch AdamW over 100 steps on CPU (C:3825). The repo has its own CUDA test for this.

**3.4 CORRECT (default): out-of-memory recovery is safe.** It drops possibly half-written gradients,
retries the same batch and keeps the pool's batch size. A pool member aborts rather than falling back
to CPU (C:3539, C:4761). Reducing the loss chunk keeps the optimizer state, which was a deliberate
fix (`80ca09b`). See 3.7 for the small cost.

**3.5 CORRECT (default): the partial last accumulation group is harmless.** 500 is not divisible by 8,
so the last group has 4 micro-steps but is still scaled by 1/8. Scaling it by 1/4 instead changed the
round's update by 0.2%. This closes the step 1 lead; it is not a problem.

### Debatable

**3.6 DEBATABLE (default): new AdamW state every round, constant lr 1e-4, no warmup.**
- Against: DiLoCo keeps each worker's AdamW state and uses a warmup. The project's technical paper
  lists fresh state per task as an under-studied regime.
- For: volunteers come and go, so there is often no state to keep, and sending it would triple the
  traffic. The server has its own learning-rate decay and momentum.
- Toy test (one worker, 3 seeds, 20 rounds of 63 steps, held-out loss, lower is better):

  | lr | state kept | reset each round | reset + 10-step warmup |
  |---|---|---|---|
  | 1e-4 (project's value) | 3.785 | **3.775** | 3.839 |
  | 1e-3 | **3.308** | 3.382 | 3.375 |

  At the project's rate, resetting cost nothing. At 10x that rate it cost 0.07. A tiny model with one
  worker and no compression cannot settle this for the real run.
- The project itself measured (commit `008ea48`) that very short rounds point closer to the true
  gradient. It reverted that approach (`414bb31`) because it cost 26% throughput per token.

**3.7 DEBATABLE (default, small cards only, low): some out-of-memory steps restart the optimizer.**
When layers or the head move off the GPU, the AdamW state is rebuilt from zero, and the micro-steps
already accumulated in that group are lost but still counted. In a 500-step toy round the update
still pointed the same way: cosine 0.983-0.984 with a rebuild, 0.994-0.9996 without. For scale, two
different data seeds gave 0.78. Moving the state instead would avoid it, at the cost of more code.

**3.8 DEBATABLE (default, very low): weight decay covers every base parameter,** including LayerNorm
and embeddings. Many recipes exclude those. At lr 1e-4 x 0.01 the decay is 1e-6 per step, so I expect
little effect. Not measured.

### Problem

**3.9 PROBLEM (opt-in, off by default; low): resuming an interrupted task never works.**
`CROWDGPT_UNIT_CHECKPOINT_EVERY` is documented in `docs/NG_CLIENT_CACHE.md`, but saving calls
`state_dict()` on `_MultiOpt` (C:3877), which has no such method. In the real round every save failed
with `'_MultiOpt' object has no attribute 'state_dict'`, and the next start began from zero.
- Impact: lost time for a volunteer who enables it. Training is not corrupted, because the failure is
  caught and logged as a warning. The existing tests check only the off switch and the file path.
- **Do not fix only the missing methods.** The checkpoint does not store the starting weights, while
  the server re-serves a task with its *current* weights (S:2814). With saving patched in my test,
  resume was exact if the server had not moved. If it had, the upload largely undid the server's
  progress (cosine 0.71 with the reverse of that movement; control without resume about 0). The fix
  should also save the base weights or their identity, and discard the checkpoint if they differ.

### Not tested

Real GPUs, 8-bit AdamW (bitsandbytes), ROCm, XPU, MPS, DirectML, and real out-of-memory errors (mine
were injected). Non-pool mode (calibration, time-based rounds) was read only; pools are the default.

### Leads for later steps

- **Step 6:** 3.6 was tested without the outer optimizer. Net server step 3.0x and sparse deltas could
  change the picture.
- **Step 8:** a multi-client simulation should use fresh AdamW at 1e-4, as the project does.

## Step 4: data

Method: read the code on both sides, listed all 5,649 public chunk files, and analysed one random 1 MiB
slice from each of 96 chunks (25 M tokens) with the real Qwen3 tokenizer. Scripts: `audit-tests/step4_*.py`.

**Answer: the data format, tokenization and assignment are sound, and the corpus is large and varied.
Two problems: pools re-read a small slice too often, and nearly half the chunk files are copies.**

### Correct

**4.1 CORRECT: tokenization.** 1,828 of 1,828 sampled documents re-tokenized to exactly the same ids. No
token id was above the model's vocabulary. Every file is a whole number of `uint32` tokens.

**4.2 CORRECT: windows and packing.** Samples are 2,049 tokens, giving 2,048 inputs and targets shifted by
one, with no padding. Documents are packed back to back, about 3.5 per window, with a separator in every
sampled chunk. Attention can cross document boundaries, which is common practice.

**4.3 CORRECT (default): assignment.** Chunks are shuffled each epoch (S:2197). Each pool gets its own
chunk and a slice chosen from a hash of its random id (C:4699, S:1376), so a later epoch normally reads
different slices. All members read the same bytes, as the cross-check needs. Only 0.5% of the corpus, the
chunk tails, can never be read. A restart continues from the saved position.

**4.4 CORRECT: source mix.** The dataset card lists known open sources: Ultra-FineWeb, FineWeb, FineMath,
GitHub code, and several math and instruction sets. From my samples, roughly 75% of chunks are web text,
4% math, 19% code and 2% instruction or reasoning. This answers the gaps that
`docs/DATA_MIX_PROPOSAL.md` measured on v1.

**4.5 CORRECT: I found no sign that eval text leaked into training.** `ng-eval-v1` was built on 2026-11-15
from files still waiting for review. The last chunk was uploaded on 2026-11-08, and the two later kinds of
commit I saw only changed the README. I did not search all 566 B tokens for the eval text. The project
documents this risk itself (`docs/NG_EVAL_SET.md`).

### Problems

**4.6 PROBLEM (default, medium; fix written but not on `main`): pools re-read a small slice.** A pool
reads one fixed 10 MiB slice (1,279 windows) and draws from it at random *with replacement*
(S:2821, `get_batch` in the client). Bigger cards get more steps but the same slice:

| Slowest card | Windows drawn | Draws that repeat an earlier one |
|---|---|---|
| 8 GB | 1,000 | 31% |
| 16 GB | 2,000 | 49% |
| 24 GB | 3,000 | 61% |
| 40 GB or more | 5,000 | 75% |

- The tokens are counted as if they were all new, and the corpus has plenty of unused data.
- Toy test (3 seeds, same compute, held-out loss, lower is better): each window once 3.472; 0.78 draws per
  window (8 GB) 3.514; 2.35 (24 GB) 3.610; 3.9 (40 GB) 3.766. The reported *training* loss moved the
  other way, 3.405 down to 3.233, so it looks better while the model gets worse.
- Caution: this was a tiny model at 10x the project's learning rate. The direction is clear; the size of
  the effect on the real model is not known.
- **The maintainer already found this.** Commit `ff4471d` (2026-12-02) sizes the slice to the pool's
  steps, up to 48 MiB. It is only on the branch `fix/pool-throughput-and-observability`, while the client
  comments and tests already assume it. The live server may run it; that is unknown.
- That fix leaves about a third of draws as repeats, because sampling is still with replacement. Drawing
  a seeded shuffle of the windows would remove the rest and keep all pool members identical.

**4.7 PROBLEM (dataset, low now, grows with training): 2,659 of 5,649 chunk files are exact copies.**
- Evidence: identical SHA-256 values from Hugging Face, and matching bytes at three offsets in the pairs
  I sampled. Two different chunks did not match. Some files exist 12 to 15 times. The copies are in
  chunks 264-3310 (web text) and 4247-4448 (math).
- The corpus has 565.9 B tokens, as the card says, but only **299.9 B are unique**.
- Low for now because each pool reads a random slice of about 38. In my simulation 5.9% of slices had
  been used before after one full pass of the chunk list, against almost 0% without copies. After 20,000
  pools it is 19% against 3%.
- The copied files also get up to 15 times the weight of the others.
- Fix: list each distinct file once in `validChunkIndices`. No upload is needed.

**4.8 PROBLEM (self-hosted servers without a Hugging Face token, low): the fallback list includes missing
chunks.** Without a token or local chunks, the server assumes chunks 0 to 5658 all exist (S:2160-2180),
but 10 do not (4449 and 5540-5548). A pool given one cannot load its data. The live server publishes to
Hugging Face, so it should have a token and not be affected.

### Debatable

**4.9 DEBATABLE (default): each pool trains on one kind of text.** A chunk holds one source, so one pool
sees only code, another only web text. Averaging many pools balances this, and DiLoCo was also tested with
uneven data. With one update per pool the model is pulled toward one domain at a time. Checked in step 6.

**4.10 DEBATABLE (low): `<|im_end|>` separates documents.** It is Qwen3's configured end token, so the
choice is reasonable and consistent. In chat data it also ends each turn, so it has two meanings.

### Leads for later steps

- **Step 6:** one-domain pools with one update per pool and momentum (4.9).
- **Step 7:** `tools/domain_eval.py` separates documents with `<|endoftext|>` (151643). That token never
  appeared in my 25 M-token training sample, so it may raise CrowdGPT's measured loss a little. Check
  which separator the main eval set uses.
- **Steps 7/10:** training loss is biased downward by re-reading (4.6), so it is not a safe progress measure.

## Step 5: delta creation and compression

Method: ran a real client round on a tiny model, sent the resulting upload file through the server's real
upload handler and merge code, and compared the result with my own calculation. Read the SparseLoCo paper
(arXiv 2508.15706) to check the claims in `docs/SPARSE_DELTAS.md`. Scripts: `audit-tests/step5_*.py`.

**Answer: compression is implemented correctly and the client and server agree. No confirmed bug.**

### Correct

**5.1 CORRECT (default): client and server agree end to end.** The base update the server applied matched
my independent top-k and 2-bit calculation to 1.6e-4, about the rounding of the 16-bit values sent. Exactly
3.12% of weights changed. Sign, base weights, positions and engram rows were all right.
(C:4062, `crowd_sparse.py`, `krum_stream.py:60`, S:4232)

**5.2 CORRECT (default): error feedback loses nothing.** What was sent plus what was kept equals the true
update plus the old leftover, to 2e-4, over two consecutive rounds. It correctly subtracts the *decoded*
values, so 2-bit errors are carried forward too.

**5.3 CORRECT (default): it follows the paper's compression settings.** Top 1/32 in blocks of 4,096, the
same 2-bit method and the same error feedback formula. The results table quoted in `SPARSE_DELTAS.md`
matches the paper. The docs list two differences openly: no leftover decay (the paper uses 0.95) and no
freeze in the first 5% of steps. The paper's own tests show both have small effects at this density
(2.70 against 2.72 for decay 0.95 and 0.999; 2.704 against 2.699 for the freeze). One difference they do
not mention is in 5.7.

**5.4 CORRECT (default): the server checks uploads carefully.** It rejects bad sizes, positions out of range,
NaN or infinite values and duplicate engram rows. It sums repeated positions before checking the norm,
which closes a way around the norm limit.

**5.5 CORRECT: the size claim.** 160,593 blocks of 297 bytes is about 45.5 MB, against 1,255 MB uncompressed.

**5.6 CORRECT: tests.** 24 of 24 server sparse tests and all 70 client tests for the codec, layout and engram
selection pass. In `test_upload_to_aggregation.py`, 3 of 11 fail because they expect older settings (dense
uploads refused; "round" merging). They are outdated tests, not codec bugs.

### Debatable

**5.7 DEBATABLE (default, moved to step 6): SparseLoCo has no outer momentum, but the server sets it to 0.9.**
The paper reports that top-k combined with DiLoCo's outer momentum degrades badly, even with error feedback,
and that removing the momentum is the point of the method (section 4.3). `SPARSE_DELTAS.md` does not mention
this. Momentum was 0.0 until the commits of 2026-12-03 (`34ce013`).
- **Not a confirmed problem.** The server's formula is not the paper's momentum. It looks back only one update
  (`outer_step.py`): I confirmed that update 2 is 5.7 x delta 2 minus 2.7 x delta 1. It never accumulates,
  so the paper's explanation may not apply. It must be tested in step 6.

**5.8 DEBATABLE (default): leftovers are lost when the client restarts.** In my two test rounds only 6-8% of the
total update size was sent each time. The rest waits in RAM for later rounds and is never saved to disk, so
closing the client or installing an update discards it. The paper assumes workers that stay for the whole run.
- Toy test (held-out loss, lower is better): error feedback 3.766, no error feedback 3.873. The second is
  like restarting after every round, so real volunteers fall in between.
- Saving about 1.3 GB on exit would avoid it. An upload that is refused also loses the part that was sent,
  but an uncompressed upload would lose everything.

**5.9 DEBATABLE (default): only 10% of engram rows are sent, and the rest is dropped for good.** A pool touches
about 90% of the 227,865 rows, but the cap is 22,786. A code comment says the sent rows cover 29% of the
update in production; my estimate from real data is 37%. Unlike the base weights, dropped rows have no
error feedback.
- For: those rows serve about half of all token lookups. In the toy test the cap cost nothing (3.753 against
  3.766 with all rows; 3.753 with error feedback added). The engram is already the largest part of the upload.
- Against: rare rows are seldom sent. Three example pools together would have sent 18% of the table.
- The maintainer knows about this and has a plan to send more rows in fewer bits (`SPARSE_DELTAS.md`).

**5.10 DEBATABLE (default): compression has a training cost in a short toy run.** Uncompressed 3.515, compressed
3.766 (4 workers, 30 outer steps, 2 seeds). The paper finds the opposite for long, tuned runs (2.70 against
2.76). My run was very short, when leftovers have not caught up, so it does not contradict the paper. The
benefit is clear: without about 28x smaller uploads most volunteers could not take part.

### Not tested

Full-size deltas, real networks, and the opt-in `ngd1` codec beyond reading it. The server rejects `ngd1`
uploads (S:4201), so only servers that accept it could use it.

### Leads for later steps

- **Step 6 (most important):** test the server's momentum formula with sparse deltas against momentum 0, with
  learning rate 3.0 and one update per pool (5.7).
- **Step 6:** the engram step scale. In the live weights, 85-88% of 4,000 sampled rows have a norm within 4% of an
  untouched random row. That alone does not prove they are untrained.
- **Step 6:** pool members train on the same data but carry different leftovers, so their uploads differ even
  when both are honest. Check what that does to the cross-check distance.
- **Step 8:** three outdated tests in `test_upload_to_aggregation.py` (5.6).

## Step 6: cross-check and merge

Method: read the merge code, ran the server's real merge functions on small vectors, read the live run's public
log (2026-12-04, 10:14 to 15:32 UTC, 173 updates) and ran a toy multi-client comparison. No contact with the live
coordinator. Scripts: `audit-tests/step6_*.py`.

**Answer: the merge arithmetic is correct and the learning rate is reasonable for honest clients. Two weaknesses:
the cross-check verifies nothing as shipped, and what is called DiLoCo momentum is not DiLoCo's momentum.**

Toy comparison (2 seeds, 8 rounds of 24 single-domain pools, one update per pool, starting weights 3 updates old,
real 2-bit codec with error feedback, held-out loss, lower is better):

| Server lr and momentum | Seed 1 | Seed 2 | Mean |
|---|---|---|---|
| **3, server's momentum 0.9 (shipped)** | 3.763 | 3.747 | **3.755** |
| 3, none | 3.785 | 3.760 | 3.772 |
| 1, none | 4.091 | 4.068 | 4.079 |
| 10, none | 3.614 | 3.564 | 3.589 |
| 0.3, textbook momentum 0.9 (same long-run step as 3) | 4.062 | 4.006 | 4.034 |
| 3, textbook momentum 0.9 (long-run step 30) | 4.725 | 4.102 | 4.413 |
| 3, none, unique data instead of duos, same compute | 3.775 | 3.755 | 3.765 |

Limits: tiny model, inner lr 1e-3 (10x the project's), very short run, 24 pools per round against about 100 live.
It shows direction, not size.

### Correct

**6.1 CORRECT (default): merge arithmetic.** Over ten updates the real server matched my independent formula to
2e-6, including the pool weight and learning rate. (S:5152-5303)

**6.2 CORRECT (default): server lr 3.0 is reasonable.** Each pool enters at about 1% of a round, so 3.0 means
three average client updates per round. In the toy, 3 beat 1 by 0.31. 10 was better still by 0.18, so 3 is not
aggressive there. That is not a recommendation to raise it: a short early run favours large steps.

**6.3 CORRECT (live): round weighting works.** Pool weights had a median of 0.0098 and a maximum of 0.033. In the
last two completed rounds the requested total, estimated from token counts, was 0.97 and 0.99 against a budget of
1.0. The saved token count also fixes a real restart bug that the author measured.

**6.4 CORRECT (live): staleness is bounded.** A median of 10 and a maximum of 49 updates landed while a pool
trained (160 pools), under the limit of 64. At about 1% per update this is mild.

**6.5 CORRECT (default): mixed-step downloads are not a practical problem** (step 1 lead). Each block is copied
under a lock (S:2858). A slow download can mix two neighbouring steps, but at live weights one update is only about
0.06 of a client update.

**6.6 CORRECT (live): submission checks do act.** The log shows a 24-hour ban for a NaN/Inf upload. Claimed steps
and tokens are capped (S:4448, S:4681).

### Problems

**6.7 PROBLEM (default and live; high for safety, none for honest training): the cross-check verifies nothing.**
This rates 1.6.
- All 133 gate events in the live log say "unmeasured", and no update was rejected at merge.
- In my test the shipped gate kept a random delta 1,000 times larger than the honest one beside it, at equal weight.
- The other limits are loose. The norm limit is 1,118 at 500 micro-steps, while 63 AdamW steps at lr 1e-4 move the
  full model by roughly 162 at most, and the live weights have a norm of 1,100. One member of a typical pool could
  move the weights by about 3% of their norm in one update (5.7 x 0.01 x 0.5 x 1,118). The norm check after merging
  only reacts to a change of -30% or +50% (S:5346). The held-out loss check is off.
- I did not measure how much damage a deliberate attack would do.
- In fairness: the server logs this loudly, the old check was removed because it rejected honest work, and the
  project wrote a sound replacement (`solo_check.py`, paired held-out loss). It only lacks an evaluator.
- **Do not fix it with `CROWDGPT_GATE_FALLBACK = "legacy"`.** For two members it discards both when they differ by more
  than 10% (S:5048). Honest members carry different leftovers, so their sparse uploads differ: in the toy 86-89% of
  honest duos would have been discarded. That rate depends on my assumption that 30% of second members
  restart after a pool; the direction does not.
- Fix: connect a held-out evaluator. A cheap interim step is a norm limit close to what honest clients send.

**6.8 PROBLEM (default and live, low): the outer momentum is not DiLoCo's momentum.** This settles 5.7.
- DiLoCo uses Nesterov momentum that accumulates over many updates. The server keeps only the previous update
  (`outer_step.py:55`). The result is exactly plain SGD plus 2.7 times the latest update (checked to 2e-6).
- Thirty identical updates of weight 0.03 moved the model 2.78 x the delta. Plain SGD gives 2.70, textbook momentum 20.
- The code comments call 0.9 "the published value" (S:286-293), but the published value belongs to the other formula.
  `outer_step.py:18` says the measured 306M run used this formula, but that script uses PyTorch's accumulating
  Nesterov (`experiments/v2/diloco_306m.py:96`).
- Impact is low. In the toy it was slightly better than no momentum (3.755 against 3.772), so SparseLoCo's warning
  about momentum does not apply to it. At live weights the extra term is about 0.03 of a client update. It costs
  a 2.5 GB file and an extra pass over the weights per update.
- **Do not simply switch to textbook momentum at lr 3.0.** That was clearly worst in the toy. Either set momentum to 0
  or correct the comments. Textbook momentum would need a much lower lr and its own test.

**6.9 PROBLEM (default, low): the half weight for unchecked deltas does not reach the engram.** A delta whose partner
never delivered gets weight 0.5 (S:2481). The base weights moved half as far, as intended, but the engram rows moved
the full distance (0.300 in both cases), because the weight is divided out again (S:5325, S:5374). This
affected 31 of 175 pools in the live log. The same division would cancel the delta cap for the engram.

**6.10 PROBLEM (default, low now, medium when the fleet grows): late pools can count for nothing.** Once a round has
used its weight budget, later pools are applied at weight 0 (S:5187). In my test the step counter still advanced and
the delta was consumed. The comment says late pools are "scaled down rather than dropped" (S:5184).
- The budget comes from the previous round's tokens, so it binds when the fleet grows. Applied to the live token
  history it would have left out 29%, 32%, 13% and 24% of the tokens in rounds 451-454, and almost nothing since. This is
  an estimate: the budget was committed only on 2026-12-03, after those rounds.
- In fairness: it fixes a real problem, a round that moved 2.6x too far. Scaling by a running estimate of the current
  round's tokens would keep the limit without favouring early pools.

### Debatable

**6.11 DEBATABLE (default and live): both members of a pool train on the same batches.** 131 of the 173 live updates
merged two such deltas, so about 43% of the merged deltas repeated another member's work.
- What it should buy is verification, and that is not happening (6.7). It still gives a spare when one member drops out.
- In the toy, unique data at the same compute was only 0.01 better (3.765 against 3.772), which is within noise. So I
  **cannot** say that it hurts quality at this learning rate. More unique data should matter more in longer runs.
- The public token total counts both copies, so it overstates the unique data seen. See also 4.6.
- Recommendation: keep duos if an evaluator or a working comparison is coming. Otherwise give members different batches.

**6.12 DEBATABLE (default, low): power users.** A power user without a partner trains alone and is merged at full
weight 1.0 with only sanity checks (S:2470, S:3208). The comment at S:2468 still describes half weight and one shared entry per
round, which is not how online mode works. These accounts are chosen by the admin, and token weighting is reasonable.

### Not tested

A deliberate attack, full-size merging, crash recovery, and the effect of one-domain pools on their own (4.9). The toy
used one-domain pools throughout and learned normally, but I did not compare it with mixed pools.

### Leads for later steps

- **Step 7:** no round in the live log has a held-out loss (`"heldout": null`), so nothing measured can reject a bad
  round. Reported training loss went from 3.34 (round 454) to 3.29 (round 1217), moving between 3.29 and 3.41.
  It mixes domains and is biased by re-reading (4.6), so do not call this a plateau without held-out data.
- **Step 8:** the momentum tests set an environment variable that the server no longer reads
  (`tests/test_aggregation_v2.py:305-347`), so they probably fail or test the wrong setting.
- **Step 8:** momentum turns itself off with only a log warning when disk space is low (S:4854).

## Step 7: evaluation and loss gate

Method: read the evaluation code in both repos, ran the server's real round loop and gate on small vectors with a stubbed
evaluator, inspected the `ng-eval-v1` set, and measured held-out loss on five public snapshots of the live model. No contact
with the live coordinator. Scripts: `audit-tests/step7_*.py`.

**Answer: the evaluation tools are mostly well built, but nothing evaluates the live run, and the gate cannot run in the
live merge mode. My own measurement says the model is learning, and that reported training loss is a poor guide to it.**

Held-out loss of the live model (12 windows of `ng-eval-v1`, 36 windows from random corpus files, 1,024 tokens each, the
same windows every time; lower is better):

| Snapshot | Reported training loss | Corpus windows | `ng-eval-v1` |
|---|---|---|---|
| step 48 (Nov 30) | 4.217 | 4.239 | 5.678 |
| step 378 (Dec 3) | 3.652 | 4.337 | 5.849 |
| step 668 (Dec 3) | 3.340 | 4.309 | 5.878 |
| step 1209 (Dec 3) | 3.381 (step 1151) | 4.015 | 5.634 |
| step 1510 (Dec 4) | 3.294 | **3.953** | **5.591** |

Paired change, with standard error:

| Steps | Corpus windows | `ng-eval-v1` |
|---|---|---|
| 48 to 378 | +0.098 ± 0.014 (worse) | +0.171 ± 0.020 (worse) |
| 378 to 668 | -0.028 ± 0.009 | +0.030 ± 0.006 (worse) |
| 668 to 1209 | -0.293 ± 0.027 | -0.245 ± 0.006 |
| 1209 to 1510 | -0.063 ± 0.011 | -0.042 ± 0.006 |

Limits: few windows, half the training context, and the corpus windows may have been trained on. That last bias favours later
snapshots, so it cannot explain the worsening. Snapshots are single points. My evaluator matches the project's own model to
6e-7 on a tiny configuration.

### Correct

**7.1 CORRECT (live): the model is improving on text it is tested on.** From step 48 to 1510 the loss fell by 0.287 on the
corpus windows (36 of 36 better) and 0.087 on `ng-eval-v1` (11 of 12 better). It was still falling at the last snapshot.
This answers the step 6 lead: the flat training loss since step 668 is **not** a plateau.

**7.2 CORRECT (live): the engram helps.** At step 1510, removing it costs 0.283 on the corpus windows and 0.050 on
`ng-eval-v1` (standard errors 0.018 and 0.025). The second is only about two standard errors.

**7.3 CORRECT (opt-in): the client-side gate evaluator is well built.** It checks SHA-256 digests, loads the base weights
**and** the engram, uses `client.py`'s own model, and uses fixed windows. It returns an error rather than inventing a number.
(`crowdgpt_ng/loss_gate.py:188`, `:304`; `tools/hivemind_eval_service.py`)

**7.4 CORRECT: the eval set is reproducible.** Shards are hash-pinned and committed, and windows are chosen deterministically
(`crowdgpt_ng/eval.py:292`, `:325`). Fixed windows also make comparisons between rounds much more precise (7.12).

**7.5 CORRECT (default): the project does not present training loss as evaluation.** A round without an evaluator is
published as unevaluated (S:3058-3064). `docs/NG_EVAL_SET.md` states the contamination risk and calls the set a
yardstick, not proof of generalisation.

**7.6 CORRECT (opt-in, `round` merge mode only): the gate's basic decisions work.** It called the evaluator once per round.
In `enforce`, a worse round was rejected, and the weights and step counter went back exactly. The runbook's rollout plan
(log first, then enforce, fail-open until there is a second evaluator) is sensible.

### Problems

**7.7 PROBLEM (live, medium): no held-out loss is measured, and training loss misleads in its place.**
- None of the 78 public round records has an evaluation.
- From step 48 to 668 the reported training loss fell by 0.88, while held-out loss got slightly **worse** (+0.07 and +0.20).
  From step 668 to 1209 training loss was flat, while held-out loss improved by 0.25 to 0.29.
- Re-reading the same slice (4.6) biases training loss downward and probably explains part of this. The mix of domains and
  clients changes too. I did not separate these causes.
- I also did not establish **why** held-out loss rose after step 48. Online merging, sparse uploads and a small fleet all
  arrived around then. A regular measurement would have shown it at the time.
- Fix: score each published snapshot outside the server. The public weights are enough, so no server change is needed.

**7.8 PROBLEM (opt-in, high if switched on): the gate cannot run in the live merge mode, and turning it on stops checkpoints.**
- The gate is called only when pools are waiting at the end of a round (S:4083-4092). In `online` mode, the shipped default
  (S:282), each pool is applied as it completes and never waits (S:3240).
- Two rounds of ten pools with the real code:

| Merge mode | Gate | Evaluator calls | Checkpoint writes |
|---|---|---|---|
| **online (shipped)** | off | 0 | 2 |
| online | log | **0** | **0** |
| online | enforce | **0** | **0** |
| round | off | 0 | 2 |
| round | log or enforce | 2 | 2 |

- Regular checkpoints are written only when the gate is off (S:5413), because the gate is expected to write them itself.
- After a crash, the server's own files would be as old as the last save. In fairness, a clean shutdown still saves, and
  Hugging Face uploads come from memory, so a public copy would exist.
- The runbook and decision D11 recommend switching to `log`, and one admin request does it (S:6531). **Do not do that before
  this is fixed.** The branch `fix/pool-throughput-and-observability` has the same structure, by reading only.
- Fix: in online mode, evaluate at the end of the round against a saved start-of-round copy, and keep writing checkpoints.

**7.9 PROBLEM (opt-in, `round` mode, low today): the published held-out loss can belong to an earlier round.** `_pub_round_end`
publishes the last *accepted* loss (S:3171) with the current time (S:3068). In `log` mode, rounds measured at 3.2, at 3.0005 and
not at all were each published as 3.0. A worsening model would look flat. Fix: publish this round's own measurement, or nothing.

**7.10 PROBLEM (low): undoing weights does not undo the momentum.**
- *Gate rollback (opt-in, `round` mode with `enforce`):* the buffer keeps the rejected update (S:3832-3865). In my test the next
  accepted round applied 5.70 x its own delta and **-2.70 x the rejected one**. With momentum 0 this does not happen.
- *Admin checkpoint reload (default path):* the code means to clear the buffer (S:6503), but only drops the handle. The next
  update reopens the same file (S:4858-4870). In my test its contents were unchanged. At live weights the effect is small (6.8).
- The full reset does it correctly, by also deleting the file (S:6597-6602). Fix: do the same in both places. Setting
  momentum to 0 (6.8) would remove the problem.

**7.11 PROBLEM (opt-in, medium if used): the server's own evaluator scores the wrong model.**
- `CrowdGPT-Server/tools/eval_local.py:42` loads only the base weights. The engram stays at its random starting values
  (C:2624). On the step 1510 snapshot, a random engram raised the loss by **0.186** on `ng-eval-v1` and **0.518** on the corpus
  windows. That is worse than having no engram, and larger than most of the progress above. Engram learning is invisible to it.
- It also looks for the client in a folder called `Crowdgpt-ng` (`:23`).
- In online mode the `/eval` route is given a checkpoint file up to 9 updates older than the step it is labelled with
  (S:3073-3076, S:5417). That part is minor.
- Use the client-side evaluator (7.3) instead.

### Debatable

**7.12 DEBATABLE: `ng-eval-v1` is narrow.** It has 3.75 M tokens from 42 files, and by file name it is almost entirely fantasy and
light novels. I saw no code, maths or general web text, while training is roughly 75% web, 19% code, 4% maths (4.4). It has no
document separators, and training data does.
- For: it is fixed, reproducible and good enough to compare rounds on fiction.
- Against: the model scores 5.59 there against 3.95 on corpus text, so it says little about the rest. Adding a set with the
  training mix, from chunks reserved for evaluation as the docs already propose for `ng-eval-v2`, would fix this.
- The docs say 64 windows give about ±0.01 (`docs/NG_EVAL_SET.md:69`). From my windows I estimate about ±0.07 for an absolute
  loss and about ±0.005 for a comparison on the same windows. So the figure suits comparisons, not absolute values.

**7.13 DEBATABLE (opt-in): gate settings.** A tolerance of 0.0 (S:1220) rejects any worsening, however small, and the runbook
warns about it. Accepting a round when the evaluator is down (S:1221) keeps volunteers working but means an outage disables
the check. Both are reasonable for `log` mode. Choose the tolerance from logged data before using `enforce`.

**7.14 DEBATABLE (low): tool defaults.** `tools/reproduce_eval.py:36` points at `Crowd-v1`, not the live `Crowd-v1.5`.
`tools/domain_eval.py:30` separates documents with a token that never appears in training data (4.10). The `/eval` route of
`hivemind_eval_service.py` answers 503 unless a variable is set that the runbook's wiring section does not mention.

### Not tested

The gate with a real evaluator and full-size files, the cause of the rise after step 48, quality by domain, and any standard
benchmark.

### Leads for later steps

- **Step 8:** no server test covers the gate in `online` mode or a rollback with momentum (search of `tests/`).
- **Step 10:** check claims about model quality or progress that rest on reported training loss (7.7).
- **Step 11:** 7.7 supports fixing 4.6 first. The 7.8 warning should go near the top of the report.

## Step 8: test suites and small experiments

Method: ran both test suites offline on copies of the audited commits, one process per file, and traced every failure. Then ran
small CPU experiments with the project's own model, client round, upload handler and merge code. Scripts: `audit-tests/step8_*`.

**Answer: the basic training machinery works, and the whole loop reduces held-out loss. The client is well tested. The server's
tests have been failing since Nov 30 without anyone being told, and its live merge mode has little test coverage.**

### Correct

**8.1 CORRECT (default): the model can learn.** It memorised one batch: loss 6.249 to 0.0001 in 400 steps at lr 1e-3, and to
0.0005 in 2,000 steps at the project's 1e-4.

**8.2 CORRECT (default): no leak from the future.** Changing a token changed earlier outputs by exactly 0, on a trained model with
the engram active.

**8.3 CORRECT (default): accumulation is exact.** Eight accumulated micro-batches gave the same gradient as one full batch, to 2e-7.

**8.4 CORRECT (default): the whole loop reduces held-out loss.** A delta also survives encoding, decoding and merging (5.1).
The simulation used 12 clients in duos and 60 pools. Each pool went through the real client round (500 micro-steps, lr 1e-4, 2-bit sparse
uploads with error feedback), the real upload handler, and the real online merge (lr 3.0, momentum 0.9, starting weights up to
2 updates old).

| | Held-out loss |
|---|---|
| Start | 6.226 |
| After rounds 1 to 6 (10 pools each) | 6.048, 5.863, 5.737, 5.686, 5.638, **5.605** |
| Predicting by token frequency only | 5.708 |
| One client alone, uncompressed, 9 / 18 rounds | 5.604 / 5.496 |

- 60 pools at weight 0.1 and lr 3.0 amount to 18 client rounds. The loop reached what one client alone reaches in about 9, so it was
  about half as efficient here. Sparse uploads start slowly while leftovers build up (5.10), which fits, but I did not separate causes.
- Limits: 125,000 base parameters, one seed, one data chunk, honest clients, and a very short run. It shows that the loop works, not how
  well it works at full size.

**8.5 CORRECT: the client test suite is in good shape.** 673 tests pass. Five fail, and none is a bug: three need `git`, which my container
lacks, one clashes with pytest's log capture and passes with the CI command, and one is outdated (8.9). CI runs this suite on every push.

**8.6 CORRECT: server tests that still match the code are useful.** 290 pass, including all 48 for `solo_check`, all 24 for sparse
deltas, 18 for checkpoint reload and the restart drill. Until Nov 30 (`6dd5c28`) all 43 tests that could run in the three files that fail
now passed.

### Problems

**8.7 PROBLEM (process, medium): the server's tests do not run automatically, and 20 fail.**
- The server's CI only checks that `server.py` compiles (`.github/workflows/checks.yml`). The client's CI runs its tests.
- 18 failures began with `914c17e` (Nov 30) and 2 with `bc94ad6` (Dec 3). Both are direct commits called "Update server.py".
  `914c17e` changed the merge mode, server learning rate, accumulation and initialisation together.
- I traced all 20:

| Failures | Cause |
|---|---|
| 15 | Expect the old settings (`round` merging, accumulation 32, momentum from an environment variable). They pass with those settings |
| 2 | Expect dense uploads to be refused. The code now accepts them on purpose (S:375-381) and the tests pass with the strict policy |
| 1 | Expects the initial weight norm from before the residual scaling fix (581.66, now 528.37). The new value is right |
| 1 | A stand-in for `torch` in the test lacks a function the code now calls |
| 1 | **A real bug:** the momentum reset of 7.10 |

- Effect: 19 outdated failures hid one real one. The tests that would have described the new merge settings were never updated.
- Fix: set the intended settings inside the tests, and run the suite in CI as the client repo does.

**8.8 PROBLEM (default, low, rare): undoing a bad update in online mode also discards good ones.**
- If an update changes the weight norm by -30% or +50%, the server reloads the last checkpoint (S:5340-5362). In online mode that file is
  written only every 10 updates (S:348, S:5417).
- In my test a bad update after step 17 put the weights back to **step 10**, while the step counter stayed at **17**. Up to 9 good
  updates are lost, and clients' tickets and published step numbers no longer match the weights.
- In fairness, the guard correctly clears the momentum, which the other two reset paths do not (7.10). The 5-hour live log has no such
  revert. With the loss gate on, no checkpoints are written (7.8), so far more would be lost.
- Fix: keep the step number with the checkpoint and restore both, or undo the update in memory.

### Debatable

**8.9 DEBATABLE (low): small gaps in the client tests.**
- `test_chunk_pacing.py` and `test_client_paradigm.py` are written for pytest, but CI uses `unittest`, which finds 0 tests in them.
  Their 12 tests never run there. One is outdated: it expects the client to scale gradients, which `72a1103` moved into each method.
- CI runs with `torch` stubbed or absent, so tests needing it are skipped there. That keeps CI light, but nothing automatic checks the
  training arithmetic.
- The newer client has a commit for the chunk pacing tests (`a8e01b4`), which I have not checked.

**8.10 DEBATABLE (medium): the live merge path has little direct coverage.** No server test mentions the merge mode, the round weight
budget, the half weight for unchecked deltas or the round token estimate. These are the parts where 6.9, 6.10, 7.8 and 8.8 were found.
An end-to-end test like `step8_pipeline.py` with fewer steps would cover most of it.

### Not tested

Tests needing a GPU, Node, `git` or 16 GB of RAM. `test_init_norm.py` ran out of memory here after 2 checks passed (not counted in the 290); its main
comparison passes on a smaller vocabulary (434.09 measured, 434.11 expected).

### Leads for later steps

- **Step 10 / 11:** held-out loss on the live model rose between step 48 (Nov 30) and step 378 (Dec 3) (7.7). `914c17e`, which changed several
  training settings at once, was committed on Nov 30. This is a coincidence in time, **not** evidence of cause.

## Step 9: opt-in methods

Method: read every opt-in method, compared SOLO, ReLoRA and DiLoCo with the papers in `research/`, and read the project's own measurement
notes. Then tested the modules alone and through the real client round on a tiny model. Scripts: `audit-tests/step9_*.py`. All of these are
**off by default**, and a client switches them on itself. Nothing below affects the live run unless a volunteer does that.

**Answer: the methods are honestly described as experimental, and the default path is untouched. Through the real client, though, three of
the five alternatives cannot contribute today, and multi-token prediction uses the wrong weight.**

Real client rounds, one client, 6 rounds of 240 micro-steps (30 optimizer steps), lr 1e-4, accumulation 8. Start 6.226, one seed:

| Method | Held-out loss after each round | Loss reported to the server | Size of last update |
|---|---|---|---|
| Ordinary training (default) | 6.183 6.082 6.007 5.940 5.881 **5.831** | 5.81 | 0.39 |
| Multi-token prediction, weight 0.2 as shipped | 6.172 6.063 5.987 5.922 5.866 **5.821** | **15.03** | 0.36 |
| Same, weight corrected | 6.179 6.076 6.000 5.933 5.876 **5.827** | 6.96 | 0.38 |
| SOLO, 2 modules | 6.207 6.148 6.064 5.990 5.934 **5.939** | 5.88 | 0.69 |
| MOSAIC, defaults | 5.820 6.098 6.152 6.124 6.290 **6.182** | **39.11** | 8.14 |
| ReLoRA, rank 8 | 6.226 in every round | 6.23 | 0.008 |
| DUST, population 16 (2 rounds) | 6.226 6.226 | **49.82** | 0.28 |

Limits: one seed, a tiny model and a very short run. Small differences between rows mean nothing.

### Correct

**9.1 CORRECT: the default path is isolated.** With no method selected the client runs ordinary training (C:3757-3769, C:3818-3822), which is
what step 3 tested. Local helper heads never reach the upload (C:3946), and every method in the table produced an upload of the right shape.

**9.2 CORRECT (opt-in): SOLO follows its paper's main algorithm.** Gradients stop between modules, each local head reads a detached copy of the
shared output layer, and only the final loss updates that layer. Learned temperature and bias match Algorithm 1. It learned nearly as fast
as ordinary training in the toy. See 9.9 for the differences.

**9.3 CORRECT (not connected): LLM-JEPA.** The loss and masking match the paper's description, its tests pass, and it is wired to nothing.
The project wrote its success criteria in advance, then published that no variant beat plain fine-tuning (`docs/LLM_JEPA_PROPOSAL.md`).

**9.4 CORRECT: honest reporting of weak results.** The notes say that DUST stayed flat and is 200-400 times slower, that MOSAIC lost to ordinary
training at 306 M parameters, and that the EGGROLL test on a four-parameter model proves nothing about the real one. Mislabelled
model sizes were corrected openly (`research/V2_SCALE_306M.md`).

**9.5 CORRECT (opt-in): the replacement cross-check rule is sound as a rule.** `solo_check.py` compares losses on the same windows, sets its margin
from their spread, and rejects only a measured worsening. Its 48 tests pass. It still has no evaluator (6.7). I did not test it on real deltas.

### Problems

**9.6 PROBLEM (opt-in, medium if used): uploads from MOSAIC and DUST would be refused after the full training time.**
- The client multiplies each step's loss by the accumulation factor, 8, to undo an earlier division (C:4831-4833). These two methods return a loss
  that was never divided (`crowd_paradigm.py:181`, `crowd_dust.py:156`), so they report it 8 times too high.
- The server refuses a reported loss above 20 (`orchestrator/adversarial.py:9`, S:4444). It refused 27, 39.1 and 49.8 in my test. At the live
  loss of about 3.3 these methods would report about 27.
- Fix: return the scaled loss from both, as the others do.

**9.7 PROBLEM (opt-in, medium if used): multi-token prediction counts 8 times too much.**
- The main loss is divided by the accumulation factor, and the extra loss is added after that, undivided (C:3542-3543).
- Measured gradient with accumulation 8: 1.000 x next-token + **1.600** x extra loss, instead of 0.2. With accumulation 1 it is 0.200.
- The reported loss is inflated too: 16.2 against a true next-token loss of 6.2. A volunteer using it would distort the public training loss.
- In the toy the wrong weight did **not** hurt held-out loss (5.821, against 5.827 corrected and 5.831 without it). So the harm is a setting that
  does not mean what it says, and wrong statistics, not proven damage.
- Fix: multiply the extra loss by the same factor, and report the next-token loss alone.

**9.8 PROBLEM (opt-in, low): DUST repeats the same random noise at every step.**
- The method estimates a gradient from random disturbances and relies on their errors averaging out. The step number that should change the noise is
  never passed (`crowd_paradigm.py:188`). Three successive client steps used identical noise.
- The project's own DUST test uses the same call, so its verdict was measured with this flaw.
- In fairness, it does not change the conclusion here. With new noise at each step DUST did not learn in my test either, and its cost
  alone rules it out, as the project says.

**9.9 PROBLEM (opt-in, low): ReLoRA does almost nothing at the client's settings.**
- Its update was about 50 times smaller than ordinary training, and held-out loss did not change to three decimals.
- The client uses lr 1e-4 and a scale of 1/8, with new adapters starting at zero each round. The paper uses long cycles (5,000 steps), a warm-up after each
  restart and full-rank embeddings. Here the embeddings and normalisation layers are frozen too (`crowd_paradigm.py:190-196`).
- Starting new adapters each round is a reasonable way to get the paper's merge-and-restart. It needs a much higher learning rate.
- Separately, the `merge` helper zeroes both adapter factors, where the paper re-initialises one (`crowd_relora.py:75-76`). With a new optimizer the
  adapters never move again (0.0 after 50 steps). With the old optimizer they recover. Only an experiment script calls it.

**9.10 PROBLEM (not connected, low): the `DilocoCoordinator` class does not work as described.** Nothing in the client or server uses it.
- Its docs say peers send changes, but its formula needs whole weights. Given changes, it shrank the weight norm from 2.80 to 0.94.
- Given whole weights, it keeps only the largest entries and treats the rest as zero. With a 10% budget the norm fell from 2.80 to 1.99. The default
  budget covers 1.3% of the real model.
- A peer one round late gets an error, although the docs promise a tolerance of two rounds. The tests use 16 parameters, where everything fits.
- The `--diloco-inner` option only adds a label to the upload (C:4887). The live server's own merge code is separate and correct (6.1).

### Debatable

**9.11 DEBATABLE (opt-in): SOLO and MOSAIC are not what the README says volunteers run.** It says a volunteer trains "its module" or "one contiguous
slice". The client trains all of them, one after another (`crowd_paradigm.py:150-185`), so the promised saving per volunteer is not there. The
function that trains one module has no caller (`crowd_solo.py:275`).
- SOLO uses a linear helper head. The paper's main setup uses two transformer blocks, and reports a gap of 8.6-13.5% with a linear head
  against 2.7-5.2% with three blocks. The paper also does not tie input and output embeddings, and this model does.
- The helper heads are rebuilt from random values at the start of every round, because the client rebuilds the model. I did not measure the cost.

**9.12 DEBATABLE (opt-in): MOSAIC is unstable at its defaults in my test.** It gained a lot in the first round, then got worse, with updates about 20
times larger than ordinary training. The defaults were tuned on a larger model, so this may not carry over. Its "no peer can push harder than
the typical one" protection clips updates inside a single client, so it protects nothing across volunteers.

**9.13 DEBATABLE (opt-in, off): training on the server's check data.** `anchor_step.py` suggests that the server take training steps using the held-out
data it keeps for checking. Those data could then no longer be used to check anything. The code does not force this, because the operator supplies the
batches. Use separate data.

### Not tested

Any method at full size or on a GPU, memory use of multi-token prediction, the anchor step, mixed methods in one pool, and the notes' own numbers.

### Leads for later steps

- **Step 10:** the README lists five training methods and describes SOLO and MOSAIC as per-module training (9.11).
- **Step 11:** the method files are identical in client 4.10 (`0a996d6`), and the lines behind 9.6 and 9.7 are still there. I did not run that version.

## Step 10: claims against evidence

Method: compared the client and server READMEs, `docs/ARCHITECTURE.md`, `docs/technical_paper.md`, `docs/DATA.md`, the website's loss display and the
benchmark charts with the code defaults, `data/rounds.jsonl`, the saved live data, the public CrowdEval repo (`56b0eaa`) and the Qwen2.5 and Qwen3
technical reports. Scripts: `audit-tests/step10_*.py`. I did not rerun any benchmark.

**Answer: the project is candid about its model's weakness, and the model facts are right. The comparison charts show Qwen much weaker than
Qwen's own reports do, the v1.5 chart does not support "good at general english", and the documents describe older settings.**

### Correct

**10.1 CORRECT: the model description.** The server builds exactly the 657,787,392 parameters and the 350,000,640-parameter engram given in the paper.
Layers, width, heads, context, vocabulary and tied embeddings match too. The paper itself says that "1 B parameters" overstates the model's capacity.

**10.2 CORRECT: the technical paper states its limits openly.** It says that the coordinator is trusted, that poisoning resistance is modest, that the
training settings are not a validated optimum, and that quality claims without evaluation are unsupported. It also says AI wrote part of it.

**10.3 CORRECT: the evaluation method for the project's own model.** CrowdEval uses the standard lm-evaluation-harness on full test sets, with fixed
seeds, the checkpoint hashes and the raw results for five Crowd-v1 checkpoints. Its forward code has the engram and the same structure as the
client. The Crowd-v1 chart is within 0.6 points of the published step 360 result on every task.

**10.4 CORRECT: weak results are shown.** The charts show the project's model behind Qwen on most tasks, with 0.1% on LAMBADA for v1.5 and 1% on GSM8K for v1.

**10.5 CORRECT: training loss is labelled as such.** When no held-out value exists, the website switches its label to "Training loss" and adds "not
held-out" (`docs/index.html:4259`, `:4275`). `data/rounds.jsonl` marks all 53 rounds "unverified", with an empty checked loss. That file covers
Crowd-v1 rounds 286-338, not the current run.

**10.6 CORRECT: the anchor-step claim is qualified.** The README says it beat ordinary training at equal rounds (5.5941 against 5.7631) and to leave it off when
tokens are the limit. The source note agrees, and shows ordinary training ahead at equal tokens (5.5286 against 5.5941).

### Problems

**10.7 PROBLEM (published charts, medium): the Qwen scores are typed in by hand, and several are far below Qwen's own reports.**

| Test | Model | Project's chart | Qwen's report (base model) |
|---|---|---|---|
| MMLU | Qwen2.5-0.5B | 27.2 | **47.5** |
| MMLU | Qwen3-0.6B | 43.5 | **52.8** |
| GSM8K | Qwen2.5-0.5B | 11.2 | **41.6** |
| GSM8K | Qwen3-0.6B | 33.0 | **59.6** |
| HellaSwag | Qwen2.5-0.5B | 47.7 | 52.1 |
| WinoGrande | Qwen2.5-0.5B | 54.0 | 56.3 |
| GPQA | Qwen2.5-0.5B / Qwen3-0.6B | 21.0 / 24.0 | 24.8 / 26.8 |

- They are constants in `plot_benchmark.py` and `plot_hard.py` (CrowdEval). The repo has no result file or source for them. One script calls
  its numbers "approximate", but the charts do not.
- Different test settings can explain a few points. I have no evidence that they explain 20 or 30, and none that the error was deliberate.
- Every difference I could check makes the project's model look closer to Qwen than it is. I did not check the Qwen3.5-0.8B numbers.
- Fix: run the Qwen models through the same script and publish those result files.

**10.8 PROBLEM (README, medium): "good at general english" is not supported by the chart above it.**
- The v1.5 chart is at or near random guessing on five of the six tests: MMLU 22.9 (guessing gives 25), HellaSwag 25.3 (25), PIQA 51.5 (50),
  WinoGrande 50.9 (50), ARC-Easy 29.0 (about 25). LAMBADA is 0.1.
- The sentence names Crowd-v1 and dates from 23 November. The v1.5 chart replaced the older one on 28 November. Crowd-v1 was above guessing on
  HellaSwag, PIQA and ARC-Easy, but at or below it on MMLU and WinoGrande.
- In fairness, a low score is expected so early. The chart was added around update 37, after about 9.7 B tokens. The run has since passed 1,510
  updates and 19.7 B tokens, so the chart is also out of date.
- The v1.5 result file is not public (`docs/benchmarks/benchmark.txt` is empty), so I could not check the chart's numbers.
- Fix: state the step and token count on the chart, draw the guessing level, and reword the sentence.

**10.9 PROBLEM (docs, medium): the documents describe older settings.** This extends 1.7, which covers the READMEs.

| Topic | Document | Code default |
|---|---|---|
| Server learning rate | 1.0, "current" (paper 5.1) | 3.0, with momentum 0.9 that the paper does not mention (S:1161, S:293) |
| Accumulation | 32 (paper 4.2) | 8 (S:1264) |
| Pool size | 3 (paper, README) | 2 (S:1299) |
| Longest round | 4 h (paper, server README) | 3 h (S:1171) |
| Clip on an applied update | 1,200 (paper 5.2) | 12,000 (S:1165) |
| Upload format | Dense bf16 with gzip (paper 4.5) | 2-bit sparse, chosen by the server |
| Sparse uploads | "Off by default", "the dense default stays" (README) | On by default, through the server's codec setting |
| No flags | "Behaves exactly as it did in v1" (README) | Uploads are sparse and the batch is four times smaller |
| Current model | Crowd-v1 (README, paper) | Crowd-v1.5 (C:696, S:265) |
| Benchmarks | "Not published" (paper 10) | Published in the README |

- The paper names client 3.4 and server 2.3 as its scope, which explains much of this. It was still edited on 30 November, and says it describes
  "what the code actually does".
- Seven client optimizer settings in the README exist nowhere but there, including the claimed automatic switch to SGD. The client always uses AdamW
  for the main weights. They are still listed in client 4.10.
- The paper's known issue about engram scaling by the number of pools looks fixed (S:5368-5376), so the paper is too harsh on itself there.
- Fix: generate the settings table from the code, and test that every documented variable is read.

### Debatable

**10.10 DEBATABLE (low): the GSM8K and GPQA chart uses 100 questions by default.** At 23% the standard error is about 4 points, so its GPQA differences
mean little. The chart does not say so. It is in the repo, but I found no page that shows it.

**10.11 DEBATABLE (low): "500 B tokens".** The corpus has 565.9 B tokens, so the figure is fair as a count. Only 299.9 B are unique (4.7).

### Not tested

The benchmark scores themselves, Qwen3.5-0.8B's published scores, the translated pages, and the numbers in `research/` beyond those cited.

### Leads for step 11

- Merge 1.7, 9.11 and 10.9 into one documentation finding.
- 10.7 concerns CrowdEval, a third repo, at `56b0eaa`.

## Step 11: recheck

Method: rechecked every PROBLEM. I reran the scripts for 4.7, 6.7-6.10, 7.8-7.10, 8.8 and 9.7-9.10 and got the same results. I reread the source or
data for 1.7, 1.8, 2.13, 4.8, 7.7, 7.11, 8.7, 9.6 and step 10. Then I repeated the key tests on the newest public code: client 4.11 (`f1b2825`)
and server `de4bb5b`, both from 2026-12-04. Scripts: `audit-tests/step11_*.py`.

### New finding

**11.1 PROBLEM (newest server file, high if deployed; not live when checked): it drops about two weeks of work and merges nothing.**
- `de4bb5b` ("Update server.py", 2026-12-04 20:57 +0100) differs from the version of 22 November (`026a4a9`) by 142 lines, and from the
  audited version by 2,219. It adds country statistics and a stricter check to what looks like an old copy. I do not know whether that was intended.
- Gone: merging as pools complete, sparse uploads, the round weight budget, password recovery, the residual initialisation fix and others.
  Accumulation is 32 again, server lr 1.0, momentum 0.
- It discards every update when no evaluator is connected (`server.py:3953`), and nothing connects one. In my test, a pool of two readable
  updates was discarded whole. The strictness looks deliberate ("never merging"), but alone it would stop training.
- 80 of its own tests fail and 230 pass. For the audited version it was 20 and 290.
- **The live run was not using it.** In the 70 minutes after the commit, the public log shows 37 merges of one pool each, at lr 2.99 and momentum 0.9.
- Fix: restore `34ce013`, then add the new parts to it.

### What changed in client 4.11

| Finding | Now |
|---|---|
| 4.6 repeated data | **Fixed.** 0% repeats for all card sizes (was 31-75%). A pool that mixes old and new clients reads different windows |
| 3.9 resume fails | **Saving and resuming work**, exactly, if the server has not moved. The risk I warned about is now real: if it has moved, the upload partly undoes its progress (cosine 0.71 with the reverse). Still off by default |
| 5.1-5.3 compression | A finer 2-bit scheme (`c2aa510`); its accuracy gain is the commit's claim. I confirmed that the audited server decodes it, and that sent plus kept still equals the update (2e-4) |
| 6.6 NaN or infinite values | The client now skips such steps and never uploads them (`b9a78f2`). Its 9 tests pass |
| 3.1 training round | Still matches an independent loop, to 1e-6 |
| 10.8 benchmark chart | Replaced by a newer one: MMLU 23.1, HellaSwag 26.9, PIQA 53.5, WinoGrande 52.4, ARC-Easy 32.0, LAMBADA 1.0. ARC-Easy is now clearly above guessing. The sentence and the missing step number remain |
| 1.7, 1.8, 8.9 (`test_client_paradigm.py`), 9.6-9.11, 10.7, 10.9 | Unchanged |

In my container 5 client tests fail under the CI command: 3 need `git`, 1 looks for a log text that is no longer there, and 1 I did not trace.

### Live data

- The public log has 80 round records without an evaluation (78 before), and none of its 176 merges rejected an update. 7.7 and 6.7 still hold.
- The run was at step 1,686 and 20.5 B tokens. I did not repeat the held-out measurement after step 1,510.

## Step 12: why the live model converged strangely (follow-up question from the maintainer)

Method: measured how far identical slices of the published weights moved across 39 public snapshots (4.4 M weights from 20 matrices,
token embeddings and the engram), read the server code deployed at each date, and measured held-out loss at four more snapshots with the step 7
method (same 48 texts). Scripts: `audit-tests/step12_*`.

**Answer: one oversized update on 2 December made the model much worse, and it took about a day and a half to recover. Separately, the run has
had very few training steps in a row, which explains the slow progress and the flat training loss since then.**

**12.1 PROBLEM (live, high, fixed since 3 December): an update applied at about 5 times its intended size damaged the model.**

Held-out loss (lower is better) on the same texts:

| Step | Date | Corpus text | `ng-eval-v1` |
|---|---|---|---|
| 48 | 30 Nov | 4.239 | 5.678 |
| 66 | 2 Dec 01:50 | 4.268 | 5.739 |
| **68** | **2 Dec 07:50** | **5.496** | **6.710** |
| 94 | 2 Dec 16:52 | 4.816 | 6.046 |
| 252 | 2 Dec 22:56 | 4.479 | 5.962 |
| 378 | 3 Dec | 4.337 | 5.849 |
| 1209 | 3 Dec | 4.015 | 5.634 |

- From step 66 to 68 the loss rose by 1.23 ± 0.12 on corpus text, with all 36 texts worse, and by 0.97 ± 0.03 on `ng-eval-v1`, with all 12 worse. The model was
  back to its 30 November level only around step 1,209.
- In the same two updates (round 445) the sampled weights moved 68.6 units of 1e-4 (root mean square). All training before had moved them 36.8.
  The move had no relation to earlier training (cosine 0.00), and one weight changed by 0.09, against a typical size of 0.02.
- Cause, from the code on `main` then (`f6af1a3`, `server.py:4871`): in online mode each pool's weight was its tokens divided by the previous round's
  tokens, with no limit. Round 444 had 2.8 M tokens and round 445 15.1 M, so the round was applied at 5.4 x lr 3 = about 16 average client updates
  instead of 3.
- Not every round with a large ratio produced a jump (rounds 437 and 449 did not). A restart resets the estimate to 200 M tokens, which fits, but I
  cannot see restarts in the public data. I also cannot rule out that one of the four updates in round 445 was itself bad. The size of the step
  matches the scale factor.
- Fixed by the round weight budget of `34ce013` (3 December), which caps a round at 1.0. That cap has its own drawback (6.10).
- This explains the rise in held-out loss between steps 48 and 378 that step 7 could not explain (7.7). A held-out check would have caught it within one round.
- Weights still carry it: 59% of the squared distance from step 1 to step 1,686 in the sampled weights comes from this jump.

**12.2 DEBATABLE (live, the main limit on progress): very few training steps in a row.**
- Averaging many clients is like one large batch. Progress depends on how many such steps are taken one after another, not only on tokens.
- From 22 to 30 November (round merging, accumulation 32): 47 updates for 12.5 B tokens, about 1,250 sequential optimizer steps in total.
- Since 2 December (online merging): about 4,500 more. Before the weight cap of 3 December a round gave about 190-890 steps, after it about 150-240. Each
  round now takes 3 hours.
- So 20.5 B tokens bought about 5,700 sequential steps at lr 1e-4. Training on them one batch of 32,768 tokens at a time would mean about 620,000.
- Measured movement agrees: about 4-6 units per round before the cap and 2-5 after, with consecutive rounds less aligned after it (cosine 0.35-0.49 before,
  0.18-0.28 after).
- This makes the flat training loss expected, not strange. Held-out loss still falls slowly (7.1).
- For: a cap protects against jumps like 12.1, and volunteers cannot run more steps in a row. Against: step 6 found lr 10 better than 3 in the toy test, and the
  simulation in step 8 needed twice as many client rounds as one client alone.
- Options, to test first: more local steps per pool, a larger budget or learning rate once a held-out check guards against regressions, and an outer
  optimizer with real momentum at a lower learning rate (6.8).

**12.3 The duplicated data (4.7) is not the cause.** Each pool reads a small random slice, so few duplicates have been read twice yet.
