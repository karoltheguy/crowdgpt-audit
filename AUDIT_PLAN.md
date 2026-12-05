# CrowdGPT training audit: plan and progress

**Question to answer:** does CrowdGPT properly use established techniques to train an LLM?

**Status:** all 11 steps done. The result is in `AUDIT_REPORT.md`, the evidence in `AUDIT_FINDINGS.md`.

## How to resume in a new chat

Open Claude Code in the folder that holds this file and both repos, and say:

> Read AUDIT_PLAN.md and continue the audit from the next unchecked step.

Instructions for Claude:
1. Read this whole file, then `AUDIT_FINDINGS.md` if it exists.
2. Check that both repos are still at the commits below. If not, tell the user and
   check whether the changes affect completed steps.
3. Do the next unchecked step. Write its findings to `AUDIT_FINDINGS.md` as you go.
4. When it is finished, tick it, update **Status**, and add a line to the session log.

## Code being audited

| Repo | Path | Commit |
|---|---|---|
| Client | `CrowdGPT` | `c687e7b03b4106b371015783d40b42b6c8f2f6f1` (2026-12-02) |
| Server | `CrowdGPT-Server` | `34ce01326968b9c0cd12b7fc60a37d49d8e496f5` (2026-12-03) |

Line numbers below are for these commits.

**The client has moved on (seen 2026-12-04).** Its working tree is now at `0a996d6` (client 4.10), about 25 merged pull requests later,
on the user's branch. All findings and line numbers stay tied to `c687e7b`: read it with `git show c687e7b:<file>` or `git archive c687e7b`,
not from the working tree. By commit title only, **not checked**, these may resolve or change earlier findings:

| Commit | Title | Finding |
|---|---|---|
| `4565eb7` | read a cohort's slice once per pass, sized to the task | 4.6 |
| `f3d0723`, `1aec1dc`, `a1cb68d` | restore unit checkpointing for wrapped optimizers | 3.9 (including its "do not fix only the missing methods" warning) |
| `c2aa510` | spend all four SPK2 codes on top-k values | 5.1-5.3 |
| `b9a78f2` | never step or upload NaN/Inf weights | 6.6 |
| `a8e01b4` | run the chunk pacing tests without numpy | 8.9 |

Step 11 must recheck these against the newer client before reporting them as open. Server repo: still `34ce013` locally, not fetched.

## Ground rules (from the user)

- **Do not make up problems. Do not leave out good points.**
- Record what is correct with the same care as what is wrong.
- Every finding needs a `file:line` reference, plus a test or paper where relevant.
- Try to disprove each problem before recording it. Look for comments, tests, docs or
  experiments that justify the choice, and check the other repo for compensating code.
- Unusual is not the same as wrong. Judge against what the project is trying to do
  (volunteer hardware, untrusted peers, no budget).
- Docs and comments are claims, not evidence. Check them against the code.
- Do not modify either repo. Keep test scripts in the session scratchpad. Do not contact
  the live coordinator or submit anything to it. Do not open or print `.env` files.

Each item gets one label:

| Label | Meaning |
|---|---|
| CORRECT | Verified to be implemented properly |
| PROBLEM | Confirmed defect, with evidence and its practical impact (high / medium / low) |
| DEBATABLE | Works, but there is a real trade-off; give both sides |
| UNVERIFIED | Could not be determined; say what would settle it |

Also note whether each item is on the **default** path, **opt-in**, or **experiment only**.

## Steps

### [x] 1. Map what really runs
- Follow one round end to end: task, weights, data, training, delta, upload, cross-check,
  merge, publish.
- List the defaults on both sides, and which settings the server sends to clients.
- Sort features into default, opt-in and experiment only (SparseLoCo, MTP, SOLO, MOSAIC,
  DUST, JEPA, ReLoRA, DiLoCo, anchor step, `client_legacy.py`).
- Start: client `fetch_task_metadata` (3079); server `_build_task_payload` (2814),
  `_complete_pool_sync` (3181), `apply_round_aggregation` (5152).

### [x] 2. Model architecture
- Attention, causal masking, position encoding, normalization, SwiGLU, weight tying,
  initialization, and the engram memory.
- Start: client `GroupedQueryAttention` (2529), `SwiGLU` (2602), `Block` (2608),
  `EngramMemory` (2617), `SotaGPT` (2654).

### [x] 3. Local training step
- Label shift, loss scaling, gradient accumulation, clipping, mixed precision, optimizer
  settings, weight decay groups, learning rate, and out-of-memory fallbacks.
- Start: client `_chunk_ce` (3420), `_fwl` (3438), `_train_step_safe` (3539),
  `_OffloadAdamW` (3825), `_build_optimizers` (3884), `_clip_base_grads` (3910);
  server `_server_lr` (3712).

### [x] 4. Data
- Tokenizer, document boundaries, padding, shard assignment, repeats, coverage, data mix,
  and possible overlap between training and eval data.
- Start: client `StreamingShardDataset` (2792), `docs/DATA.md`; server
  `initialize_dataset` (2194), `_cohort_seed` (1376).

### [x] 5. Delta creation and compression
- Delta sign and base weights, bf16 precision loss, sparse selection, error feedback, and
  whether client encoding matches server decoding.
- Start: client `_sparse_base_block` (4022), `_spk2_base_block` (4062),
  `_write_base_delta_bf16` (4115), `_engram_sparse_delta` (4168), `crowd_sparse.py`;
  server `_decode_delta_chunk` (666), `docs/SPARSE_DELTAS.md`.

### [x] 6. Cross-check and merge
- Outlier rejection, pool merging, weighting, step scaling, norm limits, outer optimizer,
  outer momentum, and optimizer state between rounds.
- Consider that pool members train on the same shard: what it costs and what it buys.
- Start: server `_run_pool_cross_check` (2901), `_merge_pool_deltas` (2547),
  `compute_max_allowed_norm` (3721), `outer_momentum` (4815),
  `apply_round_aggregation` (5152), `_step_scale` (6731), `outer_step.py`, `krum_stream.py`.

### [x] 7. Evaluation and loss gate
- Held-out set quality, how the gate accepts or rejects a round, and what happens when the
  evaluator is unavailable.
- Start: server `_query_evaluator` (3813), `_finish_with_loss_check` (3832),
  `tools/eval_service.py`; client `crowdgpt_ng/eval.py`, `crowdgpt_ng/loss_gate.py`.

### [x] 8. Run the tests and small experiments
- Run both existing test suites. Separate real failures from missing dependencies.
- CPU checks using the project's own code on a tiny model:
  - can it overfit one batch?
  - does changing a future token affect earlier outputs?
  - do accumulated gradients match one full batch?
  - does a delta survive client encoding, server decoding and merging?
  - does a small simulated multi-client run reduce held-out loss?

### [x] 9. Opt-in methods (brief)
- Compare each one with its paper in `CrowdGPT/research/`, where there is one.
- Start: `crowd_diloco.py`, `crowd_mtp.py`, `crowd_solo.py`, `crowd_mosaic.py`,
  `crowd_dust.py`, `crowd_jepa.py`, `crowd_relora.py`; server `solo_check.py`,
  `anchor_step.py`.

### [x] 10. Claims against evidence
- Compare the README, `docs/ARCHITECTURE.md`, `docs/technical_paper.md` and benchmarks with
  the code and with `data/rounds.jsonl`.

### [x] 11. Final report
- Recheck every PROBLEM from scratch, then recheck that strengths are fully represented.
- Write `AUDIT_REPORT.md`: a direct answer to the question, what is done well, confirmed
  problems by impact, debatable choices, what could not be verified, and suggested fixes.

## Known limits

- The maintainer says the live server sets no environment variables, so the code defaults apply (finding 1.9). The
  deployed file could still differ from the audited commit.
- The README in the server repo cites `approach-fix/PLAN.md` "in the audit sidecar". It has
  not been located, so treat measurements attributed to it as claims until checked.

## Session log

- 2026-12-03: plan written from file and function listings only. No audit steps done.
- 2026-12-03: step 1 done by reading code; no tests run. Leads for later steps are at the end of
  the step 1 section in `AUDIT_FINDINGS.md`.
- 2026-12-03: step 2 done, with CPU tests and slices of the public live checkpoint. Scripts and
  how to run them are in `audit-tests/`. Torch is available through the local container image
  `localhost/crowdgpt:cpu`; do not touch the running `crowdgpt` container.
- 2026-12-03: step 3 done, with CPU tests that drive the real round function. The user has asked the
  maintainer for the live server settings and is waiting for a reply; when it arrives, update 1.9.
- 2026-12-04: step 4 done, using only public Hugging Face data. Server branches other than `main` may
  hold unmerged fixes (example: `ff4471d`), so check them before recording a problem.
- 2026-12-04: step 5 done. The server can be imported in the container from a scratch copy once `slowapi`
  is installed (see `audit-tests/README.md`). Step 6 should start with the momentum question (5.7).
- 2026-12-04: step 6 done, using the real merge code, the live run's public log and a toy comparison. The maintainer
  replied that all settings are in the code, so 1.9 is updated. `public_log.json` on Hugging Face is a good source
  for live behaviour; it holds only the latest 1,000 events. Step 7 should start from 6.7.
- 2026-12-04: step 7 done, using the real gate code and five public snapshots of the live model. Main results: held-out loss
  is still improving, and the loss gate must not be switched on in `online` mode (7.8). Step 8 should run both test suites first.
- 2026-12-04: step 8 done. Client tests are healthy; 20 server tests fail, 19 outdated and 1 caused by 7.10. A simulation through the
  real client and server code reduces held-out loss. Step 9 is brief: opt-in methods against their papers.
- 2026-12-04: step 9 done, on the audited commit. The opt-in methods are off by default; MOSAIC and DUST uploads would be refused, ReLoRA is
  almost inert, and multi-token prediction is weighted 8 times too high. Step 10 compares claims with code and data.
- 2026-12-04: step 10 done. Model facts are right and limits are stated openly. Qwen baselines in the charts are far below Qwen's reports, and the docs
  describe older settings. After step 11 the user wants the full audit pushed to a repo on their GitHub: ask for name and visibility first.
- 2026-12-04: step 11 done. All problems rechecked, also against client 4.11 and server `de4bb5b`. Repeated data reading is fixed. The newest
  server file drops about two weeks of work (11.1) and should not be deployed. The report is in `AUDIT_REPORT.md`.
- 2026-12-05: follow-up for the maintainer (step 12): one oversized update on 2 December explains the held-out rise; the run is short of
  sequential steps. Added to the findings and the report.
