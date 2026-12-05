# CrowdGPT training audit: report

**Question:** does CrowdGPT properly use established techniques to train an LLM?

**Answer: yes for the training itself, not yet for checking it.** The model, the local training, the compression and the merging are recognised
techniques, and the default path implements them correctly. The live model is learning. The weak parts are around the training: nothing checks the updates that
volunteers send, nothing measures the live model on held-out text, and the server's tests do not run automatically.

**Urgent:** the newest server file in the public repo (`de4bb5b`, 4 December) should not be deployed as it is. See problem 1.

## What was audited

| | Audited version | Also checked on 4 December 2026 |
|---|---|---|
| Client | `c687e7b` (4.9) | `f1b2825` (4.11) |
| Server | `34ce013` | `de4bb5b` |

The maintainer said that the live server uses the values in the code. The live public log matches the audited version's learning rate, momentum, merge mode
and check status. I could not confirm that the deployed file is identical.

I read the code, ran the project's own functions on a tiny CPU model, and compared them with independent calculations. I also used public data from
Hugging Face. I did not contact the live server or change either repo. Numbers in brackets refer to `AUDIT_FINDINGS.md`, which has the evidence, file and
line references, and limits.

## What is done well

**Training**
- The model is a sound modern decoder: causal attention, rotary positions, grouped-query attention, SwiGLU and tied embeddings all passed tests against
  independent code (2.1-2.7).
- A real training round matches an independent loop to about 1e-6, including accumulation, clipping, AdamW and the engram table (3.1). This also holds for
  client 4.11.
- Recovery from running out of GPU memory is careful (3.4).

**Data**
- Tokenization was exact on all 1,828 documents sampled. The corpus mixes web text, code and maths from known open sources (4.1-4.4).
- I found no sign that evaluation text leaked into training (4.5).

**Distributed training**
- The design follows DiLoCo and SparseLoCo, which suit slow home connections. Uploads shrink from 1,255 MB to about 45 MB for the base weights (1.1, 5.5).
- Client and server agree on the compressed format, and what is not sent is kept for later rounds (5.1, 5.2).
- The merge arithmetic is right, the server learning rate is reasonable, and old updates are limited (6.1-6.4).
- A simulation through the real client, upload and merge code reduced held-out loss from 6.226 to 5.605 (8.4).

**The live model is improving.** From step 48 to step 1,510, its loss on corpus text fell from 4.239 to 3.953, and it was still falling (7.1).

**Practice**
- The client has a large test suite that runs on every push (8.5).
- The project reports weak results openly, including experiments that failed (9.3, 9.4), and its paper lists its own limits (10.2).
- Problems get fixed quickly: during this audit the maintainers and contributors fixed repeated data reading (4.6) and NaN uploads, and made resume work.

## Confirmed problems

"Live" means it affects the current run. Severity is my judgement.

### Fix first

**1. The newest server file drops about two weeks of work and merges nothing (11.1). High if deployed; not live when checked.**
It looks like new features added to a copy from 22 November. Without an evaluator it discards every update, and none is connected. 80 of its own tests fail.
*Fix:* go back to `34ce013` and add the new parts to it.

**2. Nothing checks the updates volunteers send (1.6, 6.7). Live; high for safety, no effect on honest training.**
The check needs an evaluator that does not exist, so it accepts everything readable. It kept a random update 1,000 times larger than the honest one beside it.
Only basic limits remain. I did not measure what an attack could do.
*Fix:* connect an evaluator to the existing `solo_check.py`, which is sound. Until then, set the size limit closer to what honest clients send. Do not
go back to the old distance check: it would reject most honest pairs.

**3. The live model is not measured on held-out text (7.7). Live; medium.**
None of the 80 public round records has an evaluation. Training loss misleads: between steps 48 and 668 it fell by 0.88 while held-out loss got slightly worse.
*Fix:* score each published snapshot on a fixed set, outside the server. The public weights are enough.

**4. Do not switch on the loss gate yet (7.8). Off today; high if switched on.**
In the live merge mode it never runs, and it also stops regular checkpoints. The project's runbook recommends switching it on.
*Fix:* evaluate at the end of each round, and keep writing checkpoints.

**5. The server's tests do not run automatically (8.7). Medium.**
20 failed on the audited version. 19 were outdated or had test faults, and they hid one real bug (7.10). Running them on every push would also have caught problem 1.

#### Why the live model converged strangely (added after the maintainer's question)

**One update on 2 December made the model much worse (12.1). Live; high; fixed since 3 December.**
Pools were weighted by their tokens divided by the previous round's, with no limit. After a near-empty round, two updates counted as about 16 client
updates instead of 3. Held-out loss on corpus text jumped from 4.27 to 5.50, worse on every text measured, and recovered only around step 1,209 a day and
a half later. This is the rise in held-out loss that problem 3 could not explain. The weight cap of 3 December prevents a repeat.
*Lesson:* a held-out check would have caught it within one round (problem 3).

**The run has had few sequential steps (12.2). Live; the main limit on progress.**
20.5 B tokens bought about 5,700 sequential optimizer steps at lr 1e-4, because clients are averaged in parallel. Since the cap a round gives about
150-240 steps every 3 hours. This is why training loss looks flat. Ways to get more progress per round should be tested once a held-out check exists.

## Published claims

**6. The Qwen scores in the benchmark charts are too low (10.7). Medium.**
They are typed in by hand, without a source. On MMLU, Qwen2.5-0.5B is shown at 27.2, and Qwen's report says 47.5. On GSM8K it is 11.2 against 41.6. I have no
evidence that this was deliberate. *Fix:* run the Qwen models through the same script.

**7. "Good at general english" is not supported (10.8). Medium.**
In the newest chart the model is near random guessing on four of six tests, above it on ARC-Easy, and at 1% on LAMBADA. That is normal this early.
*Fix:* reword it, and show the training step and the guessing level on the chart.

**8. The documents describe older settings (1.7, 9.11, 10.9). Medium.**
Examples: server learning rate 1.0 (it is 3.0), accumulation 32 (it is 8), pools of 3 (they are 2), and seven client settings that do not exist.

### Smaller problems on the default path

| Problem | Severity | Suggested fix |
|---|---|---|
| Once a round's weight budget is used, later pools count for nothing (6.10) | Low, medium if the fleet grows | Scale by the current round's tokens |
| 2,659 of 5,649 data files are exact copies: 299.9 B unique tokens, not 565.9 B (4.7) | Low, grows with training | List each file once |
| The outer momentum is not DiLoCo's: it looks back one update only (6.8) | Low | Set it to 0 or correct the comments. Do not switch to the textbook form at lr 3.0 |
| The half weight for unchecked updates does not reach the engram (6.9) | Low | Apply the weight after averaging |
| Undoing weights does not always undo the momentum (7.10) | Low | Also delete the momentum file |
| Undoing a bad update also discards up to 9 good ones, and the step counter is then wrong (8.8) | Low, rare | Save the step with the checkpoint |
| The correction for optimizer steps is inactive, because clients never send the count (1.8) | Low | Send it or remove it |

### Only in optional, self-hosted or new runs

| Problem | Severity if used | Suggested fix |
|---|---|---|
| MOSAIC and DUST report a loss 8 times too high, so the server refuses their uploads (9.6) | Medium | Return the scaled loss |
| Multi-token prediction counts 8 times too much (9.7) | Medium | Scale it like the main loss |
| The server's own evaluation tool ignores the trained engram (7.11) | Medium | Use the client's evaluator |
| Resuming a task after the server has moved on partly undoes its progress (3.9, 11) | Low | Save which weights the task started from, and discard the checkpoint if they differ |
| The published held-out loss can belong to an earlier round (7.9) | Low | Publish this round's value or nothing |
| ReLoRA barely learns at the client's settings (9.9), and DUST repeats its noise (9.8) | Low | Raise the learning rate; pass the step number |
| The unused DiLoCo coordinator class does not work as described (9.10) | Low | Fix or remove it |
| A new run's engram starts as a copy of the token embeddings (2.13) | Low | Use a different seed |
| Without a token or local data, a self-hosted server can assign missing files (4.8) | Low | Remove the 10 missing numbers |

## Fixed in client 4.11

- **Repeated data (4.6).** Pools read 31-75% repeated samples, depending on the card. Now it is 0%. Pools that mix old and new clients read different
  samples until everyone updates.
- **NaN or infinite values (6.6).** The client now stops them before upload.
- **Resume (3.9).** It works, with the remaining risk in the table above.

## Reasonable choices with trade-offs

- **Both members of a pool train on the same data (6.11).** That only pays off if their updates are checked (problem 2). It cost nothing measurable in my small test.
- **The optimizer restarts every round (3.6).** This fits volunteers who come and go, and cost nothing at the project's learning rate in my test.
- **v1.5 started without the usual scaling of residual layers (2.10).** It is fixed for new runs, and restarting would waste the work done.
- **The engram is 35% of all parameters and crowded (2.11).** It does help the live model (7.2). No one has tested a model trained without it.
- **Unsent changes are lost when a client closes (5.8),** and only 10% of engram rows are sent (5.9).
- **The evaluation set is almost all fiction (7.12).** It suits comparisons between rounds, but says little about code, maths or web text.
- **SOLO and MOSAIC train every part on each client (9.11),** so volunteers do not get the saving the README describes.

`AUDIT_FINDINGS.md` has the rest (3.7, 3.8, 4.9, 4.10, 5.7, 5.10, 6.12, 7.13, 7.14, 8.9, 8.10, 9.12, 9.13, 10.10, 10.11).

## What I could not verify

- The exact file running on the live server.
- Anything on a real GPU, at full size, or with 8-bit AdamW.
- How much damage a deliberate attack could do.
- The benchmark scores themselves. I did not rerun them.
- Small toy comparisons show direction, not size. The held-out figures come from few text samples.

## How this audit was made

It was carried out by Claude (Anthropic's AI model) in Claude Code, at the request of the repo owner. Each problem was tested or reread a second time
before this report. Please check the evidence before acting on a finding. The scripts are in `audit-tests/`.
