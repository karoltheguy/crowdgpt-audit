Audit test scripts. They expect a work folder mounted at `/w` containing:
`client/` and `server/` (copies of the tracked files, made with `git archive`), `t/` (these
scripts) and `hf/` (files downloaded by the two fetch scripts, run with `python3 -I <script> <hf folder>`).

    podman run --rm --network=none --memory=3500m --security-opt label=disable \
      --entrypoint python -v <work folder>:/w -e HOME=/tmp localhost/crowdgpt:cpu /w/t/step2_arch.py

Use copies, not the real repo: importing `client.py` cleans its own `checkpoints` folder.

Step 3 scripts (same command, different file name): `step3_round.py` (real round against an
independent loop, partial group, out-of-memory, offload optimizer, resume), `step3_resume_oom.py`
(imports `step3_round.py`, so keep both in `t/`), `step3_adam_reset.py` (toy optimizer comparison,
about 17 minutes). They need `hf/chunk0.bin`, `chunk1500.bin` and `chunk4000.bin`.

Step 4 scripts: `step4_fetch.py <hf4/s>` downloads chunk sizes, hashes and 96 slices of 1 MiB;
`step4_dups.py <hf4/s>` checks duplicate files (both run with `python3 -I`, public Hugging Face only).
`step4_data.py`, `step4_sim.py` (need Qwen3's `tokenizer.json` in `hf4/tok/`) and `step4_repeat.py`
(toy re-reading test, uses the step 2 chunks) run in the container like the others.

Step 5 scripts: `step5_e2e.py` (real client round, upload handler and merge; needs `slowapi` and its
dependencies installed with `pip install --target` into `/w/pydeps`, `cryptography` into `/w/pydeps2`),
`step5_engram.py` (rows touched per pool) and `step5_toy.py` (compression comparison, about 15 minutes;
needs `step4_repeat.py` in `t/`).

Step 6 scripts: `step6_server.py` (real server merge code on small vectors; same setup as `step5_e2e.py`, and it
lifts the free-disk guard, which otherwise silently turns momentum off in a small container), `step6_toy.py <seed>`
(online merge comparison, needs `step4_repeat.py` in `t/`), and `step6_live.py <folder>` / `step6_budget.py <folder>`,
run with `python3 -I` on a folder holding `public_log.json` and `loss_history.json` from the public
`Vxtzq/Crowd-v1.5` repo (revision `9bf8031`).


Step 7 scripts: `step7_gate.py` (real round watchdog and loss gate with a stubbed evaluator; needs `step6_server.py` in
`t/`), `step7_heldout.py` (held-out loss of one live snapshot on CPU, about 15 minutes each), `step7_parity.py` (checks
that script against the project's own model), `step7_hist.py` (lists the public weight commits), `step7_run.sh` (downloads,
measures and deletes five snapshots, about 10 GB in total; its paths point to the session scratchpad and need editing) and
`step7_paired.py <log>` (paired comparison). Raw results: `step7_heldout_results.log`.


Step 8 scripts: `step8_basic.py` (overfit, causality, accumulation), `step8_pipeline.py <rounds>` (many clients through the real
client, upload handler and online merge; about 8 minutes per round of 10 pools), `step8_refs.py` (reference losses for it),
`step8_revert.py` (what the norm guard restores). They need the earlier `step3_round.py`, `step5_e2e.py` and `step6_server.py`.
The suites: `step8_run_suites.sh server|client` runs one pytest process per file on `git archive` copies (add `-s` for client files
that replace stdout), `step8_hist.sh <commits>` runs three server test files at older commits, `step8_oldset.py` is a pytest plugin
restoring the settings the older tests expect, `step8_delbuf.py` deletes the momentum file between tests, and `step8_init.py` is the
init-norm check on a smaller vocabulary.


Step 9 scripts: `step9_units.py` (multi-token prediction weight, ReLoRA merge, DUST noise, DiLoCo coordinator), `step9_rounds.py <method>`
(one method through six real client rounds; methods are the keys of `ARMS`), `step9_run.sh` (all of them, four at a time; its path needs
editing) and `step9_loss.py` (which reported losses the server accepts). They need `step3_round.py`. Results: `step9_results.log`.

Step 10 scripts: `step10_settings.py` prints the server's effective defaults, to compare with the documents. `step10_qwen_tables.py <file>`
prints the small-model tables from a saved arXiv HTML page (2412.15115v1 and 2505.09388v1 were used).

Step 11 scripts: `step11_newclient.py` (client 4.11 against an independent loop, and repeated windows; needs `step3_round.py`) and
`step11_newserver.py` (what the newest public server file does with a pool). Mount the newer code over `/w/client` or `/w/server`.
`step5_e2e.py`, `step6_server.py`, `step7_gate.py`, `step8_revert.py` and `step9_units.py` were also rerun. Results: `step11_results.log`.
In the `.sh` files, set `S` to your own work folder.

Step 12 scripts (why the live model converged strangely): `step12_fetch_slices.py` downloads the same weight slices from public snapshots
(`python3 -I`, needs `commits.json` from the Hugging Face commits API), `step12_movement.py` measures how far the weights moved between them (in the
container, with the folder mounted at `/c`), and `step12_heldout.sh <commit:step> ...` measures held-out loss with `step7_heldout.py`.
Results: `step12_heldout_results.log`.
