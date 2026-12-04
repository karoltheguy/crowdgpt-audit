# CrowdGPT training audit

Does [CrowdGPT](https://github.com/Vxtzq/CrowdGPT) properly use established techniques to train an LLM?

- **[AUDIT_REPORT.md](AUDIT_REPORT.md)**: the answer, strengths, problems by priority and suggested fixes. Start here.
- [AUDIT_FINDINGS.md](AUDIT_FINDINGS.md): the evidence for each finding, step by step.
- [AUDIT_PLAN.md](AUDIT_PLAN.md): the plan, ground rules and session log.
- [audit-tests/](audit-tests/): the test scripts and how to run them.

Audited versions: client `c687e7b`, server `34ce013`. The main tests were repeated on 4 December 2026 on client `f1b2825` and server `de4bb5b`.

The report describes weaknesses in a live system. Please share it with the maintainer before making it public.
