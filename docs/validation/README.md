# Validation pack

> Validation-style documentation, not a GAMP 5 / Part 11 compliance claim.

This folder documents what FormLens is for, what it must do, and how each requirement is
checked, using the structure of a computerised-system validation. It is written for a reviewer
who wants to see the evidence behind the claims in the README. FormLens is a portfolio project.
It has no quality system, change control board, signed records or supplier audit, and none of
this is a regulatory submission.

| File | What | Made by |
|---|---|---|
| [intended-use.md](intended-use.md) | What FormLens is for, who uses it, and what it must not be used for | hand |
| [requirements.yaml](requirements.yaml) | Requirements R1–R30 (engine and BatchWatch) with their tests and evidence (the single source) | hand |
| [requirements.md](requirements.md) | The same, readable | generated |
| [traceability.md](traceability.md) | Requirement → test(s) → result → evidence | generated from a pytest run |
| [changelog.md](changelog.md) | Phases from git tags, plus every eval-gate baseline change | generated from git |
| [known-limitations.md](known-limitations.md) | What is not done, not measured, or not met | hand |

Regenerate:

```bash
.venv/bin/pytest --junitxml=reports/ci/junit.xml
.venv/bin/python -m scripts.build_validation_docs --junit reports/ci/junit.xml
```

CI does the same on every push (job `test`) and attaches the result, with that run's link, as
the `validation-docs` artifact. The job fails if a requirement names a test that is missing or failing.
