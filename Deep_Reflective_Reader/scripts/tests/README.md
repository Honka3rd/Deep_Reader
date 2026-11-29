# Lightweight API guards

During initial environment recovery this directory was intentionally empty.
That historical state did not constitute a PASS. The first recovery batch below
now restores Units1–3 and the language normalization case.
Root `pytest.ini` selects only this directory and disables third-party plugin
autoload. Do not run the older flat `scripts/test_*.py` suite as a recovery check.

Future guards use pytest, an in-process FastAPI client, fixed JSON, and memory
ports. Restore and review one unit at a time; no UI, real database, model calls,
OCR, Docker, process farms, or whole-repository scans belong in these guards.

## Recovery batch: Units1–3 (2026-11-29; external review pending)

Recovered tests: workspace preferences (3 API +4 error mappings), reading options
(3), book preference read (7), and language normalization (1). Their original
source was recovered from surviving diffs and recorded source reads, rather than
replaced with a new testing framework. The later Unit11 import-list correction
is retained. Workspace fixture cleanup now explicitly clears overrides in finally.

Run only this batch with the existing environment entry:

```bash
scripts/python_local.sh -m pytest -q -x --durations=10 \
  Deep_Reflective_Reader/scripts/tests/test_workspace_preferences_api.py \
  Deep_Reflective_Reader/scripts/tests/test_reading_options_api.py \
  Deep_Reflective_Reader/scripts/tests/test_book_preferences_read_api.py \
  Deep_Reflective_Reader/scripts/tests/test_language_code.py
```

Initial recovery run: 1 passed, 1 teardown error (unexpected OpenAI imports), exit1,
pytest1.99s/command2.67s. Restoring the previously implemented lazy package exports
in section_tasks and document_structure corrected the missing recovery prerequisite.
Final affected selection: 18 passed, 1 deprecation warning, exit0, no skip/xfail;
pytest0.57s/command0.88s. These runs overlap and are not additive coverage.
No dependency changes were made in response to the warning.

This is in-process API/memory evidence, not persistence, main startup or deployment
acceptance. At that checkpoint Units4–17 source recovery was inventoried only; Units18–23 remain deferred.
See [recovery inventory](../../../docs/guard-recovery.md) for provenance and limits.

## Recovery batch: Units4–7 (2026-11-29; external review pending)

Restore reviewed originals: book preference apply10, inactive learning read9,
saved learning read9 API +2 key controls, operation read10 including OPREAD-01.
Shared key calculations and existing service delegates are restored from their
original diff; generator execution is not part of this selection.

```bash
scripts/python_local.sh -m pytest -q -x --durations=10 \
  Deep_Reflective_Reader/scripts/tests/test_book_preferences_apply_api.py \
  Deep_Reflective_Reader/scripts/tests/test_learning_read_api.py \
  Deep_Reflective_Reader/scripts/tests/test_learning_saved_read_api.py \
  Deep_Reflective_Reader/scripts/tests/test_learning_operation_read_api.py \
  Deep_Reflective_Reader/scripts/tests/test_book_preferences_read_api.py
```

One invocation (prefixed with `/usr/bin/time -p` for elapsed time): **47 passed**,
exit0, no skip/xfail, one existing TestClient deprecation warning; pytest1.14s,
whole command1.49s. The adjacent Unit3 seven cases protect apply/read behavior;
this is a scoped recovery selection, not a requirement to run every guard.
No package upgrade or environment/cache repair. Four test files match the recovered
source hashes exactly, including the independent wrong-book identity rejection.

Evidence and raw output: sibling `Deep_Reader-recovery-evidence-20261129/units4-7/`.
At that checkpoint Units8–17 remained inventory-only. No physical storage, generation, real concurrency,
main startup or deployment acceptance is claimed. Stop for review without commit.

## Recovery batch: Units8–11 (2026-11-29; external review pending)

Recovered reviewed originals: command receipts10, partial-result reads12, generate
request validation11 API +one direct control, existing-receipt replay10. Their
original context delegates and optional worker factory are restored. No successful
new-generation, worker execution or real storage acceptance is implied.

```bash
scripts/python_local.sh -m pytest -q -x --durations=10 \
  Deep_Reflective_Reader/scripts/tests/test_learning_command_read_api.py \
  Deep_Reflective_Reader/scripts/tests/test_learning_partial_read_api.py \
  Deep_Reflective_Reader/scripts/tests/test_learning_generate_validation_api.py \
  Deep_Reflective_Reader/scripts/tests/test_learning_generate_replay_api.py \
  Deep_Reflective_Reader/scripts/tests/test_learning_operation_read_api.py
```

One invocation, prefixed with `/usr/bin/time -p`: **54 passed**, exit0, no skip/xfail,
one existing TestClient deprecation warning. Pytest1.28s; command1.64s. The ten
Unit7 cases protect directly shared status/identity behavior, including OPREAD-01.
No other guards ran; this scoped selection is not a mandatory all-guard policy.

Original test hashes, pure method-move/constructor AST proof, native output and
source/preservation records: sibling `Deep_Reader-recovery-evidence-20261129/units8-11/`.
Prior tests and environment are unchanged. At that checkpoint Units12–17 remained inventory-only;
Units18–23 are deferred. Stop for review without commit, push or container work.

## Recovery batch: Units12–17 (2026-11-29; external review pending)

Six original tests restore saved-result reuse10, existing operations10, terminal
flows11, notes11, summary12 and quiz15. Only necessary original route/dependency
prerequisites are restored. See the recovery inventory for exact-original versus
reassembled product boundaries and source hashes.

Do not combine these files indiscriminately: the original import-isolation assertions
intentionally prohibit dependencies needed by other functional groups. Keep the
following scoped selections separate; no new runner or module-unloading workaround.

```bash
scripts/python_local.sh -m pytest -q -x --durations=10 \
  Deep_Reflective_Reader/scripts/tests/test_learning_generate_reuse_api.py \
  Deep_Reflective_Reader/scripts/tests/test_learning_generate_existing_operation_api.py \
  Deep_Reflective_Reader/scripts/tests/test_learning_terminal_api.py \
  Deep_Reflective_Reader/scripts/tests/test_learning_generate_replay_api.py
scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_note_api.py
scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_summary_api.py
scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_quiz_api.py
```

Using `/usr/bin/time -p`, results respectively:41/11/12/15 passed, each exit0,
zero skip/xfail. Pytest1.11/0.59/0.64/0.65s; whole commands1.46/0.92/0.97/1.00s.
Each has one existing TestClient deprecation warning, no environment repair.

Retained failure: combined note/summary/quiz initially reported1 passed/1 teardown
error, exit1, pytest0.86s/command1.22s. It mixed incompatible import bans and exposed
the missing original TopicGuidanceRegistry annotation-import isolation (FAISS).
After restoring that exact historical diff, the separate note/summary/quiz selections
passed. Tests were unchanged; failed invocation is not acceptance or extra coverage.

All1–17 restored units have separate scoped evidence, not a combined full run.
Units18–23 remain deferred. Commands/logs/diffs/source identities are in sibling
`Deep_Reader-recovery-evidence-20261129/units12-17/`. No physical persistence, CAS,
concurrency, model quality, worker execution, full application or deployment claim.

## Recovery batch: Units18–23 (2026-11-29; partial validation)

All six tests are restored byte-for-byte from the final recovered source manifest.
These units were historically implemented but unaccepted:18/19 had interrupted
startup/collection;20–23 had no execution result. Current results below supersede
neither the original failures nor external review. Unit18's old startup blocker did
not reproduce in the current environment; no environment/cache change was made.

The following are the exact six commands executed, each once from the repository
root. Do not treat this list as a mandatory daily suite or automatically retry the
two failing files. Original import-isolation bans require separate selections.

```bash
/usr/bin/time -p scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_insight_api.py
/usr/bin/time -p scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_thinking_api.py
/usr/bin/time -p scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_qa_api.py
/usr/bin/time -p scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_reading_content_api.py
/usr/bin/time -p scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_document_library_api.py
/usr/bin/time -p scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_document_lifecycle_preflight_api.py
```

| Unit | Result / exit | Pytest / command |
| --- | --- | --- |
|18 Insight |13 passed /0 |0.58s /0.95s |
|19 Critical thinking |8 passed /0 |0.56s /0.90s |
|20 QA |9 passed /0 |0.59s /0.94s |
|21 Reading content |1 passed,1 failed,1 teardown error /1 |0.81s /1.18s |
|22 Library/upload rejection |14 passed /0 |0.53s /0.93s |
|23 Lifecycle preflight |1 failed /1 |0.46s /0.80s |

Unit21's recovered fixture forbids the coordinator's `task_unit_resolver.split_mode`
configuration read; the resulting pytest failure also triggers a TestClient shutdown
error. Eight later nodes were not executed. Unit23's empty `chapters` fixture fails
formal document validation before HTTP;14 later nodes were not executed. Neither
file was changed to obtain PASS or rerun. They need a separately reviewed correction.
Each command has one pre-existing TestClient deprecation warning, no skip/xfail.

Raw output, source hashes, static wiring proof and preservation records are in
`../Deep_Reader-recovery-evidence-20261129/units18-23/` relative to the repository root.
See [recovery inventory](../../../docs/guard-recovery.md) for source provenance,
restored schema/QA prerequisites and the old startup evidence. Current main/schema
were merged locally rather than overwritten by a historical file. No physical
storage, upload publication, rename/delete success, real models, concurrency,
complete application startup or deployment acceptance is claimed. No commit/push.

## Applied Unit21/23 fixture correction (2026-11-29; review pending)

The historical failures above remain retained. Unit21 now supplies only the needed
read-only split-mode configuration and the real pure EnhancedParseTriggerEvaluator;
all resolution/preparation/generation calls remain prohibited. Unit23 now creates
a valid minimal hierarchy instead of chapters=[]. All25 original business test
functions and assertions are unchanged. Added3 controls keep stale layout source/
options and empty hierarchy explicitly rejected.

```bash
/usr/bin/time -p scripts/python_local.sh -m pytest -q -x --durations=10 Deep_Reflective_Reader/scripts/tests/test_reading_content_api.py Deep_Reflective_Reader/scripts/tests/test_document_lifecycle_preflight_api.py
```

Executed once:28 passed, exit0, no skip/xfail, one existing TestClient deprecation
warning. Pytest0.79s; command1.16s. No product/environment/dependency changes.
This closes the two local execution failures, pending external review of the fixture
changes; it does not certify physical persistence, concurrent operations or full
startup. Evidence: sibling `Deep_Reader-recovery-evidence-20261129/fixture-fix-21-23/`.
