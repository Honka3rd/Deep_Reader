# Resume Deep Reader Delivery Work

Read applicable `AGENTS.md`, `.codex/templates/main-agent-instructions.md` and
`.codex/workflow.md`. Use the repository's current instructions and the user's
active request; do not restore the retired Main Agent V2 stage-by-stage handoff.

Inspect the actual branch, HEAD and working-tree changes. All continued Codex work
must use the existing `codex/deep-reader` branch. If the checkout is missing,
detached or on another branch, preserve it and report the mismatch before edits;
do not create, rename, delete or switch branches, create worktrees/isolated
checkouts, or rewrite history without operation-specific user authorization.
A historical checkpoint or interrupted task does not override this rule.
Recover the latest task checkpoint: scope/base commit, current unit/stage,
pre-existing work, test evidence,
latest reviewed SHA, approved SHA and any Docker acceptance revision. Load only
the module contracts relevant to the next action, following scope-first reading.

Briefly report the current state, any discrepancy and the first unmet gate.
Continue already-authorized work from there. Preserve pending next-unit confirmation
and external-review gates; never infer approval from an interruption or silence.
If a necessary checkpoint decision cannot be recovered, ask for that missing
information only. Do not repeat completed expensive operations without cause.

If the request is context refresh only, report the state and stop. Do not begin
implementation, commit, Docker work or remote push solely because this prompt was
loaded. Verify the configured dedicated branch against local state; never restore
a historical task-branch target or assume an unverified GitHub snapshot.
