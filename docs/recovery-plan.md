# Local recovery plan — 2026-11-29

## Starting point

Current source is commit `5610e05882c1b9ea0db8d2878215b7f1d96aa81b`.
The later `fa2d92c` baseline, uncommitted Units4–23, environment files, and
lightweight guards are absent. This work rebuilds a usable environment from the
surviving source and recorded contracts; it does not claim byte-for-byte recovery.
No backup search, historical checkout, old test-suite execution, deployment, or
paid model request is part of this work.

## Ordered work

1. Recreate the one project venv at `Deep_Reflective_Reader/.venv`, isolated from
   global/Conda packages. Record the actual interpreter and dependency versions.
2. Restore secret-free env templates, a private ignored `.env.local`, local cache
   defaults, reproducible installation inputs, and portable setup instructions.
3. Provide explicit native API/UI launch commands. Use the supported file backend
   locally; do not provision PostgreSQL or execute migrations implicitly.
4. Prepare and verify the existing checksummed tokenizer asset. Installation may
   download declared dependencies/assets; normal startup does not install them.
5. Check dependency consistency, API startup and bounded read-only local requests,
   UI build and local proxy connectivity. No generation or user-data mutations.
6. Record exact results and limitations. Restoring lightweight guards and later
   source fixes is a subsequent, separately scoped task, one unit at a time.

## Acceptance boundaries

Local startup success is not acceptance of Units18–23, model generation, OCR,
real database storage, concurrency, or a VPS/Docker deployment. A platform lock
records the platform actually resolved; do not relabel it a universal lock.
Keep secrets, virtual environments, generated caches, and user data out of Git.
Do not enable the surviving legacy heavy tests through default pytest discovery.

## Results

Steps 1–5 completed locally on 2026-11-29: isolated CPython 3.12.6 venv, 89 pinned
wheel dependencies, private env template copy, explicit native launchers and
verified tokenizer. `pip check`, UI build, native API reads and UI proxy reads
passed. The setup entry point was also executed against the created venv and
reused the installed environment. Verification services were stopped afterward.
Exact boundaries and evidence locations are in `python-environment-portability.md`.

Next work is still pending: review this environment change, then restore the
lightweight API guards one unit at a time. Units18–23 and the lost post-`5610e058`
product changes have not been rebuilt or accepted in this environment task.
Do not recover the retired heavy-test harness merely to reproduce old history.

## Explicit Docker follow-up

The user subsequently requested container startup verification. The existing
Dockerfile was built from the current working source, and a separate file-backed
API container passed startup/read checks. See `container-startup-check.md` and
`docker-compose.runtime.yml`. This follow-up does not restore later units or
approve a release; the original stack/data and current uncommitted work remain.
