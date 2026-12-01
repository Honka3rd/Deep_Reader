// Retired aggregate: no imports, writes, builds or child dispatch.
console.error(`accept-learning-reader.mjs is retired; no suites were dispatched.
Exit 2 is intentional, not full UI/Library/LLRN acceptance.
For explicitly selected pure/memory guards, run from Deep_Reader_UI:
  npm run test:guard -- --list
  npm run test:guard -- reading-settings
The new entry compiles current selected sources into fresh owned output.
It does not replace DOM, full App or persistence acceptance. See scripts/README.md.
`);
process.exitCode = 2;
