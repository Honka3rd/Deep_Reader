// Small orchestration controls; these are not UI business cases.
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, readdirSync, readFileSync, writeFileSync, existsSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { groups, runGuard } from './test-guard-core.mjs';

function fixture(t, replies = []) {
  const tempRoot = mkdtempSync(path.join(tmpdir(), 'guard control with spaces-'));
  t.after(() => rmSync(tempRoot, { recursive: true, force: true }));
  const calls = [], logs = [], errors = [];
  const options = { tempRoot, uiRoot: path.join(tempRoot, 'UI with spaces'),
    log: line => logs.push(line), error: line => errors.push(line),
    run: async (args, opts) => {
      calls.push({ args, ...opts });
      const output = args.includes('--outDir') ? args[args.indexOf('--outDir') + 1]
        : Object.values(groups).map(g => opts.env[g.env]).find(Boolean);
      assert.equal(JSON.parse(readFileSync(path.join(output, 'package.json'))).type, 'commonjs');
      const reply = replies.shift();
      if (reply instanceof Error) throw reply;
      return reply ?? { code: 0, signal: null };
    },
  };
  return { tempRoot, calls, logs, errors, options };
}

test('empty/unknown/mixed selections reject before allocation or dispatch; info is readonly', async t => {
  const f = fixture(t);
  for (const args of [[], [''], ['typo'], ['--all', 'reader-input'], ['--list', 'reader-input'], ['--all', '--help'], ['--unknown']]) {
    assert.equal(await runGuard(args, f.options), 2);
    assert.deepEqual(readdirSync(f.tempRoot), []);
  }
  for (const args of [['--help'], ['--list']]) assert.equal(await runGuard(args, f.options), 0);
  assert.equal(f.calls.length, 0); assert.deepEqual(readdirSync(f.tempRoot), []);
  assert.ok(f.logs.some(line => line.includes('reader-input -> scripts/test-reader-input-model.mjs')));
});

test('single/multiple selection deduplicates without broadening; args keep spaces and one test child', async t => {
  const f = fixture(t);
  assert.equal(await runGuard(['reader-input', 'reading-settings', 'reader-input'], f.options), 0);
  assert.equal(f.calls.length, 2);
  const [compile, tests] = f.calls;
  assert.equal(compile.args[0], path.join(f.options.uiRoot, 'node_modules/typescript/bin/tsc'));
  assert.deepEqual(compile.args.filter(a => a.endsWith('.ts')), [
    'src/shared/components/readerPaneResizeModel.ts', 'src/features/reading-settings/model.ts', 'src/services/ReadingPreferencesService.ts',
  ].map(p => path.join(f.options.uiRoot, p)));
  assert.deepEqual(tests.args, ['--test', '--test-concurrency=1',
    path.join(f.options.uiRoot, 'scripts/test-reader-input-model.mjs'),
    path.join(f.options.uiRoot, 'scripts/test-reading-settings.mjs')]);
  assert.equal(compile.cwd, f.options.uiRoot); assert.equal(tests.cwd, f.options.uiRoot);
  assert.equal(tests.env.READER_INPUT_BUILD_DIR, tests.env.READING_SETTINGS_BUILD_DIR);
  assert.equal(tests.env.SUMMARY_NOTE_BUILD_DIR, undefined);
  assert.deepEqual(readdirSync(f.tempRoot), []);
  const single = fixture(t);
  assert.equal(await runGuard(['summary-note'], single.options), 0);
  assert.equal(single.calls[1].args.length, 3);
  assert.ok(single.calls[1].args[2].endsWith('test-summary-note-controller.mjs'));
});

test('compile failure prevents tests, preserves native status and exact selected rerun', async t => {
  const f = fixture(t, [{ code: 2, signal: null }]);
  assert.equal(await runGuard(['reader-input'], f.options), 2);
  assert.equal(f.calls.length, 1); assert.deepEqual(readdirSync(f.tempRoot), []);
  assert.ok(f.errors.some(s => s.includes('compile failed (2): reader-input')));
  assert.ok(f.errors.at(-1).endsWith("test-guard.mjs' reader-input"));
  assert.ok(!f.errors.join('\n').includes('--all'));
});

test('test failure remains nonzero; native signal cannot become PASS; cleanup waits for child completion', async t => {
  for (const [reply, expected] of [[{ code: 7, signal: null }, 7], [{ code: null, signal: 'SIGTERM' }, 143]]) {
    const f = fixture(t, [{ code: 0 }, reply]);
    assert.equal(await runGuard(['reading-settings'], f.options), expected);
    assert.equal(f.calls.length, 2); assert.deepEqual(readdirSync(f.tempRoot), []);
    assert.ok(f.errors.some(s => s.includes(`test failed (${expected})`)));
    assert.ok(f.errors.at(-1).endsWith("test-guard.mjs' reading-settings"));
  }
});

test('each run owns a fresh directory; caller build path and files are never used or deleted', async t => {
  const f = fixture(t), caller = path.join(f.tempRoot, 'caller-kept.txt');
  writeFileSync(caller, 'do not remove');
  const prior = process.env.READER_INPUT_BUILD_DIR;
  process.env.READER_INPUT_BUILD_DIR = caller;
  t.after(() => { if (prior === undefined) delete process.env.READER_INPUT_BUILD_DIR; else process.env.READER_INPUT_BUILD_DIR = prior; });
  for (let i = 0; i < 2; i++) assert.equal(await runGuard(['reader-input'], f.options), 0);
  const output = call => call.args[call.args.indexOf('--outDir') + 1];
  assert.notEqual(output(f.calls[0]), output(f.calls[2]));
  for (const c of [f.calls[0], f.calls[2]]) { assert.notEqual(output(c), caller); assert.equal(existsSync(output(c)), false); }
  assert.equal(readFileSync(caller, 'utf8'), 'do not remove');
  assert.deepEqual(readdirSync(f.tempRoot), ['caller-kept.txt']);
});

test('dispatch exceptions do not continue or broaden selection and still remove owned output', async t => {
  const f = fixture(t, [Object.assign(new Error('private diagnostic'), { code: 'ENOENT' })]);
  assert.equal(await runGuard(['enhancement'], f.options), 1);
  assert.equal(f.calls.length, 1); assert.deepEqual(readdirSync(f.tempRoot), []);
  assert.ok(f.errors.some(s => s.includes('ENOENT')));
  assert.ok(!f.errors.join('\n').includes('private diagnostic'));
  assert.ok(f.errors.at(-1).endsWith("test-guard.mjs' enhancement"));
});
