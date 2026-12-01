// Real CLI entry regression, not another business runner. Only one group is dispatched.
import test from 'node:test';
import assert from 'node:assert/strict';
import { spawnSync } from 'node:child_process';
import { mkdtempSync, mkdirSync, readdirSync, realpathSync, symlinkSync, unlinkSync, rmSync, writeFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { pathToFileURL } from 'node:url';
import { uiDirectory, runGuard, selectGroups } from './test-guard-core.mjs';

// This static node:test import must also remain side-effect free.
assert.equal(typeof runGuard, 'function');
assert.equal(typeof selectGroups, 'function');

test('physical/symlink CLI dispatches exactly; file, eval and stdin core imports stay inert', t => {
  const own = mkdtempSync(path.join(tmpdir(), 'ui-guard-entry-'));
  const alias = path.join(own, 'Project alias with spaces');
  const runtime = path.join(own, 'runtime');
  mkdirSync(runtime);
  symlinkSync(realpathSync(path.join(uiDirectory, '..')), alias, 'dir');
  try {
    const entry = realpathSync(path.join(uiDirectory, 'scripts/test-guard.mjs'));
    const linkedEntry = path.join(alias, 'Deep_Reader_UI/scripts/test-guard.mjs');
    const env = { ...process.env, TMPDIR: runtime, TMP: runtime, TEMP: runtime };
    // Emulate an ordinary CLI process, not a nested node:test worker. The real
    // launcher/selection stays unchanged; keep all assertions and other env values.
    delete env.NODE_TEST_CONTEXT;
    const outputs = () => readdirSync(runtime).filter(name => name.startsWith('deep-reader-ui-guard-'));
    function cli(label, args, input) {
      const start = performance.now();
      const result = spawnSync(process.execPath, args, { cwd: own, env, input, encoding: 'utf8', timeout: 10000 });
      t.diagnostic(`${label}: exit=${result.status}, signal=${result.signal}, wall=${(performance.now() - start).toFixed(2)}ms\n${result.stdout ?? ''}${result.stderr ?? ''}`);
      assert.equal(result.error, undefined, label);
      assert.equal(result.signal, null, label);
      assert.deepEqual(outputs(), [], `${label}: guard-owned compilation output remains`);
      return result;
    }
    const expected = [
      'summary-note -> scripts/test-summary-note-controller.mjs',
      'enhancement -> scripts/test-enhancement-controller.mjs',
      'reader-workspace -> scripts/test-reader-workspace-controller.mjs',
      'reading-settings -> scripts/test-reading-settings.mjs',
      'reader-input -> scripts/test-reader-input-model.mjs',
    ];
    const physical = cli('physical list', [entry, '--list']);
    const linked = cli('symlink list', [linkedEntry, '--list']);
    for (const result of [physical, linked]) {
      assert.equal(result.status, 0); assert.equal(result.stderr, '');
      assert.deepEqual(result.stdout.split('\n').filter(line => line.includes(' -> ')), expected);
      assert.doesNotMatch(result.stdout, /\[guard\] (?:compile|test):/);
    }
    assert.equal(linked.stdout, physical.stdout);
    for (const args of [['bad-group'], []]) {
      const result = cli(`symlink rejected ${JSON.stringify(args)}`, [linkedEntry, ...args]);
      assert.equal(result.status, 2); assert.equal(result.stdout, '');
      assert.match(result.stderr, /Provide known groups only/);
      assert.doesNotMatch(result.stderr, /\[guard\] (?:compile|test):/);
    }
    const moduleURL = pathToFileURL(path.join(uiDirectory, 'scripts/test-guard-core.mjs')).href;
    const exportsCheck = `if(typeof m.runGuard!=='function'||typeof m.selectGroups!=='function')throw Error('Missing exports'); console.log('IMPORT_ONLY');`;
    const importer = path.join(own, 'ordinary-import.mjs');
    writeFileSync(importer, `import * as m from ${JSON.stringify(moduleURL)}; ${exportsCheck}\n`);
    // The formal import API must preserve the caller's exit state, including
    // stdin '-' and eval application arguments which are not main filenames.
    const importSource = `const before=process.exitCode; const m=await import(${JSON.stringify(moduleURL)}); if(process.exitCode!==before)throw Error('Caller exit state changed'); ${exportsCheck}`;
    const modes = [
      ['ordinary file import', [importer]],
      ['eval import', ['--input-type=module', '-e', importSource]],
      ['eval application argument import', ['--input-type=module', '-e', importSource, 'reader-input']],
      ['stdin import', ['--input-type=module', '-'], importSource],
    ];
    for (const [label, args, input] of modes) {
      const result = cli(label, args, input);
      assert.equal(result.status, 0); assert.equal(result.stdout, 'IMPORT_ONLY\n'); assert.equal(result.stderr, '');
    }
    // Preserve a nonzero caller status too; no CLI identity logic belongs in core.
    const callerStatus = cli('caller exit status import', ['--input-type=module', '-e',
      `process.exitCode=7; ${importSource}`, 'reader-input']);
    assert.equal(callerStatus.status, 7); assert.equal(callerStatus.stdout, 'IMPORT_ONLY\n'); assert.equal(callerStatus.stderr, '');

    // Exactly one actual compilation/test dispatch; inspect native evidence, not just exit0.
    const selected = cli('symlink reader-input', [linkedEntry, 'reader-input']);
    assert.equal(selected.status, 0); assert.equal(selected.stderr, '');
    assert.deepEqual(selected.stdout.match(/\[guard\] (?:compile|test):[^\n]+/g), [
      '[guard] compile: reader-input', '[guard] test: reader-input',
    ]);
    for (const name of [
      'existing dimensions and default ratio stay fixed',
      'width clamps at both bounds, including small available areas',
      'drag uses initial position and width, with bounded deltas',
      'keyboard supports arrows/Shift/Home/End without intercepting unrelated keys',
      'reset restores ratio for current measured area, not persisted old width',
      'pointer admission and ownership reject takeover, foreign termination and late events',
    ]) assert.ok(selected.stdout.includes(name), name);
    for (const summary of ['tests 6', 'pass 6', 'fail 0', 'cancelled 0', 'skipped 0', 'todo 0']) assert.ok(selected.stdout.split(/\r?\n/).some(line => line === `# ${summary}` || line === `ℹ ${summary}`), summary);
    assert.match(selected.stdout, /\[guard\] owned compilation output removed\./);
    assert.doesNotMatch(selected.stdout, /compile:.*(?:summary-note|enhancement|reading-settings|reader-workspace)/);
  } finally {
    // Unlink explicitly before recursive removal; never traverse the repository target.
    unlinkSync(alias);
    rmSync(own, { recursive: true, force: true });
    assert.equal(existsSync(own), false);
    t.diagnostic('Owned symlink/control directory removed; no repository target or global cache removed.');
  }
});
