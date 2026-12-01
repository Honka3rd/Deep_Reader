// Explicit local UI selection only. Compilation + Node's standard test runner.
import { spawn } from 'node:child_process';
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir, constants } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const uiDirectory = fileURLToPath(new URL('../', import.meta.url));
export const groups = Object.freeze({
  'summary-note': {
    test: 'test-summary-note-controller.mjs', env: 'SUMMARY_NOTE_BUILD_DIR',
    sources: ['features/reading-interactions/summary-note/controller.ts', 'features/reading-interactions/generation-tasks.ts'],
  },
  enhancement: {
    test: 'test-enhancement-controller.mjs', env: 'ENHANCEMENT_BUILD_DIR',
    sources: ['features/structure-enhancement/controller.ts'],
  },
  'reader-workspace': {
    test: 'test-reader-workspace-controller.mjs', env: 'READER_WORKSPACE_BUILD_DIR',
    sources: ['features/reader-workspace/controller.ts', 'features/reading-interactions/generation-tasks.ts'],
  },
  'reading-settings': {
    test: 'test-reading-settings.mjs', env: 'READING_SETTINGS_BUILD_DIR',
    sources: ['features/reading-settings/model.ts', 'services/ReadingPreferencesService.ts'],
  },
  'reader-input': {
    test: 'test-reader-input-model.mjs', env: 'READER_INPUT_BUILD_DIR',
    sources: ['shared/components/readerPaneResizeModel.ts'],
  },
});
const usage = 'Usage (UI directory): npm run test:guard -- --list | --help | <group> [group...] | --all\nNo default suite; --all means only the five listed pure/memory groups.';

export function selectGroups(args) {
  if (args.length === 1 && ['--help', '--list'].includes(args[0])) return { info: args[0] };
  if (args.length === 1 && args[0] === '--all') return { selected: Object.keys(groups) };
  if (!args.length || args.some(name => !Object.hasOwn(groups, name))) {
    throw new Error('Provide known groups only; --all, --list and --help must be used alone.');
  }
  return { selected: [...new Set(args)] };
}

// Wait for close (including inherited stdio), not just exit, before output cleanup.
function runChild(args, { cwd, env }) {
  return new Promise(resolve => {
    const child = spawn(process.execPath, args, { cwd, env, stdio: 'inherit' });
    let requestedSignal, failure;
    const forward = signal => { requestedSignal ??= signal; child.kill(signal); };
    const interrupt = () => forward('SIGINT'), terminate = () => forward('SIGTERM');
    process.on('SIGINT', interrupt); process.on('SIGTERM', terminate);
    child.on('error', error => { failure = error; });
    child.on('close', (code, signal) => {
      process.off('SIGINT', interrupt); process.off('SIGTERM', terminate);
      if (failure) console.error(`Unable to start Node child: ${failure.code ?? 'unknown error'}`);
      resolve({ code, signal: requestedSignal ?? signal, failed: !!failure });
    });
  });
}
const exitCode = result => result.signal ? 128 + (constants.signals[result.signal] ?? 1)
  : result.failed ? 1 : result.code ?? 1;
const quote = value => `'${value.replaceAll("'", "'\\''")}'`;

// run is a narrow process port for orchestration controls; production has no CLI injection.
export async function runGuard(args, { run = runChild, uiRoot = uiDirectory, tempRoot = tmpdir(), log = console.log, error = console.error } = {}) {
  let selection;
  try { selection = selectGroups(args); }
  catch (failure) { error(failure.message); error(usage); return 2; }
  if (selection.info) {
    log(usage);
    for (const [name, group] of Object.entries(groups)) log(`${name} -> scripts/${group.test}`);
    return 0;
  }
  const selected = selection.selected;
  const rerun = `${quote(process.execPath)} ${quote(path.join(uiRoot, 'scripts/test-guard.mjs'))} ${selected.join(' ')}`;
  let output, stage = 'prepare', status = 1;
  try {
    output = mkdtempSync(path.join(tempRoot, 'deep-reader-ui-guard-'));
    writeFileSync(path.join(output, 'package.json'), '{"type":"commonjs"}\n');
    const env = { ...process.env };
    // Caller-provided old build roots never bypass fresh compilation or reach tests.
    for (const group of Object.values(groups)) delete env[group.env];
    for (const name of selected) env[groups[name].env] = output;
    const sources = [...new Set(selected.flatMap(name => groups[name].sources))];
    stage = 'compile'; log(`[guard] ${stage}: ${selected.join(' ')}`);
    status = exitCode(await run([
      path.join(uiRoot, 'node_modules/typescript/bin/tsc'), '--target', 'ES2022',
      '--module', 'commonjs', '--moduleResolution', 'node', '--lib', 'ES2022,DOM',
      '--strict', '--esModuleInterop', '--skipLibCheck', '--rootDir', path.join(uiRoot, 'src'),
      '--outDir', output, ...sources.map(source => path.join(uiRoot, 'src', source)),
    ], { cwd: uiRoot, env }));
    if (status === 0) {
      stage = 'test'; log(`[guard] ${stage}: ${selected.join(' ')}`);
      status = exitCode(await run(['--test', '--test-concurrency=1',
        ...selected.map(name => path.join(uiRoot, 'scripts', groups[name].test)),
      ], { cwd: uiRoot, env }));
    }
  } catch (failure) {
    status = 1; error(`[guard] ${stage} could not complete (${failure.code ?? failure.name ?? 'error'}).`);
  } finally {
    if (output) {
      try { rmSync(output, { recursive: true }); log('[guard] owned compilation output removed.'); }
      catch (failure) { status ||= 1; error(`[guard] cleanup failed (${failure.code ?? 'error'}); owned output: ${output}`); }
    }
  }
  if (status !== 0) { error(`[guard] ${stage} failed (${status}): ${selected.join(' ')}`); error(`Rerun exactly: ${rerun}`); }
  return status;
}
