import test from 'node:test';
import assert from 'node:assert/strict';
import { createRequire } from 'node:module';
import path from 'node:path';
const require = createRequire(import.meta.url);
const build = process.env.SUMMARY_NOTE_BUILD_DIR;
assert.ok(build, 'Set SUMMARY_NOTE_BUILD_DIR to the standard tsc output.');
const { SummaryNoteController } = require(path.join(build, 'features/reading-interactions/summary-note/controller.js'));
const { InteractionGenerationTasks } = require(path.join(build, 'features/reading-interactions/generation-tasks.js'));
const { summaryNotePresentation } = require(path.join(build, 'features/reading-interactions/summary-note/model.js'));
const target = { doc_name: 'book.txt', target_type: 'section', chapter_id: 'c1', section_id: 's1', source_structure_version: 3, source_hash: 'a'.repeat(64) };
const identity = { ...target, document_id: 'book.txt', document_title: 'Book', target_id: 's1', task_unit_id: null, content_block_id: null, title: 'River' };
const payload = { headline: 'River', body: 'A complete saved summary.', key_points: ['The river flows.'] };
const saved = { envelope: { target: identity, interaction_type: 'summary', status: 'completed', artifact_id: 'summary::book.txt::section::s1', session_id: null, generated_at: '2026-01-01T00:00:00Z', updated_at: '2026-01-01T00:00:00Z', source_structure_version: 3, source_hash: 'a'.repeat(64), schema_version: 'summary_interaction_v1', prompt_instruction_version: 'summary_interaction_prompt_v1', reason: null, artifact_context_metadata: null }, payload };
const missing = { envelope: { ...saved.envelope, status: 'not_generated', artifact_id: null, generated_at: null, updated_at: null }, payload: null };
const note = { target: identity, target_token: 'b'.repeat(64), max_chars: 10000, source_stale: false, note: { note_id: 'note-1', text: 'Original note', revision: 7, created_at: '2026-01-01T00:00:00Z', updated_at: '2026-01-01T00:00:00Z' } };
const copy = value => structuredClone(value);
function deferred() { let resolve, reject; const promise = new Promise((yes, no) => { resolve = yes; reject = no; }); return { promise, resolve, reject }; }
function setup(t, kind, handler, tasks = new InteractionGenerationTasks(), selected = target) {
  const calls = []; let ids = 0; const service = {};
  for (const method of ['summary', 'note']) service[method] = (actualTarget, operation, ...rest) => {
    const signal = rest.at(-1), fields = method === 'note' ? rest[0] : undefined;
    calls.push({ method, target: copy(actualTarget), operation, fields: copy(fields), signal });
    return handler(method, operation, fields, signal);
  };
  const controller = new SummaryNoteController({ kind, target: selected, breadcrumb: ['Book', 'River'] }, service, tasks, () => `mutation-${++ids}`);
  t.after(() => controller.deactivate()); t.after(() => tasks.dispose());
  return { controller, calls, tasks, ids: () => ids };
}
test('saved summary reads once and never generates', async t => {
  const c = setup(t, 'summary', () => Promise.resolve(copy(saved)));
  await Promise.all([c.controller.activate(), c.controller.activate()]);
  assert.deepEqual(c.calls.map(x => [x.method, x.operation, x.target]), [['summary', 'read', target]]);
  assert.deepEqual(c.controller.getSnapshot(), { summary: saved, note: null, draft: '', busy: false, error: '' });
});
test('missing generates once; close/reopen joins App-owned generation without abort', async t => {
  const dispatched = deferred(), result = deferred(); let signal;
  const a = setup(t, 'summary', (_, op, fields, actualSignal) => {
    if (op === 'read') return Promise.resolve(copy(missing));
    assert.equal(op, 'generate'); signal = actualSignal; dispatched.resolve(); return result.promise;
  });
  const opening = a.controller.activate(); await dispatched.promise; a.controller.deactivate();
  assert.equal(signal.aborted, false);
  const b = setup(t, 'summary', () => assert.fail('reopen must join'), a.tasks);
  const reopening = b.controller.activate(); result.resolve(copy(saved)); await Promise.all([opening, reopening]);
  assert.deepEqual(a.calls.map(x => x.operation), ['read', 'generate']); assert.deepEqual(b.calls, []);
  assert.equal(a.controller.getSnapshot().summary, null); assert.deepEqual(b.controller.getSnapshot().summary, saved);
});
test('domain and transport refresh failures preserve the entire saved summary', async t => {
  let refresh = 0;
  const c = setup(t, 'summary', (_, op) => {
    if (op === 'read') return Promise.resolve(copy(saved));
    assert.equal(op, 'refresh');
    return ++refresh === 1 ? Promise.resolve({ envelope: { ...saved.envelope, status: 'generation_failed', reason: 'summary_generation_failed', artifact_id: null }, payload: null }) : Promise.reject(new Error('transport unavailable'));
  });
  await c.controller.activate();
  for (let i = 0; i < 2; i++) {
    await c.controller.retrySummary(); assert.deepEqual(c.controller.getSnapshot().summary, saved);
    assert.equal(c.controller.getSnapshot().busy, false); assert.ok(c.controller.getSnapshot().error);
  }
  assert.deepEqual(c.calls.map(x => x.operation), ['read', 'refresh', 'refresh']);
});
test('note save preserves Unicode and sends complete target/revision/token/mutation identity', async t => {
  const text = '  中文 🙂\n第二行  ', updated = { ...copy(note), note: { ...note.note, text: '  中文 🙂\n第二行  ', revision: 8 } };
  const c = setup(t, 'note', (_, op) => Promise.resolve(copy(op === 'read' ? note : updated)));
  await c.controller.activate(); c.controller.edit(text); await c.controller.execute('save');
  assert.deepEqual(c.calls.map(({ method, target, operation, fields }) => ({ method, target, operation, fields })), [
    { method: 'note', target, operation: 'read', fields: {} },
    { method: 'note', target, operation: 'save', fields: { text, expected_revision: 7, target_token: 'b'.repeat(64), mutation_id: 'mutation-1' } }]);
  assert.deepEqual(c.controller.getSnapshot().note, updated); assert.equal(c.controller.getSnapshot().draft, text); assert.equal(c.controller.dirty, false);
  assert.equal(summaryNotePresentation('note', c.controller.getSnapshot()).count, Array.from(text).length);
});
test('duplicate save dispatches once; explicit retry retains failed draft and mutation ID', async t => {
  const started = deferred(), failed = deferred(); let saves = 0;
  const c = setup(t, 'note', (_, op) => {
    if (op === 'read') return Promise.resolve(copy(note));
    if (++saves === 1) { started.resolve(); return failed.promise; }
    return Promise.resolve({ ...copy(note), note: { ...note.note, text: 'Draft', revision: 8 } });
  });
  await c.controller.activate(); c.controller.edit('Draft');
  const saving = c.controller.execute('save'); await started.promise; await c.controller.execute('save');
  assert.equal(saves, 1); failed.reject(new Error('storage failed')); await saving;
  assert.equal(c.controller.getSnapshot().draft, 'Draft'); assert.deepEqual(c.controller.getSnapshot().note, note);
  assert.equal(c.controller.dirty, true); assert.ok(c.controller.getSnapshot().error);
  await c.controller.execute('save'); assert.deepEqual(c.calls[1].fields, c.calls[2].fields); assert.equal(c.ids(), 1);
  assert.equal(c.controller.getSnapshot().note.note.revision, 8);
});
test('cancel deletion and refuse draft discard perform no writes', async t => {
  const c = setup(t, 'note', (_, op) => { assert.equal(op, 'read'); return Promise.resolve(copy(note)); });
  await c.controller.activate(); c.controller.edit('Keep draft'); await c.controller.deleteNote(false);
  assert.equal(c.controller.tryClose(false), false); assert.equal(c.controller.getSnapshot().draft, 'Keep draft');
  c.controller.edit('Still editable'); assert.equal(c.controller.getSnapshot().draft, 'Still editable');
  assert.equal(c.controller.tryClose(true), true); await c.controller.execute('save');
  assert.deepEqual(c.calls.map(x => x.operation), ['read']);
});
test('late success/error/finally from a closed target cannot affect the new target', async t => {
  for (const outcome of ['success', 'error']) {
    const started = deferred(), oldResult = deferred(), newStarted = deferred(), newResult = deferred();
    const a = setup(t, 'note', () => { started.resolve(); return oldResult.promise; });
    const oldOpen = a.controller.activate(); await started.promise; a.controller.deactivate(); const oldState = a.controller.getSnapshot();
    const b = setup(t, 'note', () => { newStarted.resolve(); return newResult.promise; }, a.tasks, { ...target, doc_name: 'other.txt' });
    const newOpen = b.controller.activate(); await newStarted.promise;
    if (outcome === 'success') oldResult.resolve(copy(note)); else oldResult.reject(new Error('late error'));
    await oldOpen; assert.deepEqual(a.controller.getSnapshot(), oldState);
    assert.equal(b.controller.getSnapshot().busy, true); assert.equal(b.controller.getSnapshot().error, ''); assert.equal(b.controller.getSnapshot().note, null);
    const other = { ...copy(note), target: { ...identity, doc_name: 'other.txt', document_id: 'other.txt' } };
    newResult.resolve(other); await newOpen; assert.deepEqual(b.controller.getSnapshot().note, other); assert.equal(a.calls[0].signal.aborted, true);
  }
});
test('source epoch change fences pending read before generation', async t => {
  const started = deferred(), result = deferred();
  const c = setup(t, 'summary', (_, op) => { assert.equal(op, 'read'); started.resolve(); return result.promise; });
  const opening = c.controller.activate(); await started.promise; c.tasks.invalidateSources('book.txt'); result.resolve(copy(missing)); await opening;
  assert.deepEqual(c.calls.map(x => x.operation), ['read']); assert.equal(c.controller.getSnapshot().summary, null);
  const next = setup(t, 'summary', () => Promise.resolve(copy(saved)), c.tasks);
  await next.controller.activate(); assert.deepEqual(next.controller.getSnapshot().summary, saved);
});
test('Strict Mode effect replay cancels before HTTP dispatch', async t => {
  const c = setup(t, 'summary', () => Promise.resolve(copy(saved)));
  const first = c.controller.activate(); c.controller.deactivate(); const second = c.controller.activate(); await Promise.all([first, second]);
  assert.deepEqual(c.calls.map(x => x.operation), ['read']); assert.equal(c.controller.getSnapshot().busy, false);
});
test('failed/mismatched reads are not missing; explicit retry rereads saved output', async t => {
  for (const failure of ['transport', 'identity']) {
    let reads = 0;
    const c = setup(t, 'summary', (_, op) => {
      assert.equal(op, 'read');
      if (++reads === 1) return failure === 'transport' ? Promise.reject(new Error('read failed')) : Promise.resolve({ ...copy(missing), envelope: { ...missing.envelope, target: { ...identity, doc_name: 'other.txt' } } });
      return Promise.resolve(copy(saved));
    });
    await c.controller.activate(); assert.ok(c.controller.getSnapshot().error); assert.equal(c.controller.getSnapshot().summary, null);
    await c.controller.retrySummary(); assert.deepEqual(c.controller.getSnapshot().summary, saved); assert.deepEqual(c.calls.map(x => x.operation), ['read', 'read']);
  }
});
