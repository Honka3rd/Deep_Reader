/** Local mounted fixture. All API fetches are intercepted; unexpected requests fail. */
import React, { StrictMode, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { SummaryNoteDrawer } from '../src/features/reading-interactions/SummaryNoteDrawer';
import type { SummaryNoteSelection } from '../src/features/reading-interactions/SummaryNoteDrawer';
import { InteractionGenerationTasks } from '../src/features/reading-interactions/generation-tasks';
import { SummaryNoteService } from '../src/services/SummaryNoteService';
const isSurface = new URLSearchParams(location.search).has('surface');
const calls: string[] = [], errors: string[] = [], confirmations: string[] = [];
let confirmResult = false;
let failSave = false, missingSummary = false, delayed = false, release: (() => void) | undefined;
const target = { doc_name: 'fixture.txt', target_type: 'chapter' as const, chapter_id: 'c1', source_structure_version: 1 };
const identity = { ...target, document_id: 'fixture.txt', document_title: 'Fixture', target_id: 'c1', section_id: null, task_unit_id: null, content_block_id: null, title: 'River' };
const originalNote = { note_id: 'note-1', text: '  中文 🙂\nOriginal note  ', revision: 7, created_at: '2026-01-01T00:00:00Z', updated_at: '2026-01-01T00:00:00Z' };
let note = { ...originalNote };
function report() {
  const output = document.getElementById('fixture-calls');
  if (output) output.textContent = JSON.stringify({ calls, errors, confirmations });
}
window.addEventListener('error', event => { errors.push(event.message); report(); });
window.addEventListener('unhandledrejection', event => { errors.push(String(event.reason)); report(); });
if (isSurface) window.confirm = message => { confirmations.push(message); report(); return confirmResult; };
if (isSurface) window.fetch = async (input, init) => {
  const url = String(input), body = JSON.parse(String(init?.body || '{}'));
  const match = url.match(/^\/api\/documents\/reading-interactions\/(summary|note)\/(read|generate|refresh|save|delete)$/);
  if (!match || JSON.stringify(body.target) !== JSON.stringify(target)) {
    errors.push('Unexpected fetch/target: ' + url); report(); throw new Error('Unexpected external request');
  }
  const [, kind, operation] = match; calls.push(`${kind}/${operation}`); report();
  const reply = (data: unknown, status = 200) => new Response(JSON.stringify(data), { status, headers: { 'content-type': 'application/json' } });
  if (kind === 'summary') {
    const status = operation === 'refresh' ? 'generation_failed' : missingSummary && operation === 'read' ? 'not_generated' : 'completed';
    if (operation === 'generate') missingSummary = false;
    return reply({ envelope: { target: identity, interaction_type: 'summary', status,
      artifact_id: status === 'completed' ? 'summary::fixture.txt::chapter::c1' : null, session_id: null,
      generated_at: status === 'completed' ? '2026-01-01T00:00:00Z' : null, updated_at: null,
      source_structure_version: 1, source_hash: 'a'.repeat(64), schema_version: 'summary_interaction_v1',
      prompt_instruction_version: 'summary_interaction_prompt_v1', reason: status === 'generation_failed' ? 'summary_generation_failed' : null,
      artifact_context_metadata: null }, payload: status === 'completed' ? { headline: 'Saved river summary',
      body: 'A saved summary with 中文 and Unicode 🙂.\n' + 'Long readable content wraps inside the drawer. '.repeat(60),
      key_points: ['First complete point.', 'Second complete point.'] } : null }, operation === 'refresh' ? 502 : 200);
  }
  if (operation === 'read' && delayed) { delayed = false; await new Promise<void>(resolve => { release = resolve; }); }
  if (operation === 'save' && failSave) return reply({ detail: 'storage_failed' }, 503);
  if (operation === 'save') note = { ...originalNote, text: body.text, revision: 8 };
  return reply({ target: identity, target_token: 'b'.repeat(64), max_chars: 10000, source_stale: false,
    note: operation === 'delete' ? null : note });
};
function Surface() {
  const [selection, setSelection] = useState<SummaryNoteSelection | null>(null);
  const [service] = useState(() => new SummaryNoteService());
  const [tasks] = useState(() => new InteractionGenerationTasks());
  const dirty = useRef(false);
  const open = (kind: 'summary' | 'note') => setSelection({ kind, target, breadcrumb: ['Fixture', 'River'] });
  return <><h1>Isolated Summary / Note</h1><p>Viewport {window.innerWidth}px; memory JSON only.</p>
    <label><input type="checkbox" onChange={event => { confirmResult = event.target.checked; }} />Accept confirmation</label>
    <button onClick={() => { missingSummary = false; open('summary'); }}>Open saved summary</button>
    <button onClick={() => { missingSummary = true; open('summary'); }}>Open missing summary</button>
    <button onClick={() => { failSave = false; open('note'); }}>Open note</button>
    <button onClick={() => { failSave = true; open('note'); }}>Open failing save</button>
    <button onClick={() => { delayed = true; open('note'); }}>Open delayed note</button>
    <button onClick={() => { release?.(); release = undefined; }}>Release late response</button>
    <output id="fixture-calls" aria-label="Fixture calls">No calls yet</output>
    {selection && <SummaryNoteDrawer key={selection.kind} selection={selection} service={service}
      generationTasks={tasks} dirtyRef={dirty} onClose={() => setSelection(null)} />}
  </>;
}
function Frames() {
  const [width, setWidth] = useState(1280);
  return <><button onClick={() => setWidth(1280)}>Desktop 1280</button><button onClick={() => setWidth(390)}>Narrow 390</button>
    <iframe title="Mounted drawer fixture" key={width} src="?surface=1" style={{ display: 'block', width, height: 900, border: '1px solid #bbb' }} />
  </>;
}
createRoot(document.getElementById('root')!).render(<StrictMode>{isSurface ? <Surface /> : <Frames />}</StrictMode>);
