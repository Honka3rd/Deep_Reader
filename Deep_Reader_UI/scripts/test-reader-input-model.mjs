import test from 'node:test';
import assert from 'node:assert/strict';
import {createRequire} from 'node:module';
import path from 'node:path';
const require=createRequire(import.meta.url);
assert.ok(process.env.READER_INPUT_BUILD_DIR,'Compile current readerPaneResizeModel.ts into a fresh directory first');
const m=require(path.join(process.env.READER_INPUT_BUILD_DIR,'shared/components/readerPaneResizeModel.js'));
test('existing dimensions and default ratio stay fixed',()=>{
  assert.equal(m.minimumWidth,300);assert.equal(m.contentMinimumWidth,320);assert.equal(m.separatorWidth,16);
  assert.equal(m.maximumPaneWidth(1200),864);assert.equal(m.paneWidth(null,1200),432);
});
test('width clamps at both bounds, including small available areas',()=>{
  assert.equal(m.paneWidth(100,1200),300);assert.equal(m.paneWidth(9999,1200),864);
  assert.equal(m.paneWidth(null,500),300);assert.equal(m.maximumPaneWidth(0),300);
});
test('drag uses initial position and width, with bounded deltas',()=>{
  assert.equal(m.draggedPaneWidth(432,450,500,1200),482);
  assert.equal(m.draggedPaneWidth(432,450,-500,1200),300);
  assert.equal(m.draggedPaneWidth(432,450,5000,1200),864);
});
test('keyboard supports arrows/Shift/Home/End without intercepting unrelated keys',()=>{
  assert.equal(m.keyboardPaneWidth(432,'ArrowLeft',false,1200),416);
  assert.equal(m.keyboardPaneWidth(432,'ArrowRight',true,1200),480);
  assert.equal(m.keyboardPaneWidth(432,'Home',false,1200),300);
  assert.equal(m.keyboardPaneWidth(432,'End',false,1200),864);
  assert.equal(m.keyboardPaneWidth(300,'ArrowLeft',true,1200),300);
  assert.equal(m.keyboardPaneWidth(432,'Tab',false,1200),undefined);
});
test('reset restores ratio for current measured area, not persisted old width',()=>{
  assert.equal(m.paneWidth(600,1200),600);assert.equal(m.paneWidth(null,1200),432);
  assert.equal(m.paneWidth(null,1000),360);assert.equal(m.paneWidth(600,800),464);
});
test('pointer admission and ownership reject takeover, foreign termination and late events',()=>{
  assert.equal(m.canBeginResize(null,false,true,0),true);
  for(const args of [[1,false,true,0],[null,true,true,0],[null,false,false,0],[null,false,true,2]]) assert.equal(m.canBeginResize(...args),false);
  assert.equal(m.ownsResize(21,21),true);assert.equal(m.ownsResize(21,22),false);assert.equal(m.ownsResize(null,21),false);
});
