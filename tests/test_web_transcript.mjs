// Run with node Fourth/tests/test_web_transcript.mjs.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';

const app = readFileSync(new URL('../web/meeting-v2/app.js', import.meta.url), 'utf8');
const turnAudio = readFileSync(new URL('../web/meeting-v2/turn-audio.js', import.meta.url), 'utf8');
const log = readFileSync(new URL('../web/meeting-v2/turn-log.js', import.meta.url), 'utf8');
const fields = new Map();
function element() {
  return {
    children: [], files: [],
    get textContent() { return this.value ?? this.children.map(el => el.textContent).join(""); },
    set textContent(value) { this.value = value; },
    append(row) { this.children.push(row); },
    setAttribute() {},
    addEventListener() {},
  };
}
function field(id) {
  if (!fields.has(id)) fields.set(id, element());
  return fields.get(id);
}
let downloaded;
const ctx = vm.createContext({
  document: {getElementById: field, querySelectorAll: () => [], createElement: element, createTextNode: text => ({textContent: text})},
  MeetingTurnLog: class {}, fetch: () => new Promise(() => {}),
  save: text => { downloaded = text; }
});
vm.runInContext(`(() => {${log}; Object.assign(globalThis, {gapMessage, indexLogRow, logHeading, logHistory});})();`, ctx);
vm.runInContext(turnAudio, ctx);
vm.runInContext(app, ctx);
vm.runInContext('download = (name, type, text) => save(text)', ctx);
const words = field('words');
for (const [action, text] of [
  ['DIRECT', 'Please'], ['WAIT', ''], ['DIRECT', ' continue'], ['DIRECT', '。然后呢？\nYes.'],
]) {
  ctx.result = {type:'result', action, display_text:text, end_seconds:5, generation_seconds:.1};
  vm.runInContext('showResult(result)', ctx);
}
assert.deepEqual(words.children.map(el => el.textContent), ['Please continue。然后呢？\nYes.']);
field('saveText').onclick();
assert.equal(downloaded, words.children.map(el => el.textContent).join('\n'));
const gap = {type:'result', turn:8, event:'audio', action:null, text:'', display_text:'',
  start_seconds:1.5, end_seconds:2, generation_seconds:.1,
  truncation:{status:'gap', start_seconds:1, end_seconds:2, source_start_seconds:13, source_end_seconds:14}};
const resumed = {...gap, action:'DIRECT', text:'Next.', display_text:'Next.', truncation:{status:'recovered'}};
for (const result of [gap, resumed]) {
  ctx.result = result;
  vm.runInContext('showResult(result)', ctx);
}
const notice = field('gapNotice');
assert.equal(notice.hidden, false);
assert.match(notice.textContent, /原文件 13.000–14.000 秒/);
assert.equal(words.children.at(-1).textContent, 'Next.');
assert.equal(words.children.length, 2);
field('saveText').onclick();
assert.match(downloaded, /\[原文件 13.000–14.000 秒，转录待核对\]\nNext\.$/);
const history = ctx.logHistory();
for (const result of [gap, resumed]) ctx.indexLogRow(history, result);
assert.equal(history.model.length, 2);
assert.equal(history.gaps.length, 1);
assert.equal(history.DIRECT.length, 1);
assert.equal(history.WAIT.length, 0);
assert.match(ctx.logHeading(gap), /原文件 13.000–14.000 秒/);
assert.match(ctx.logHeading(resumed), /重试已完成/);
assert.match(ctx.gapMessage({event:'end_of_audio', truncation:{start_seconds:8, end_seconds:8}}), /结束轮/);
const switches = [{text:' Okay', speaker_change:false}, {text:'好。', speaker_change:true},
                  {text:' Weiter.', speaker_change:true}];
ctx.result = {...resumed, transcript_parts:switches, text:'<|DIRECT|> Okay<|SPK_CHANGE|>好。<|SPK_CHANGE|> Weiter.'};
vm.runInContext('showResult(result)', ctx);
assert.deepEqual(words.children.slice(-3).map(el => el.textContent), ['Next. Okay', '好。', ' Weiter.']);
assert.equal(words.children.at(-1).className, 'segment speaker-change');
field('saveText').onclick();
assert.ok(downloaded.endsWith('Next. Okay\n好。\n Weiter.'));
assert.ok(!downloaded.includes('<|'));

// A draft must never enter the visible transcript, including when the model took
// a different action than the client sees or when the last draft is flushed.
words.children = [];
vm.runInContext('health = {decode_policy:"http"}; transcript = []; currentParagraph = null;', ctx);
function deliver(payload) {
  ctx.result = {type:'result', event:'audio', action:'DIRECT', end_seconds:5, generation_seconds:.1,
    transcript_parts:[{speaker_change:true, text:'临时草稿'}], src:'', delivered_parts:[], ...payload};
  vm.runInContext('showResult(result)', ctx);
}
deliver({src:'几点到？', delivered_parts:[{text:'几点到？'}]});
deliver({action:'WAIT'});
assert.deepEqual(words.children.map(el => el.textContent), ['几点到？']);
deliver({src:'<|SPK_CHANGE|>九点到。', delivered_parts:[{speaker_change:true, text:'九点到。'}]});
deliver({...gap, status:'error', error:'解码异常'});
assert.match(notice.textContent, /解码异常/);
deliver({action:'WAIT', src:'<|SPK_CHANGE|>好的。', delivered_parts:[{speaker_change:true, text:'好的。'}]});
deliver({event:'end_of_audio', action:null, src:'再见。', delivered_parts:[{speaker_change:false, text:'再见。'}]});
assert.deepEqual(words.children.map(el => el.textContent), ['几点到？', '九点到。', '好的。再见。']);
field('saveText').onclick();
assert.equal(downloaded, '几点到？\n九点到。\n好的。再见。');

// Flush a pending speaker while capture finishes another audio packet.
// The next audio request must wait for the manual flush's reply.
const sent = [];
let resolveFlush;
ctx.manual = new Promise(resolve => { resolveFlush = resolve; });
ctx.sent = sent;
ctx.location = {protocol:'https:', host:'localhost'};
ctx.WebSocket = class {
  send(packet) {
    const {type} = JSON.parse(packet);
    sent.push(type);
    const reply = {type:'result', event:'flush', src:'<|SPK_CHANGE|>暂存。', action:null, turn:5,
      delivered_parts:[{text:'暂存。', speaker_change:true}], end_seconds:5, generation_seconds:0};
    const finish = () => this.onmessage({data:JSON.stringify(reply)});
    if (type === 'flush') ctx.manual.then(finish);
    else queueMicrotask(finish);
  }
};
vm.runInContext('running = {channel: new Channel(() => {}, () => {})}', ctx);
deliver({speaker_delivery:{pending_text:'<|SPK_CHANGE|>暂存。'}});
assert.equal(field('flush').disabled, false);
const flushing = field('flush').onclick();
const next = vm.runInContext('running.channel.request({type:"file_next"})', ctx);
assert.deepEqual(sent, ['flush']);
resolveFlush();
await Promise.all([flushing, next]);
assert.deepEqual(sent, ['flush', 'file_next']);
assert.equal(field('flush').disabled, true);
assert.equal(words.children.at(-1).textContent, '暂存。');
console.log('ASR transcript row and export checks passed');
