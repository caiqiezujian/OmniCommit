// Run with node Fourth/tests/test_web_transcript.mjs.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';

const app = readFileSync(new URL('../web/meeting-v2/app.js', import.meta.url), 'utf8');
const turnAudio = readFileSync(new URL('../web/meeting-v2/turn-audio.js', import.meta.url), 'utf8');
const speakerScript = readFileSync(new URL('../web/meeting-v2/speaker-transcript.js', import.meta.url), 'utf8');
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
vm.runInContext(speakerScript, ctx);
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

vm.runInContext('speakers = new MeetingSpeakerTranscript("meeting-new"); transcript = []', ctx);
function commit(src, segments, action = 'DIRECT') {
  ctx.result = {type:'result', action, src, delivered_segments:segments, display_text:'未提交候选',
                end_seconds:8, generation_seconds:0};
  vm.runInContext('showResult(result)', ctx);
}
function arrive(id, eventId, start, end, rows, kind = 'window') {
  ctx.snapshot = {session_id:id, sample_rate:16000, events:[{event_id:eventId, kind,
    start_sample:start*16000, end_sample:end*16000,
    segments:rows.map(([a,b,speaker_id]) => ({start_sample:a*16000, end_sample:b*16000, speaker_id}))}]};
  vm.runInContext('showSpeakerUpdate(snapshot)', ctx);
}
const labels = () => Array.from(vm.runInContext('transcript.filter(p => typeof p !== "string").map(p => p.label.textContent)', ctx));
commit('', []);   // Held DIRECT must not leak its raw candidate.
assert.deepEqual(labels(), []);
commit('预算', [{text:'预算', start_seconds:0, end_seconds:1}]);
commit('可以。', [{text:'可以。', start_seconds:1, end_seconds:2}]);
commit('OK.', [{text:'OK.', start_seconds:2, end_seconds:3, speaker_change:true}], 'WAIT');
assert.deepEqual(labels(), ['说话人 1','说话人 2']);
arrive('previous-meeting', 0, 0, 4, [[0,4,9]]);
assert.deepEqual(labels(), ['说话人 1','说话人 2']);
arrive('meeting-new', 0, 0, 4, [[0,2,7],[2,4,1]]);
assert.deepEqual(labels(), ['说话人 1','说话人 2']);
field('saveText').onclick();
assert.equal(downloaded, '说话人 1　预算可以。\n说话人 2　OK.');
commit('好。', [{text:'好。', start_seconds:3, end_seconds:4}]);
commit('请继续。', [{text:'请继续。', start_seconds:4, end_seconds:5, ambiguous:true, speaker_change:true}]);
commit('商品预算', [{text:'商品预算', start_seconds:5, end_seconds:7}]);
assert.deepEqual(labels(), ['说话人 1','说话人 2','说话人待定']);
arrive('meeting-new', 1, 4, 5, [], 'gap');  // no effect on a paragraph's label
arrive('meeting-new', 2, 5, 8, [[5,7,7],[7,8,1]]);
assert.deepEqual(labels(), ['说话人 1','说话人 2','说话人 1']);
commit('确认了。', [{text:'确认了。', start_seconds:7, end_seconds:8}]); // tail contains the next voice
assert.deepEqual(labels(), ['说话人 1','说话人 2','说话人 1']);
commit('三号', [{text:'三号', start_seconds:8, end_seconds:9, speaker_change:true}]);
arrive('meeting-new', 3, 8, 9, [[8,9,6]]);
commit('二号', [{text:'二号', start_seconds:9, end_seconds:10, speaker_change:true}]);
arrive('meeting-new', 4, 9, 10, [[9,10,1]]);
assert.deepEqual(labels(), ['说话人 1','说话人 2','说话人 1','说话人 3','说话人 2']);
field('saveText').onclick();
assert.equal(downloaded, '说话人 1　预算可以。\n说话人 2　OK.好。\n说话人 1　请继续。商品预算确认了。\n说话人 3　三号\n说话人 2　二号');
commit('还在说。', [{text:'还在说。', start_seconds:10, end_seconds:18}]);
arrive('meeting-new', 5, 10, 18, [[10,18,null]]);
assert.equal(labels().at(-1), '说话人 2');

// An initial marker labels the first visible speaker. If MOSS misses the
// first speaker entirely, its first enrolled voice may be the second person.
vm.runInContext('speakers = new MeetingSpeakerTranscript("missed-first"); transcript = []', ctx);
commit('  Wow,', [{text:'  ', start_seconds:0, end_seconds:1},
                   {text:'Wow,', start_seconds:0, end_seconds:1, speaker_change:true}]);
commit(' it is so crisp.', [{text:' it is so crisp.', start_seconds:1, end_seconds:2}]);
commit('', []); // two provisional turns were held before the merged release
commit('', []);
commit('是啊，我刚试了。', [{text:'是啊，我刚试了。', start_seconds:2, end_seconds:5, speaker_change:true}]);
commit('新品', [{text:'新品', start_seconds:5, end_seconds:6}]);
commit('すごいですね。', [{text:'すごいですね。', start_seconds:6, end_seconds:7, speaker_change:true}]);
commit('没错。', [{text:'没错。', start_seconds:7, end_seconds:8, speaker_change:true}]);
arrive('missed-first', 0, 0, 8, [[0,2,null],[2,6,1],[6,7,2],[7,8,1]]);
assert.deepEqual(labels(), ['说话人 1','说话人 2','说话人待定','说话人 2']);
arrive('missed-first', 0, 0, 8, [[0,8,1]]); // repeated snapshot
assert.deepEqual(labels(), ['说话人 1','说话人 2','说话人待定','说话人 2']);
assert.deepEqual(words.children.slice(-4).map(p => p.textContent), [
  '说话人 1  Wow, it is so crisp.', '说话人 2是啊，我刚试了。新品', '说话人待定すごいですね。', '说话人 2没错。',
]);
field('saveText').onclick();
assert.ok(downloaded.startsWith('说话人 1　  Wow,'));

// Streaming IDs are final meeting-local numbers. Missing an opening sample
// must not hide a later ID, and a repeated Omni marker is only diagnostic
// until the merged text is actually delivered.
vm.runInContext('speakers = new MeetingSpeakerTranscript("stream", "nemotron"); transcript = []', ctx);
commit('Wow.', [{text:'Wow.', start_seconds:0, end_seconds:1}]);
commit('是啊。', [{text:'是啊。', start_seconds:1, end_seconds:2, speaker_change:true}]);
assert.deepEqual(labels(), ['说话人待定', '说话人待定']);
arrive('stream', 0, 0, 1, [], 'gap');
arrive('stream', 1, 1, 2, [[1,2,2]]);
assert.deepEqual(labels(), ['说话人待定', '说话人 2']);
commit('', []);
commit('', [], 'WAIT');
arrive('stream', 2, 2, 2.5, [[2,2.5,2],[2,2.5,3]]);
commit('すごいですね。', [{text:'すごいですね。', start_seconds:2, end_seconds:5, speaker_change:true}]);
assert.deepEqual(labels(), ['说话人待定', '说话人 2','说话人待定']); // overlap alone cannot settle ownership
arrive('stream', 3, 2.5, 3, [[2.5,3,3]]);
assert.deepEqual(labels(), ['说话人待定', '说话人 2','说话人 3']); // no wait for the full merged window
arrive('stream', 4, 3, 5, [[3,5,3]]);
arrive('stream', 5, 5, 6, [[5,6,1]]);
commit('Back.', [{text:'Back.', start_seconds:5, end_seconds:6, speaker_change:true}]);
commit('再来。', [{text:'再来。', start_seconds:6, end_seconds:7, speaker_change:true}]);
arrive('stream', 6, 6, 7, [[6,7,2]]);
assert.deepEqual(labels(), ['说话人待定', '说话人 2','说话人 3','说话人 1','说话人 2']);
field('saveText').onclick();
assert.equal(downloaded, '说话人待定　Wow.\n说话人 2　是啊。\n说话人 3　すごいですね。\n说话人 1　Back.\n说话人 2　再来。');

// Out-of-band identity updates must never consume the pending audio reply.
ctx.location = {protocol:'https:', host:'example.test'};
ctx.WebSocket = class {
  constructor() { this.packets = []; }
  send(packet) { this.packets.push(packet); }
};
const channel = vm.runInContext('new Channel(() => {}, (row) => showSpeakerUpdate(row))', ctx);
channel.socket.onopen();
await channel.open;
const promise = channel.request({type:'file_next'});
channel.socket.onmessage({data:JSON.stringify({...ctx.snapshot, type:'speaker_timeline'})});
assert.ok(channel.pending);
channel.socket.onmessage({data:JSON.stringify({type:'file_wait'})});
assert.equal((await promise).type, 'file_wait');
console.log('Fourth transcript row and export checks passed');
