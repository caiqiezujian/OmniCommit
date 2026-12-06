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

// The audio matcher owns speaker identity. The same merged range can include two
// speakers and results may precede the text, arrive late, or be replayed at EOF.
vm.runInContext(`turnLog.currentId = "browser-local"; webMeetingId = "meeting-new";
  turnLog.current = {all: []}; turnLog.append = row => turnLog.current.all.push(row);
  speakers = new MeetingSpeakerTranscript("probe-session", recordDisplay);
  speakers.logId = turnLog.currentId; transcript = []`, ctx);
let turn = 0;
function commit(src, parts, action = 'DIRECT') {
  ctx.result = {type:'result', turn:++turn, action, src, delivered_segments:parts, display_text:'未提交候选',
                end_seconds:turn, generation_seconds:0};
  vm.runInContext('showResult(result)', ctx);
}
function part(text, id, start, end, extra = {}) {
  return {text, speaker_segment_id:id, speaker_status:'pending', start_seconds:start, end_seconds:end, ...extra};
}
function arrive(eventId, id, speaker, start, end, reason, session = 'probe-session') {
  ctx.snapshot = {session_id:session, sample_rate:16000, events:[{event_id:eventId, kind:'probe', source_turn:id,
    start_sample:start*16000, end_sample:end*16000, speaker_segment_id:id,
    speaker_number:speaker, speaker_status:speaker ? 'confirmed' : 'pending', reason}]};
  vm.runInContext('showSpeakerUpdate(snapshot)', ctx);
}
const labels = () => Array.from(vm.runInContext('transcript.filter(p => typeof p !== "string").map(p => p.label.textContent)', ctx));
commit('', []);  // A provisional DIRECT must never appear before delivery.
assert.deepEqual(labels(), []);
commit('  Wow,', [part('  ', 1, 0, 1), part('Wow,', 1, 0, 1, {speaker_change:true})]);
commit(' so crisp.', [part(' so crisp.', 1, 1, 2)]);
assert.deepEqual(labels(), ['说话人待定']);
arrive(0, 1, 1, 0, 2, '登记第一个声音');
commit('', []); // the new speaker is held by the ASR merge
arrive(1, 2, 2, 2, 4, '已核对参考，登记第二位');
commit('是啊，我刚试了。', [part('是啊，我刚试了。', 2, 2, 5, {speaker_change:true})], 'WAIT');
commit('新品', [part('新品', 2, 5, 6)]);
commit('。すごいですね。', [part('。', 2, 6, 7, {ambiguous:true}),
                         part('すごいですね。', 3, 6, 7, {ambiguous:true, speaker_change:true})]);
assert.deepEqual(labels(), ['说话人 1','说话人 2','说话人待定']);
arrive(2, 3, null, 6, 7, '不足1.5秒');
arrive(3, 3, 99, 7, 9, '旧场结果', 'previous-meeting');
assert.equal(labels().at(-1), '说话人待定');
arrive(3, 3, 3, 7, 9, '目标局部标签首次出现');
commit('没错。', [part('没错。', 4, 9, 10, {speaker_change:true, speaker_number:2, speaker_status:'confirmed'})]);
commit('继续。', [part('继续。', 4, 10, 11)]);
arrive(3, 3, 99, 6, 9, '重复推送');  // final HTTP snapshot replays earlier WS events
assert.deepEqual(labels(), ['说话人 1','说话人 2','说话人 3','说话人 2']);
field('saveText').onclick();
assert.equal(downloaded, '说话人 1　  Wow, so crisp.\n说话人 2　是啊，我刚试了。新品。\n说话人 3　すごいですね。\n说话人 2　没错。继续。');
field('saveLog').onclick();
const debug = downloaded.trim().split('\n').map(line => JSON.parse(line));
assert.ok(debug.length > 5 && debug.every(r => r.meeting_id === 'meeting-new'));
assert.deepEqual(debug.filter(r => r.事件 === '网页更新编号').map(r => [r.说话段,r.之前编号,r.显示编号,r.当前段落正文]),
  [[1,null,1,'  Wow, so crisp.'],[3,null,3,'すごいですね。']]);
assert.ok(debug.some(r => r.事件 === '网页另起一段' && r.说话段 === 3 && r.轮 === 7));
assert.ok(debug.some(r => r.type === 'speaker_timeline' && r.events[0].reason === '不足1.5秒'));
assert.ok(!debug.some(r => r.显示编号 === 99 || r.新增显示正文 === '未提交候选'));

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
