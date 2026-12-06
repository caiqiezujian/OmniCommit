import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const bundle = new URL('../web/meeting-v2/', import.meta.url);
const script = readFileSync(new URL('turn-log.js', bundle), 'utf8');

class Element {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.attributes = {};
    this.dataset = {};
    this.classList = {add: cls => { this.className += ' ' + cls; }};
  }
  append(...children) { this.children.push(...children); }
  setAttribute(key, value) { this.attributes[key] = value; }
  get textContent() { return this.children.map(el => el.textContent).join(''); }
  set textContent(value) { this.children = [{textContent: value}]; }
  get childElementCount() { return this.children.filter(el => el.tag).length; }
}
const context = vm.createContext({
  document: {createElement: tag => new Element(tag), createTextNode: text => ({textContent: text})},
});
vm.runInContext(script, context);

test('a WAIT can be reviewed and downloaded, with no previous turn at the start', () => {
  const calls = [];
  const review = {
    available: () => true, availablePair: () => false,
    play: (...args) => calls.push(args), download: (...args) => calls.push(args),
  };
  const row = {type: 'result', event: 'audio', turn: 1, action: 'WAIT', start_seconds: 0, end_seconds: 1};
  const [details, audio] = context.logEntry(row, review, 'live').children;
  assert.match(details.textContent, /本轮新增音频 · 会话 0.000–1.000 s/);
  assert.match(details.textContent, /本轮提交文字 · WAIT/);
  const [play, pair, download] = audio.children;
  assert.equal(pair.disabled, true);
  play.onclick();
  download.onclick();
  assert.deepEqual(calls, [['live', 1, false], ['live', 1]]);
});

test('the pair button uses the true previous audio turn and displays attributed text', () => {
  const calls = [];
  const review = {
    available: () => true, availablePair: (id, turn) => id === 'file' && turn === 5,
    play: (...args) => calls.push(args),
  };
  const row = {type: 'result', event: 'audio', turn: 5, action: 'DIRECT',
    source_start_seconds: 42.25, source_end_seconds: 43.25,
    text: '<|DIRECT|>预算。<|SPK_CHANGE|>可以。',
    transcript_parts: [{text: '预算。', speaker_change: false}, {text: '可以。', speaker_change: true}]};
  const [details, audio] = context.logEntry(row, review, 'file').children;
  assert.match(details.textContent, /原文件 42.250–43.250 s/);
  assert.match(details.textContent, /本轮提交文字 · DIRECT预算。换人可以。/);
  assert.equal(audio.children[1].disabled, false);
  audio.children[1].onclick();
  assert.deepEqual(calls, [['file', 5, true]]);
  details.open = true;
  details.ontoggle();
  assert.match(details.children[1].textContent, /<\|SPK_CHANGE\|>/);
});

test('old text stays readable when audio is unavailable and an end event has no clip', () => {
  const review = {available: () => false};
  const row = {type: 'result', event: 'audio', turn: 10, action: 'DIRECT', display_text: 'Hello.'};
  const [details, audio] = context.logEntry(row, review, 'archived').children;
  assert.ok(details.textContent.includes('Hello.'));
  assert.equal(audio.textContent, '此轮音频未保留');
  assert.equal(context.logEntry({...row, event: 'end_of_audio'}, review, 'archived').childElementCount, 1);
  assert.equal(context.logEntry({type: 'file_wait'}, review, 'archived').childElementCount, 1);
});

test('one inline recovery row shows its source turns and result', () => {
  const row = {type: 'result', event: 'audio', turn: 9, action: 'DIRECT', display_text: 'Nine.',
    recovery: {mode: 'inline', start_turn: 4, end_turn: 9, status: 'accepted'}};
  const [details] = context.logEntry(row, null, 'live').children;
  assert.match(details.textContent, /单路恢复 · 第 4–9 轮 · 已提交/);
  assert.match(details.textContent, /Nine\./);
});

test('the turn log distinguishes held candidates, a merged commit and a release on EOF', () => {
  const opening = {type:'result', event:'audio', turn:6, action:'DIRECT',
    text:'<|DIRECT|><|SPK_CHANGE|>是啊，', display_text:'是啊，', src:''};
  const merged = {...opening, turn:8, text:'<|DIRECT|><|SPK_CHANGE|>是啊，我刚试了。',
    display_text:'是啊，我刚试了。', src:'是啊，我刚试了。', speaker_merge:{start_turn:6, end_turn:8}};
  const end = {...opening, event:'end_of_audio', action:'WAIT', text:'<|WAIT|>', display_text:'', src:'最后一句。'};
  assert.match(context.turnLogText(opening), /<\|SPK_CHANGE\|>是啊，.*本轮未上屏$/);
  assert.match(context.turnLogText(merged), /换人合并解码 · 第 6–8 轮.*上屏 · 是啊，我刚试了。$/);
  assert.match(context.logEntry(end, null, 'meeting').textContent, /WAIT.*上屏 · 最后一句。/);
});

test('downloaded turn TXT shows the actual page label and the latest diagnostic for that exact segment', () => {
  const ready = {type:'ready', meeting_id:'actual-meeting', speaker_timeline_enabled:true, speaker_session_id:'meeting-a'};
  const result = {type:'result', event:'audio', turn:16, action:'DIRECT', text:'初めまして。', src:'初めまして。',
    delivered_segments:[{speaker_segment_id:3, source_turn:14}],
    speaker_probe_state:{段号:4, 起始轮:23, 状态:'已提交后台'}};
  const display = {type:'web_display', 说话段:3, 显示编号:null, 新增显示正文:'初めまして。'};
  const pending = {event_id:1, kind:'probe', speaker_segment_id:3, source_turn:14, target:'whole',
    attempt:1, speaker_number:null, start_sample:208000, end_sample:240000, reason:'参考覆盖不足'};
  const confirmed = {...pending, event_id:2, attempt:2, speaker_number:3, end_sample:256000, reason:'已核对参考',
    queue_ms:6, elapsed_ms:191};
  const timeline = {type:'speaker_timeline', session_id:'meeting-a', sample_rate:16000, events:[confirmed, pending]};
  const all = [ready, result, display, timeline, {...timeline, session_id:'meeting-b', events:[{...confirmed,
    event_id:6, speaker_number:9}]}];
  let body;
  const log = {view:{all, model:[result]}, selectedId:'archive', sessions:new Map([['archive',
    {id:'archive', startedAt:new Date(0).toISOString(), sourceKind:'file'}]]),
    download(name, type, text) { body = text; }};
  const write = vm.runInContext('MeetingTurnLog.prototype.export', context);
  write.call(log, false);
  assert.ok(body.startsWith(context.turnLogText(result) + '\n'));
  assert.match(body, /会议号 actual-meeting/);
  assert.match(body, /发言段 3 · 起始轮 14 · 网页显示待定.*第 2 次判断得到说话人 3.*13.000–16.000 s.*已核对参考.*推理及比对 191 ms/);
  assert.match(body, /发言段 4 · 起始轮 23 · 未记录网页显示编号 · 未记录本段 MOSS 判断事件 · 最近进度 已提交后台/);
  assert.doesNotMatch(body, /说话人 9|参考覆盖不足/);
  all.push({...display, 事件:'网页更新编号', 显示编号:3});
  write.call(log, false);
  assert.match(body, /发言段 3 · 起始轮 14 · 网页显示说话人 3/);
  write.call(log, true);
  assert.deepEqual(body.trim().split('\n').map(line => JSON.parse(line)), all);
});

test('missing, disabled and legacy speaker events stay distinguishable in text diagnostics', () => {
  const summary = rows => context.speakerLogSummary(rows).join('\n');
  assert.match(summary([]), /没有可对应到发言段的编号记录/);
  assert.match(summary([{type:'ready', speaker_timeline_enabled:false}]), /未开启说话人编号/);
  assert.match(summary([{type:'speaker_timeline', events:[{kind:'window'}]}]), /按窗口编号/);
  const row = {type:'speaker_timeline', sample_rate:16000, events:[{kind:'probe', event_id:0,
    speaker_segment_id:1, source_turn:1, attempt:0, reason:'说话人识别队列已满'}]};
  assert.match(summary([row]), /编号事件待定 · 说话人识别队列已满/);
});
