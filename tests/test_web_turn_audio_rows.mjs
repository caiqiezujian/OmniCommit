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

test('sliding review shows the window actually heard and its WAIT outcome', () => {
  const row = {type: 'result', event: 'audio', turn: 6, action: 'WAIT', display_text: '',
    recovery: {mode: 'wait_review', phase: 'sliding', start_turn: 2, end_turn: 6, status: 'wait'}};
  const [details] = context.logEntry(row, null, 'live').children;
  assert.match(details.textContent, /滑窗前移 · 第 2–6 轮 · 继续等待/);
});

test('HTTP journal distinguishes original calls, adopted history, pending text, and actual src', () => {
  const row = {type:'result', event:'audio', turn:3, action:'DIRECT', src:'几点到？',
    model_calls:[{'方式':'换人预判', '模型原始输出':'<|DIRECT|>九点'},
      {'方式':'换人合并解码', '本次待识别音频_s':[0,3], '模型原始输出':'<|DIRECT|>几点到？<|SPK_CHANGE|>九点到。'}],
    history_write:{'回复':'<|DIRECT|>几点到？'},
    speaker_delivery:{pending_text:'<|SPK_CHANGE|>九点到。', next:'等待下一包'}};
  const [details] = context.logEntry(row, null, 'http').children;
  assert.match(details.textContent, /换人预判.*换人合并解码 0–3 s.*写入历史.*HTTP src几点到？换人暂存.*九点到。.*等待下一包/);
  const history = context.logHistory();
  context.indexLogRow(history, row);
  assert.equal(history.interventions.length, 1);
  const end = {type:'result', event:'end_of_audio', turn:4, action:null, src:'<|SPK_CHANGE|>九点到。'};
  assert.match(context.logEntry(end).textContent, /音频结束.*HTTP src<\|SPK_CHANGE\|>九点到。/);
  const error = {...end, event:'audio', src:'', error:'推理超时', truncation:{status:'gap', start_seconds:3, end_seconds:4}};
  assert.match(context.logEntry(error).textContent, /转录待核对.*处理失败推理超时.*HTTP src（空）/);
});
