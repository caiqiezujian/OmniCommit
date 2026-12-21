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
  replaceChildren(...children) { this.children = children; }
  setAttribute(key, value) { this.attributes[key] = value; }
  get textContent() { return this.children.map(el => el.textContent).join(''); }
  set textContent(value) { this.children = [{textContent: value}]; }
  get childElementCount() { return this.children.filter(el => el.tag).length; }
}
const context = vm.createContext({
  document: {createElement: tag => new Element(tag), createTextNode: text => ({textContent: text})},
});
vm.runInContext(script, context);

function expand(details) {
  details.open = true;
  details.ontoggle();
  return details.children[1];
}

const diagnosticTurn = {type: 'result', event: 'audio', turn: 5, action: 'WAIT', text: '<|WAIT|>',
  start_seconds: 4, end_seconds: 5, queue_wait_seconds: 0.125, generation_seconds: 0.25, window_start_seconds: 2,
  diagnostics: {history_start_seconds: 2, history_end_seconds: 4, history_turns: 2,
    history_first_turn: 3, history_last_turn: 4, recent_history: [{turn: 4, text: '<|WAIT|>'}],
    model_audio_seconds: 3, wait_streak: 2, wait_seconds: 2, flags: ['连续等待'],
    generated_tokens: 1, prompt_tokens: 500, num_cached_tokens: 0, finish_reason: 'stop', stop_reason: 42,
    timings_ms: {prepare: 4.2, decode: 23.5}, audio_file: 'audio/00005.wav',
    tokens: [{id: 712, text: '<|WAIT|>', rank: 1, logprob: 0,
      top: [{id: 713, text: ' <img>\n', logprob: -3.5}]}]}};

test('single-pass diagnostics are lazy, showing actual history, cache, and safely quoted token alternatives', () => {
  const [details] = context.logEntry(diagnosticTurn, null, 'live').children;
  assert.equal(details.childElementCount, 1);
  assert.match(details.textContent, /连续 WAIT 2 轮.*连续等待/);
  const panel = expand(details);
  assert.ok(panel.textContent.includes('原始输出"<|WAIT|>"'));
  assert.match(panel.textContent, /推理前历史2\.000–4\.000 s.*第 3–4 轮.*最近历史第 4 轮/);
  assert.match(panel.textContent, /模型音频3\.000 s.*audio\/00005.wav.*本轮后窗口2\.000–5\.000 s/);
  assert.match(panel.textContent, /输入 500.*KV 命中 0.*生成 1.*stop_reason 42/);
  assert.match(panel.textContent, /排队 0\.125 s.*生成 0\.250 s.*prepare 4.2.*decode 23.5/);
  assert.ok(!panel.textContent.includes('713'));
  const [tokens, json] = panel.children.filter(el => el.tag === 'details');
  assert.equal(json.childElementCount, 1);
  const body = expand(tokens);
  assert.equal(body.children[0].tag, 'table');
  assert.match(body.textContent, /logprob.*排名.*712.*"<\|WAIT\|>".*713/);
  assert.ok(body.textContent.includes(JSON.stringify(' <img>\n')));
  assert.ok(body.textContent.includes('-3.5'));
  assert.deepEqual(JSON.parse(expand(json).textContent), diagnosticTurn);
  expand(details);
  assert.equal(details.childElementCount, 2);
});

test('single-pass handles missing logprobs, absent token data, and a truncated candidate', () => {
  const compact = context.tokenTable([{id: 0, text: '  '}]);
  assert.ok(compact.textContent.includes('"  "'));
  assert.doesNotMatch(compact.textContent, /logprob|排名|候选/);
  const row = {type: 'result', turn: 2, event: 'audio', action: null, text: '',
    truncation: {status: 'gap', start_seconds: 1, end_seconds: 2, candidate_text: '<|DIRECT|>draft'},
    diagnostics: {raw_text: '<|DIRECT|>draft', history_turns: 0, tokens: []}};
  const [details] = context.logEntry(row).children;
  assert.doesNotMatch(details.textContent, /draft/);
  const panel = expand(details);
  assert.match(panel.textContent, /原始输出"<\|DIRECT\|>draft".*协议文本"".*截断候选（未提交）.*draft/);
  assert.match(panel.textContent, /逐 token 明细本轮未返回/);
  assert.doesNotMatch(panel.textContent, /undefined|NaN|KV 命中/);
});

test('a repeated phrase marks the original DIRECT, keeping the exact history turns and cache ratio', () => {
  const history = context.logHistory();
  const row = {...diagnosticTurn, action: 'DIRECT', text: '好好好', diagnostics: {
    history_turn_ids: [1, 4], wait_streak: 0, wait_seconds: 0, flags: ['末尾连续重复'],
    repeated_tail: {text: '好', count: 3}, prompt_tokens: 50, num_cached_tokens: 41, cache_hit_ratio: 0.82}};
  context.indexLogRow(history, diagnosticTurn);
  assert.equal(history.waitRun, 2);
  context.indexLogRow(history, row);
  assert.equal(history.waitRun, 0);
  assert.equal(history.DIRECT[0], row);
  assert.equal(history.interventions.at(-1), row);
  const panel = expand(context.logEntry(row).children[0]);
  assert.match(panel.textContent, /好好好.*"好" × 3.*第 1、4 轮.*KV 命中 41（82.0%）/);
});

test('JSONL retains the original diagnostic event, session and receipt time without changing HTTP or legacy rows', async () => {
  const fields = new Map();
  function field(id) {
    if (!fields.has(id)) fields.set(id, new Element(id));
    return fields.get(id);
  }
  const records = new Map();
  context.MeetingLogArchive = class {
    start() { const id = 'browser-' + records.size; records.set(id, []); return id; }
    async list() { return []; }
    append(id, row) { records.get(id).push(row); }
    async flush() {}
    async read(id) { return records.get(id); }
  };
  const Log = vm.runInContext('MeetingTurnLog', context);
  field('logPanel').open = true;
  let output;
  const journal = new Log(field, (_name, _format, text) => { output = text.trim().split('\n').map(JSON.parse); });
  const ready = {type: 'ready', protocol: 'fourth', decode_policy: 'single_pass', session_id: 'run-01',
    chunk_seconds: 1, system_prompt: '示例 <prompt>', log_path: 'run-01/events.jsonl'};
  journal.start('file', 'sample.wav');
  journal.append(ready);
  journal.append(diagnosticTurn);
  journal.append({type: 'result', event: 'end_of_audio', turn: 6, action: 'DIRECT', text: '收尾'});
  assert.equal(journal.current.model.length, 2);
  assert.equal(journal.current.DIRECT.length, 0);
  assert.match(field('logCounts').textContent, /音频轮 WAIT 1 · DIRECT 0 · 收尾 DIRECT/);
  journal.append({type: 'error', error: '推理异常', log_error: '服务器写入失败'});
  assert.equal(field('logTrace').hidden, false);
  assert.match(field('logSessionInfo').textContent, /run-01.*events.jsonl.*服务器写入失败/);
  assert.equal(field('logPromptText').textContent, ready.system_prompt);
  assert.equal(journal.current.interventions.length, 1);
  journal.export(true);
  assert.equal(output.length, 4);
  assert.ok(output.every(row => row.session_id === 'run-01' && Number.isFinite(Date.parse(row.client_received_at))));
  assert.deepEqual(output[1].diagnostics, diagnosticTurn.diagnostics);
  assert.equal(diagnosticTurn.client_received_at, undefined);
  const previous = journal.currentId;
  const archived = output;
  journal.start('microphone');
  journal.append({type: 'ready', protocol: 'fourth', decode_policy: 'http', system_prompt: 'HTTP <|WAIT|>'});
  assert.equal(field('logTrace').hidden, false);
  assert.equal(field('logPrompt').hidden, false);
  assert.equal(field('logPromptText').textContent, 'HTTP <|WAIT|>');
  for (const policy of ['http', undefined]) {
    journal.start('microphone');
    const event = {type: 'ready', protocol: 'fourth'};
    if (policy) event.decode_policy = policy;
    journal.append(event);
    journal.export(true);
    assert.deepEqual(output, [event]);
    assert.equal(field('logTrace').hidden, true);
    assert.equal(field('logPromptText').textContent, '');
  }
  await journal.select(previous);
  journal.export(true);
  assert.deepEqual(output, archived);
  assert.equal(field('logTrace').hidden, false);
});

test('an empty DIRECT is shown verbatim as invalid output, never counted as a WAIT', () => {
  const row = {type: 'result', event: 'audio', turn: 1, action: null,
    text: '<|DIRECT|>  ', protocol_error: 'Expected nonempty transcript text'};
  const history = context.logHistory();
  context.indexLogRow(history, row);
  assert.deepEqual([history.model.length, history.WAIT.length, history.DIRECT.length], [1, 0, 0]);
  const [details] = context.logEntry(row, null, 'live').children;
  assert.ok(details.textContent.includes('模型输出格式异常 · "<|DIRECT|>  "'));
});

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
