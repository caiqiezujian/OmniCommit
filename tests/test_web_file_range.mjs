import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const web = new URL('../web/meeting-v2/', import.meta.url);
const html = readFileSync(new URL('index.html', web), 'utf8');
const script = readFileSync(new URL('app.js', web), 'utf8');
const audioScript = readFileSync(new URL('turn-audio.js', web), 'utf8');

async function transcribe({start = '', end = '', follow = false, duration = 4,
                           source = 'file', mediaDevices, secure = true, filename = 'source.wav',
                           service = {}, packetSeconds, ackSeconds, plan = '', ackPlan} = {}) {
  const fields = new Map();
  for (const [, id] of html.matchAll(/\bid="([^"]+)"/g)) {
    fields.set(id, Object.assign(new EventTarget(), {
      value: '', files: [], classList: {toggle() {}}, replaceChildren() {}, focus() {},
      options: [], append(option) { this.options.push(option); },
    }));
  }
  const field = id => fields.get(id);
  for (const id of ['windowSeconds', 'discardSeconds']) {
    Object.defineProperty(field(id), 'valueAsNumber', {get() { return Number(this.value); }});
  }
  field('file').files = [{name: filename}];
  field('fileStart').value = start;
  field('fileEnd').value = end;
  field('packetPlan').value = plan;
  field('playback').checked = follow;
  const player = field('player');
  const playbackStarts = [];
  let position = 0;
  Object.assign(player, {
    readyState: 4, duration, pause() {},
    async play() {
      playbackStarts.push(position);
      position = duration;
      player.dispatchEvent(new Event('timeupdate'));
    },
  });
  Object.defineProperty(player, 'currentTime', {
    get: () => position,
    set(value) {
      position = value;
      queueMicrotask(() => player.dispatchEvent(new Event('seeked')));
    },
  });
  const sent = [], journal = [];
  let uploads = 0;
  let heard, limit, from, chunk, packetPlan, turn = 0;
  class Socket {
    constructor() { queueMicrotask(() => this.onopen()); }
    send(packet) {
      const msg = JSON.parse(packet);
      sent.push(msg);
      let row;
      if (msg.type === 'start') {
        chunk = ackSeconds ?? ((msg.chunk_ms ?? 1000) / 1000);
        packetPlan = ackPlan ?? msg.packet_plan_ms;
        heard = from = msg.file_start_seconds ?? 0;
        limit = msg.file_end_seconds ?? duration;
        row = heard < 0 || limit > duration || heard >= limit
          ? {type: 'error', error: 'Invalid file bounds'}
          : {type: 'ready', protocol: 'fourth', ...service, chunk_seconds: chunk, packet_plan_ms: packetPlan,
             file_start_seconds: heard, file_end_seconds: limit};
      } else if (msg.type === 'file_next' && sent.length < 10) {
        const old = heard;
        heard = Math.min(heard + (packetPlan?.[turn] ?? chunk * 1000) / 1000, msg.release_seconds, limit);
        const pcm = Buffer.alloc(Math.round((heard - old) * 16000) * 2, ++turn);
        row = {type: 'result', turn, event: 'audio', action: 'WAIT',
          start_seconds: old - from, end_seconds: heard - from, source_end_seconds: heard,
          audio_pcm16_b64: pcm.toString('base64'),
          generation_seconds: 0, file_complete: heard === limit};
      } else if (msg.type === 'end') {
        row = {type: 'file_end_empty'};
      } else {
        throw Error('Unexpected request ' + packet);
      }
      queueMicrotask(() => this.onmessage({data: JSON.stringify(row)}));
    }
    close() {}
  }
  const context = vm.createContext({
    document: {getElementById: field, querySelectorAll: () => [], querySelector: () => ({value: source}),
      createElement: () => ({})},
    window: {isSecureContext: secure}, navigator: {mediaDevices},
    location: {protocol: 'http:', host: 'localhost'},
    MeetingTurnLog: class { start() { this.currentId = 'test-session'; } append(row) { journal.push(row); } },
    WebSocket: Socket, setTimeout, clearTimeout, Blob, atob,
    fetch: async path => {
      if (path === '/health') return {ok: true, json: async () => ({ready: true, protocol: 'fourth', chunk_seconds: 1, file_input: true, ...service})};
      uploads++;
      return {ok: true, json: async () => ({media_id: 'upload', duration_seconds: duration, sample_rate: 16000, samples: duration * 16000})};
    },
  });
  vm.runInContext(audioScript, context);
  vm.runInContext(script, context);
  await new Promise(setImmediate);
  if (packetSeconds !== undefined) {
    field('packetSeconds').value = String(packetSeconds);
    field('packetSeconds').onchange?.();
  }
  await field('start').onclick();
  return {sent, playbackStarts, uploads, journal, field, status: field('status').textContent,
    audio: vm.runInContext('turnAudio', context)};
}

test('file review pairs the response PCM with its own turn and excludes PCM from the event journal', async () => {
  const {sent, journal, audio, field} = await transcribe({start: '1', end: '2.125', service: {decode_policy: 'single_pass'}});
  assert.match(field('health').textContent, /纯模型 · 每 1 秒解码一次/);
  assert.equal(field('flush').hidden, true);
  assert.equal(field('packetPlanSettings').hidden, true);
  assert.equal(field('packetSettings').hidden, true);
  assert.ok(!('chunk_ms' in sent[0]));
  assert.equal(sent[0].include_turn_audio, true);
  assert.ok(journal.every(row => !('audio_pcm16_b64' in row)));
  const wav = await audio.wav('test-session', 2, {previous: true});
  const bytes = Buffer.from(await wav.arrayBuffer()).subarray(44);
  assert.deepEqual(bytes, Buffer.concat([Buffer.alloc(32000, 1), Buffer.alloc(4000, 2)]));
});

test('single-pass file transcription refuses a stale chunk length before sending audio', async () => {
  const {sent, status} = await transcribe({service: {decode_policy: 'single_pass'}, ackSeconds: 3});
  assert.match(status, /分包时长/);
  assert.ok(!sent.some(row => row.type === 'file_next'));
});

const pure = {decode_policy: 'single_pass', chunk_seconds: 1, min_chunk_ms: 1000, max_chunk_ms: 8000,
  context_policy: 'window', window_seconds: 60, discard_seconds: 50, max_window_seconds: 120,
  diagnostic_logging: true, token_logprobs: 3, save_audio: false};

test('pure model packet sizes follow the advertised range and release a short file tail', async () => {
  for (const follow of [false, true]) {
    const {sent, status, field, journal, audio} = await transcribe({
      service: pure, start: '0.5', end: '7.75', duration: 8, packetSeconds: 3,
      plan: '2,1', follow, filename: 'C:\\fakepath\\sample.wav'});
    assert.equal(status, '转录结束');
    assert.equal(field('fixedStep').hidden, true);
    assert.equal(field('packetSettings').hidden, false);
    assert.equal(field('packetPlanSettings').hidden, true);
    assert.equal(field('flush').hidden, true);
    assert.equal(field('windowSeconds').min, '3');
    assert.equal(field('queued').textContent, '0.0 s');
    assert.match(field('health').textContent, /纯模型 · 每 3 秒解码一次/);
    assert.match(field('diagnosticPolicy').textContent, /保存诊断日志和文件名.*不保存音频.*top-3/);
    assert.deepEqual(field('packetSeconds').options.map(o => o.value), ['1','2','3','4','5','6','7','8']);
    assert.equal(sent[0].chunk_ms, 3000);
    assert.equal(sent[0].source_file, 'sample.wav');
    assert.equal(sent[0].packet_plan_ms, undefined);
    assert.deepEqual(journal.filter(r => r.type === 'result').map(r => r.source_end_seconds), [3.5, 6.5, 7.75]);
    assert.equal((await audio.wav('test-session', 3)).size, 44 + 40000);
    assert.equal(sent.at(-1).type, 'end');
  }
});

test('pure model defaults respect fractional limits, logging preferences and server errors', async () => {
  const service = {...pure, chunk_seconds: 1.25, max_chunk_ms: 3500,
    diagnostic_logging: false, token_logprobs: 0};
  const {field, sent} = await transcribe({service});
  assert.deepEqual(field('packetSeconds').options.map(o => o.value), ['1','1.25','2','3','3.5']);
  assert.equal(sent[0].chunk_ms, 1250);
  assert.equal(sent[0].source_file, undefined);
  assert.match(field('diagnosticPolicy').textContent, /已关闭.*未请求 logprob/);
  const failed = await transcribe({service: {...pure, log_error: '磁盘已满'}});
  assert.equal(failed.status, '转录结束');
  assert.equal(failed.field('diagnosticError').hidden, false);
  assert.match(failed.field('diagnosticError').textContent, /磁盘已满/);
});

test('pure model rejects unavailable sizes or undersized windows before upload and stale ACK before file_next', async () => {
  for (const packetSeconds of [0, 9, 'bad', 5]) {
    const run = await transcribe({service: {...pure, window_seconds: 4, discard_seconds: 3}, packetSeconds});
    assert.equal(run.uploads, 0);
    assert.equal(run.sent.length, 0);
    assert.match(run.status, packetSeconds === 5 ? /窗口/ : /每包/);
  }
  const rejected = await transcribe({service: pure, packetSeconds: 8, ackSeconds: 1});
  assert.equal(rejected.sent.length, 1);
  assert.match(rejected.status, /未确认/);
});

const service = {decode_policy: 'http', chunk_seconds: 1.5, max_packet_seconds: 5,
  context_policy: 'window', window_seconds: 45, discard_seconds: 35, max_window_seconds: 60,
  speaker_delay_enabled: true, gap_recovery: true, recovery_wait_seconds: 5,
  repetition_turns: 3, repeat_early_stop_count: 10};

test('HTTP mode keeps configured defaults and applies the selected packet size to the file and its tail', async () => {
  const first = await transcribe({service});
  assert.equal(first.field('packetSettings').hidden, false);
  assert.deepEqual(first.field('packetSeconds').options.map(o => o.value), ['1', '1.5', '2', '3', '4', '5']);
  assert.equal(first.sent[0].chunk_ms, 1500);
  assert.equal(first.sent[0].source_file, undefined);
  assert.ok(!('packet_plan_ms' in first.sent[0]));
  assert.match(first.field('httpPolicy').textContent, /5 秒.*3 .*10 /);
  const {sent, status, audio} = await transcribe({service, packetSeconds: 3, duration: 6.25});
  assert.equal(status, '转录结束');
  assert.equal(sent[0].window_seconds, 45);
  assert.equal(sent[0].discard_seconds, 35);
  assert.equal(sent[0].chunk_ms, 3000);
  assert.deepEqual(sent.filter(r => r.type === 'file_next').map(r => r.release_seconds), [3, 6, 6.25]);
  assert.equal((await audio.wav('test-session', 3)).size, 44 + 8000);
});

test('HTTP file packet plan follows the selected range, then reverts to the fixed packet length', async () => {
  for (const follow of [true, false]) {
    const run = await transcribe({service:{...service, max_packet_seconds:8}, packetSeconds:2,
      plan:' 3，2, 6 1.125 ', start:'0.5', duration:15, follow});
    assert.equal(run.status, '转录结束');
    assert.deepEqual(run.sent[0].packet_plan_ms, [3000,2000,6000,1125]);
    const ends = [3.5,5.5,11.5,12.625,14.625,15];
    assert.deepEqual(run.journal.filter(r => r.event === 'audio').map(r => r.source_end_seconds), ends);
    if (!follow) assert.deepEqual(run.sent.filter(r => r.type === 'file_next').map(r => r.release_seconds), ends);
  }
});

test('HTTP rejects a bad file packet plan before upload and verifies the accepted plan', async () => {
  for (const plan of ['foo', '6', '1.0005', '0.2', '3,4.5', '1 '.repeat(513)]) {
    const run = await transcribe({service:{...service, window_seconds:4, discard_seconds:3}, plan});
    assert.equal(run.uploads, 0, plan);
    assert.equal(run.sent.length, 0, plan);
    assert.match(run.status, /包/);
  }
  const run = await transcribe({service, plan:'3,2', ackPlan:[3000,1000]});
  assert.equal(run.sent.length, 1);
  assert.match(run.status, /未确认文件分包/);
});

test('HTTP mode blocks invalid packet sizes and checks the server confirmation', async () => {
  for (const packetSeconds of [0, 6, 'bad']) {
    const run = await transcribe({service, packetSeconds});
    assert.equal(run.uploads, 0);
    assert.equal(run.sent.length, 0);
  }
  const rejected = await transcribe({service, packetSeconds: 5, ackSeconds: 1});
  assert.equal(rejected.sent.length, 1);
  assert.match(rejected.status, /未确认/);
});

test('file range and whole-file default use the source clock in continuous mode', async () => {
  for (const [fields, releases, bounds] of [
    [{}, [1, 2, 3, 4], {}],
    [{start: '1.375'}, [2.375, 3.375, 4], {file_start_seconds: 1.375}],
    [{end: '00:02.25'}, [1, 2, 2.25], {file_end_seconds: 2.25}],
    [{start: '0:00:01.375', end: '0:03.5'}, [2.375, 3.375, 3.5], {file_start_seconds: 1.375, file_end_seconds: 3.5}],
  ]) {
    const {sent, status} = await transcribe(fields);
    assert.equal(sent.at(-1)?.type, 'end', status);
    const {file_start_seconds, file_end_seconds} = sent[0];
    assert.equal(file_start_seconds, bounds.file_start_seconds);
    assert.equal(file_end_seconds, bounds.file_end_seconds);
    assert.deepEqual(sent.filter(row => row.type === 'file_next').map(row => row.release_seconds), releases);
  }
});

test('following the player seeks to the start and caps releases at the selected end', async () => {
  const {sent, playbackStarts, status} = await transcribe({start: '1.25', end: '2.75', follow: true});
  assert.deepEqual(playbackStarts, [1.25], status);
  assert.equal(sent.at(-1)?.type, 'end', status);
  const releases = sent.filter(row => row.type === 'file_next').map(row => row.release_seconds);
  assert.ok(releases.every(value => value >= 1.25 && value <= 2.75));
  assert.equal(releases.at(-1), 2.75);
});

test('invalid or reversed ranges never begin decoding', async () => {
  for (const bounds of [{start: '2', end: '1'}, {start: 'n/a'}, {end: '8'}]) {
    const {sent, status, uploads} = await transcribe(bounds);
    if (bounds.start !== undefined) assert.equal(uploads, 0, status);
    assert.ok(sent.every(row => row.type === 'start'), status);
    assert.ok(status && status !== '转录结束');
  }
});

test('system capture requests shared audio and releases a video-only selection', async () => {
  let stopped = false, requested;
  const video = {stop() { stopped = true; }};
  const mediaDevices = {async getDisplayMedia(options) {
    requested = {...options};
    return {getAudioTracks: () => [], getTracks: () => [video]};
  }};
  const run = await transcribe({source: 'system', mediaDevices});
  assert.deepEqual(requested, {video: true, audio: true, systemAudio: 'include'});
  assert.match(run.status, /共享音频/);
  assert.equal(stopped, true);
  assert.equal(run.sent.length, 0);
});

test('system capture explains an insecure origin and a missing browser API', async () => {
  assert.match((await transcribe({source: 'system', secure: false})).status, /HTTPS/);
  assert.match((await transcribe({source: 'system', mediaDevices: {}})).status, /桌面浏览器/);
});
