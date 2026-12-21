'use strict';

// Keep the displayed range independent from the append-only event history.
const LOG_PAGE_SIZE = 50;

function logHistory(protocol = 'fourth') {
  return {protocol, all: [], model: [], WAIT: [], DIRECT: [], gaps: [], interventions: [],
    waitRun: 0, waitSeconds: 0, lastDirect: null, error: null};
}

function indexLogRow(history, row) {
  history.all.push(row);
  if (row.type === 'ready' && row.protocol) {
    history.protocol = row.protocol;
    history.ready = row;
  }
  if (row.log_error) history.logError = row.log_error;
  if (row.type === 'error') history.error = row;
  if (row.type !== 'result') return;
  history.model.push(row);
  const marked = typeof row.src !== 'string' &&
    (row.diagnostics?.flags?.length || row.diagnostics?.speaker_changes || row.protocol_error || row.log_error);
  if (row.speaker_delivery || row.recovery || row.repetition || row.output_guard
      || row.truncation || row.reply_normalization || row.model_calls?.length > 1 || marked) {
    history.interventions.push(row);
  }
  // EOS is a text-only model call. Keep it in the journal, outside the audio-turn totals.
  if (history.ready?.decode_policy === 'single_pass' && row.event === 'end_of_audio') {
    history.eos = row;
    if (row.truncation?.status === 'gap') history.gaps.push(row);
    return;
  }
  if (row.truncation?.status === 'gap') {
    history.gaps.push(row);
    history.waitRun = 0;
    history.waitSeconds = 0;
  } else if (row.action === 'WAIT' || row.action === 'DIRECT') {
    history[row.action].push(row);
    if (row.action === 'DIRECT') {
      history.lastDirect = row;
      history.waitRun = 0;
      history.waitSeconds = 0;
    } else if (row.event === 'audio' && (row.recovery?.recount_from_turn
        || (row.primary_model_wait === false && row.recovery?.phase !== 'sliding'))) {
      history.waitRun = 0;
      history.waitSeconds = 0;
    } else if (row.event === 'audio') {
      history.waitRun++;
      history.waitSeconds += row.end_seconds - row.start_seconds;
    }
  }
  if (row.event === 'audio' && Number.isInteger(row.diagnostics?.wait_streak) && Number.isFinite(row.diagnostics.wait_seconds)) {
    history.waitRun = row.diagnostics.wait_streak;
    history.waitSeconds = row.diagnostics.wait_seconds;
  }
}

function gapMessage(row) {
  const gap = row.truncation;
  const file = Number.isFinite(gap.source_start_seconds) && Number.isFinite(gap.source_end_seconds);
  const start = file ? gap.source_start_seconds : gap.start_seconds;
  const end = file ? gap.source_end_seconds : gap.end_seconds;
  const where = file ? '原文件 ' : '';
  if (row.event === 'end_of_audio' && start === end) return where + end.toFixed(3) + ' 秒，结束轮解码未完成';
  return where + start.toFixed(3) + '–' + end.toFixed(3) + ' 秒，转录待核对';
}

function logHeading(row) {
  if (row.type !== 'result') return row.type;
  const fields = [row.event === 'flush' ? '第 ' + row.turn + ' 轮后 · 手动收尾' : '第 ' + row.turn + ' 轮'];
  const audioLabel = row.event === 'audio' ? '本轮新增音频 · ' : '';
  if (Number.isFinite(row.source_start_seconds) && Number.isFinite(row.source_end_seconds)) {
    fields.push(audioLabel + '原文件 ' + row.source_start_seconds.toFixed(3) + '–' + row.source_end_seconds.toFixed(3) + ' s');
  } else if (Number.isFinite(row.start_seconds) && Number.isFinite(row.end_seconds)) {
    fields.push(audioLabel + '会话 ' + row.start_seconds.toFixed(3) + '–' + row.end_seconds.toFixed(3) + ' s');
  }
  if (row.event === 'end_of_audio') fields.push('音频结束');
  if (row.speaker_delivery?.previous) fields.push('换人 · ' + row.speaker_delivery.previous);
  if (row.repetition) fields.push(row.repetition.retry_attempted ? '跨轮重复重试' : '跨轮重复拦截');
  if (row.output_guard) fields.push(row.output_guard.reason === 'generation_loop'
    ? '单轮重复拦截' : '短句拦截');
  if (row.recovery) {
    const status = {accepted: typeof row.src === 'string' ? '已采纳' : '已提交', wait: '继续等待',
      rejected: '未采纳', truncated: '达到输出上限', error: '解码异常', skipped_identical: '输入相同，跳过重试'};
    const recovery = row.recovery;
    const label = recovery.mode === 'inline' ? '单路恢复' : recovery.phase === 'sliding' ? '滑窗前移' : '连续 WAIT 复核';
    fields.push(`${label} · 第 ${recovery.start_turn}–${recovery.end_turn} 轮 · ${status[recovery.status] || recovery.status}`);
  }
  const vad = row.silence_gate?.decision;
  if (vad === 'skip' || vad === 'end_quiet') fields.push('静音跳过解码');
  if (vad === 'tail') fields.push('停顿首轮，允许提交句尾');
  if (vad === 'uncertain') fields.push('人声不确定，已送模型');
  if (vad === 'bypass_error') fields.push('静音检测异常，本场继续用主模型');
  if (row.truncation?.status === 'gap') fields.push(gapMessage(row));
  if (row.truncation?.status === 'recovered') fields.push('生成达到长度上限，重试已完成');
  if (row.end_reason === 'gap_already_reported') fields.push('已关闭，缺口见上一条记录');
  if (row.evicted_this_turn) fields.push('本轮裁剪');
  if (row.event === 'audio' && row.diagnostics?.wait_streak > 1) fields.push('连续 WAIT ' + row.diagnostics.wait_streak + ' 轮');
  if (row.diagnostics?.flags?.length) fields.push(...row.diagnostics.flags);
  if (row.log_error) fields.push('服务端日志异常');
  if (typeof row.src === 'string' && Number.isFinite(row.service_seconds)) {
    fields.push('处理 ' + row.service_seconds.toFixed(2) + ' s');
  } else if (Number.isFinite(row.generation_seconds)) fields.push('模型 ' + row.generation_seconds.toFixed(2) + ' s');
  return fields.join(' · ');
}

// Use the same sequence of calls, decisions and src in the browser and the TXT journal.
function httpLines(row) {
  const lines = [];
  const calls = row.model_calls || [];
  for (const call of calls) {
    const span = call['本次待识别音频_s'];
    const range = span?.length === 2 ? ' ' + span.join('–') + ' s' : '';
    lines.push([call['方式'] + range, call['异常'] || call['模型原始输出'] || '（空）']);
  }
  if (!calls.length && row.action) lines.push(['模型输出', row.text || row.action]);
  if (row.error) lines.push(['处理失败', row.error, 'error']);
  const delivery = row.speaker_delivery;
  if (delivery?.reason) lines.push(['换人处理', delivery.reason]);
  if (row.history_write && row.history_write['回复'] !== calls.at(-1)?.['模型原始输出']) {
    lines.push(['写入历史', row.history_write['回复']]);
  }
  lines.push(['HTTP src', row.src || '（空）', 'log-src']);
  if (delivery?.pending_text) {
    lines.push(['换人暂存', delivery.pending_text, 'log-pending']);
    if (delivery.next) lines.push(['下一包', delivery.next]);
  }
  return lines;
}

function turnAudioControls(review, sessionId, turn) {
  const group = document.createElement('div');
  group.className = 'turn-audio-controls';
  if (!review?.available(sessionId, turn)) {
    group.textContent = '此轮音频未保留';
    return group;
  }
  function addButton(label, action, disabled = false) {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = label;
    button.setAttribute('aria-label', '第 ' + turn + ' 轮：' + label);
    button.disabled = disabled;
    button.onclick = action;
    group.append(button);
  }
  addButton('▶ 本轮', () => review.play(sessionId, turn, false));
  addButton('▶ 前一轮 + 本轮', () => review.play(sessionId, turn, true), !review.availablePair(sessionId, turn));
  addButton('下载本轮 WAV', () => review.download(sessionId, turn));
  return group;
}

function logElement(tag, text, className) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (text != null) element.textContent = text;
  return element;
}

// Keep the table and pretty-printed event out of the live path, including during pagination.
function logDisclosure(title, content) {
  const details = logElement('details');
  details.append(logElement('summary', title));
  details.ontoggle = () => {
    if (details.open && details.childElementCount === 1) details.append(content());
  };
  return details;
}

function tokenTable(tokens) {
  const box = logElement('div', null, 'token-list');
  const table = logElement('table');
  const scores = tokens.some(token => Number.isFinite(token.logprob) || token.rank != null);
  const candidates = tokens.some(token => token.top?.length);
  const header = logElement('tr');
  const columns = ['序号', 'ID', '文本', ...(scores ? ['logprob', '排名'] : []),
    ...(candidates ? ['候选 · ID / 文本 / logprob'] : [])];
  for (const name of columns) header.append(logElement('th', name));
  table.append(header);
  const score = n => Number.isFinite(n) ? Number(n.toPrecision(5)) : '—';
  for (const [i, token] of tokens.entries()) {
    const line = logElement('tr');
    // Quote whitespace and control characters, and never parse generated text as markup.
    line.append(logElement('td', i + 1), logElement('td', token.id), logElement('td', JSON.stringify(token.text)));
    if (scores) line.append(logElement('td', score(token.logprob)), logElement('td', token.rank ?? '—'));
    if (candidates) line.append(logElement('td', token.top?.map(
      top => top.id + '  ' + JSON.stringify(top.text) + '  ' + score(top.logprob)).join('\n') || '—'));
    table.append(line);
  }
  box.append(table);
  return box;
}

function turnDiagnostics(row) {
  const d = row.diagnostics;
  const panel = logElement('div', null, 'turn-diagnostics');
  function line(label, ...parts) {
    const value = parts.filter(part => part != null && part !== '').join(' · ');
    if (!value) return;
    const div = logElement('div');
    div.append(logElement('span', label, 'log-output-label'), logElement('span', value));
    panel.append(div);
  }
  const span = (start, end) => Number.isFinite(start) && Number.isFinite(end)
    ? start.toFixed(3) + '–' + end.toFixed(3) + ' s' : null;
  line('原始输出', JSON.stringify(d.raw_text ?? row.text));
  if (d.raw_text != null && d.raw_text !== row.text) line('协议文本', JSON.stringify(row.text));
  line('截断候选（未提交）', JSON.stringify(row.truncation?.candidate_text));
  line('输出格式异常', row.protocol_error);
  line('处理失败', row.error);
  line('日志异常', row.log_error);
  line('动作', row.action, row.event === 'audio' && d.wait_streak > 0 ? '连续 WAIT ' + d.wait_streak + ' 轮 / ' + d.wait_seconds + ' s' : null,
    d.speaker_changes > 0 ? '换人 ' + d.speaker_changes + ' 次' : null);
  if (d.repeated_tail) line('末尾重复', JSON.stringify(d.repeated_tail.text) + ' × ' + d.repeated_tail.count);
  const historyTurns = d.history_turn_ids?.length ? d.history_turn_ids.join('、')
    : d.history_first_turn != null ? d.history_first_turn + '–' + d.history_last_turn : null;
  line('推理前历史', span(d.history_start_seconds, d.history_end_seconds),
    d.history_turns != null ? d.history_turns + ' 轮' : null,
    historyTurns ? '第 ' + historyTurns + ' 轮' : null);
  if (d.recent_history?.length) {
    line('最近历史', d.recent_history.map(item => '第 ' + item.turn + ' 轮  ' + JSON.stringify(item.text)).join('\n'));
  }
  line('本轮模型音频', Number.isFinite(d.model_audio_seconds) ? d.model_audio_seconds.toFixed(3) + ' s' : null, d.audio_file);
  line('本轮后窗口', span(row.window_start_seconds, row.end_seconds));
  const prompt = d.prompt_tokens ?? row.prompt_tokens;
  const cached = d.num_cached_tokens ?? row.num_cached_tokens;
  const ratio = Number.isFinite(d.cache_hit_ratio) && d.cache_hit_ratio >= 0
    ? '（' + (100 * d.cache_hit_ratio).toFixed(1) + '%）' : '';
  line('Token 用量', Number.isInteger(prompt) && prompt >= 0 ? '输入 ' + prompt : null,
    Number.isInteger(cached) && cached >= 0 ? 'KV 命中 ' + cached + ratio : null,
    d.generated_tokens != null ? '生成 ' + d.generated_tokens : null);
  line('累计 logprob', d.cumulative_logprob);
  line('生成结束', d.finish_reason, d.stop_reason != null ? 'stop_reason ' + JSON.stringify(d.stop_reason) : null);
  line('用时', Number.isFinite(row.queue_wait_seconds) ? '排队 ' + row.queue_wait_seconds.toFixed(3) + ' s' : null,
    Number.isFinite(row.generation_seconds) ? '生成 ' + row.generation_seconds.toFixed(3) + ' s' : null,
    Number.isFinite(row.service_seconds) ? '服务端共 ' + row.service_seconds.toFixed(3) + ' s' : null);
  if (d.timings_ms) line('引擎耗时（ms）', ...Object.entries(d.timings_ms).map(([key, value]) => key + ' ' + value));
  if (d.tokens?.length) panel.append(logDisclosure('逐 token 明细（' + d.tokens.length + '）', () => tokenTable(d.tokens)));
  else line('逐 token 明细', '本轮未返回');
  panel.append(logDisclosure('完整事件 JSON', () => logElement('pre', JSON.stringify(row, null, 2))));
  return panel;
}

function logEntry(row, review, sessionId) {
  const entry = document.createElement('div');
  entry.className = 'log-entry';
  entry.dataset.action = row.action || '';
  const details = document.createElement('details');
  const summary = document.createElement('summary');
  const heading = document.createElement('span');
  heading.className = 'log-meta';
  heading.textContent = logHeading(row);
  const output = document.createElement('span');
  output.className = 'log-output';
  if (row.type === 'result' && typeof row.src === 'string') {
    for (const [label, text, style] of httpLines(row)) {
      const line = document.createElement('span');
      line.className = 'log-line ' + (style || '');
      const name = document.createElement('span');
      name.className = 'log-output-label';
      name.textContent = label;
      line.append(name, document.createTextNode(text));
      output.append(line);
    }
  } else if (row.type === 'result' && row.protocol_error) {
    output.textContent = '模型输出格式异常 · ' + JSON.stringify(row.text);
  } else if (row.type === 'result' && row.event === 'audio') {
    output.classList.add('log-commit');
    const label = document.createElement('span');
    label.className = 'log-output-label';
    label.textContent = '本轮提交文字 · ' + (row.action || '缺口');
    output.append(label);
    if (row.action === 'DIRECT') {
      for (const part of row.transcript_parts || [{text: row.display_text ?? row.text}]) {
        if (part.speaker_change) {
          const change = document.createElement('span');
          change.className = 'log-speaker-change';
          change.textContent = '换人';
          output.append(change);
        }
        output.append(document.createTextNode(part.text));
      }
    }
  } else {
    output.textContent = row.text ?? row.error ?? row.op ?? row.action ?? '';
  }
  summary.append(heading, output);
  details.append(summary);
  details.ontoggle = () => {
    if (details.open && details.childElementCount === 1) {
      details.append(row.diagnostics && typeof row.src !== 'string' ?
        turnDiagnostics(row) : logElement('pre', JSON.stringify(row, null, 2)));
    }
  };
  entry.append(details);
  if (row.type === 'result' && row.event === 'audio') entry.append(turnAudioControls(review, sessionId, row.turn));
  return entry;
}

class MeetingTurnLog {
  constructor(get, download, review = null) {
    this.get = get;
    this.download = download;
    this.review = review;
    this.protocol = 'fourth';
    this.current = logHistory(this.protocol);
    this.view = this.current;
    this.currentId = null;
    this.selectedId = null;
    this.offset = 0;
    this.rendered = 0;
    this.filter = 'model';
    this.sessions = new Map();
    this.unsaved = new Map();
    this.loading = false;
    this.archive = new MeetingLogArchive({onError: () => this.warnStorage()});
    const follow = get('logFollow');
    follow.onchange = () => {
      if (follow.checked) this.showLatest();
    };
    get('logFilter').onchange = () => {
      this.filter = get('logFilter').value;
      this.offset = follow.checked ? Math.max(0, this.visible().length - LOG_PAGE_SIZE) : 0;
      this.draw(follow.checked);
    };
    get('logSession').onchange = () => this.select(get('logSession').value);
    get('logFirst').onclick = () => this.go(0);
    get('logPrev').onclick = () => this.go(this.offset - LOG_PAGE_SIZE);
    get('logNext').onclick = () => this.go(this.offset + LOG_PAGE_SIZE);
    get('logLatest').onclick = () => {
      follow.checked = false;
      this.showLatest();
    };
    const box = get('events');
    box.onclick = event => {
      if (event.target.closest('summary, button')) follow.checked = false;
    };
    box.onscroll = () => {
      if (follow.checked && box.scrollTop + box.clientHeight < box.scrollHeight - 4) follow.checked = false;
    };
    get('logPanel').ontoggle = () => { if (get('logPanel').open) this.draw(follow.checked); };
    get('logTxt').onclick = () => this.export(false);
    get('logJsonl').onclick = () => this.export(true);
    this.draw(false);
    this.restore();
  }

  warnStorage() {
    const warning = this.get('logWarning');
    warning.hidden = false;
    warning.textContent = '浏览器未能完整读写本地日志。请在关闭或刷新页面前下载当前会议的完整 JSONL。';
  }

  async restore() {
    try {
      for (const session of await this.archive.list()) this.sessions.set(session.id, session);
      this.updateSessions();
      if (!this.selectedId && this.sessions.size) await this.select(this.get('logSession').value);
    } catch { this.warnStorage(); }
  }

  updateSessions() {
    const menu = this.get('logSession');
    const names = {file: '音视频文件', microphone: '麦克风', system: '电脑声音'};
    menu.replaceChildren();
    const sessions = [...this.sessions.values()].sort((a, b) => b.startedAt.localeCompare(a.startedAt));
    for (const session of sessions) {
      const option = document.createElement('option');
      option.value = session.id;
      option.textContent = new Date(session.startedAt).toLocaleString('zh-CN', {hour12: false})
        + ' · ' + (session.sourceName || names[session.sourceKind] || session.sourceKind)
        + (session.id === this.currentId ? '（本次）' : '');
      menu.append(option);
    }
    menu.disabled = !sessions.length;
    if (this.selectedId) menu.value = this.selectedId;
  }

  start(sourceKind, sourceName = '') {
    const previous = this.currentId;
    if (previous) {
      this.unsaved.set(previous, this.current);
      this.archive.flush(previous).then(() => this.unsaved.delete(previous), () => this.warnStorage());
    }
    this.currentId = this.archive.start(sourceKind, sourceName);
    this.current = logHistory(this.protocol);
    this.sessions.set(this.currentId, {id: this.currentId, startedAt: new Date().toISOString(), sourceKind, sourceName});
    this.selectedId = this.currentId;
    this.updateSessions();
    this.select(this.currentId);
  }

  async select(id) {
    this.review?.stop();
    this.selectedId = id;
    this.offset = 0;
    this.get('logFollow').checked = false;
    this.view = id === this.currentId ? this.current : this.unsaved.get(id);
    this.loading = !this.view;
    if (!this.view) this.view = logHistory();
    this.draw(false);
    if (!this.loading) return;
    const history = this.view;
    try {
      const records = await this.archive.read(id);
      if (this.view !== history) return;
      for (const row of records) indexLogRow(history, row);
    } catch { if (this.view === history) this.warnStorage(); }
    if (this.view === history) {
      this.loading = false;
      this.draw(false);
    }
  }

  append(row) {
    // Transcript corrections can mutate segment objects after the frame is received.
    const original = JSON.parse(JSON.stringify(row));
    const ready = row.type === 'ready' ? row : this.current.ready;
    if (ready?.decode_policy === 'single_pass') {
      original.client_received_at = new Date().toISOString();
      if (ready.session_id) original.session_id ??= ready.session_id;
    }
    indexLogRow(this.current, original);
    if (this.currentId) this.archive.append(this.currentId, original);
    if (this.view !== this.current) return;
    if (row.type === 'ready' || row.log_error) this.showSession();
    if (row.type === 'ready' && (row.decode_policy === 'http' || row.session_id)) this.get('logFollow').checked = true;
    const entries = this.visible();
    if (entries[entries.length - 1] !== original) {
      if (this.current.all.length === 1 || (this.get('logPanel').open && (row.type === 'result' || row.type === 'error'))) this.controls();
      return;
    }
    const follow = this.get('logFollow').checked;
    const next = follow ? Math.max(0, entries.length - LOG_PAGE_SIZE) : this.offset;
    if (!this.get('logPanel').open) { this.offset = next; return; }
    const box = this.get('events');
    if (next === this.offset + 1 && box.firstElementChild) {
      box.firstElementChild.remove();
      this.rendered--;
    }
    this.offset = next;
    if (this.rendered < Math.min(LOG_PAGE_SIZE, entries.length - next)) {
      box.append(logEntry(original, this.review, this.selectedId));
      this.rendered++;
      if (follow) box.scrollTop = box.scrollHeight;
    }
    this.controls();
  }

  visible() { return this.view[this.filter]; }

  showLatest() {
    this.offset = Math.max(0, this.visible().length - LOG_PAGE_SIZE);
    this.draw(true);
  }

  go(offset) {
    this.get('logFollow').checked = false;
    this.offset = Math.max(0, Math.min(offset, Math.max(0, this.visible().length - 1)));
    this.draw(false);
  }

  showSession() {
    const g = this.get;
    if (!g('logTrace')) return;
    const {ready, logError} = this.view;
    const pure = ready?.decode_policy === 'single_pass';
    const trace = ready?.system_prompt || (pure && (ready.session_id || ready.log_path || logError));
    g('waitFilter').textContent = pure ? '仅音频轮 WAIT' : '仅 WAIT';
    g('logStorage').textContent = pure
      ? '浏览器保存本地事件日志，回听音频仅在当前页面保留。服务端是否另存日志和音频以会话设置为准。'
      : '日志保存在当前浏览器。点开一条记录可查看完整字段。';
    g('markedFilter').textContent = pure && trace ? '仅诊断标记、换人与异常' : '仅换人、复核和拦截';
    g('logPrompt').hidden = !ready?.system_prompt;
    g('logPromptText').textContent = ready?.system_prompt || '';
    g('logTrace').hidden = !trace;
    if (!trace) return;
    g('logSessionInfo').textContent = [
      ready.session_id && '会话 ' + ready.session_id,
      ready.chunk_seconds && '每包 ' + ready.chunk_seconds + ' s',
      ready.log_path ? '服务端日志 ' + ready.log_path : ready.diagnostic_logging === false && '未启用服务端日志',
      ready.log_path && (ready.save_audio ? '保存音频' : '不保存音频'),
      logError && '日志异常 ' + logError,
    ].filter(Boolean).join(' · ');
  }

  controls() {
    const n = this.visible().length;
    const last = Math.min(this.offset + LOG_PAGE_SIZE, n);
    const g = this.get;
    const commit = this.view.protocol === 'second' ? '正文' : 'DIRECT';
    const pure = this.view.ready?.decode_policy === 'single_pass';
    const eos = this.view.eos;
    g('logTitle').textContent = '逐轮日志 · WAIT / ' + commit;
    g('committedFilter').textContent = pure ? '仅音频轮 DIRECT' : commit === 'DIRECT' ? '仅 DIRECT' : '仅正文';
    g('logCounts').textContent = (pure ? '音频轮 ' : '') + 'WAIT ' + this.view.WAIT.length + ' · ' + commit + ' ' + this.view.DIRECT.length
      + (eos ? ' · 收尾 ' + (eos.action || '无动作') : '')
      + (this.view.gaps.length ? ' · 缺口 ' + this.view.gaps.length : '');
    const {lastDirect, waitRun, waitSeconds, error} = this.view;
    const details = [];
    if (lastDirect) {
      const segments = lastDirect.segments || [];
      const lastSpan = segments[segments.length - 1];
      const when = Number.isFinite(lastDirect.source_end_seconds) ? '原文件 ' + lastDirect.source_end_seconds.toFixed(2) + ' 秒'
        : Number.isFinite(lastDirect.end_seconds) ? lastDirect.end_seconds.toFixed(1) + ' 秒' : '第 ' + lastDirect.turn + ' 轮';
      details.push('最后一次' + (commit === 'DIRECT' ? ' DIRECT ' : '提交正文') + '在 ' + when
        + (lastSpan ? '（' + lastSpan.language + ' · ' + lastSpan.speaker + '）' : ''));
    }
    if (waitRun) details.push('连续 WAIT ' + waitRun + ' 个音频块' + (Number.isFinite(waitSeconds) ? ' / ' + waitSeconds.toFixed(1) + ' 秒' : ''));
    g('logProgress').textContent = details.join('；');
    g('logError').hidden = !error;
    if (error) {
      const position = Number.isFinite(error.source_heard_seconds) ? '，最后处理到原文件 ' + error.source_heard_seconds.toFixed(2) + ' 秒'
        : Number.isFinite(error.heard_seconds) ? '，最后处理到 ' + error.heard_seconds.toFixed(1) + ' 秒' : '';
      g('logError').textContent = '服务已报错' + position + '：' + error.error;
    }
    g('logRange').textContent = this.loading ? '正在读取会议日志…'
      : n ? '第 ' + (this.offset + 1) + '–' + last + ' 条，共 ' + n + ' 条' : '暂无记录';
    g('logFirst').disabled = g('logPrev').disabled = this.offset === 0;
    g('logNext').disabled = last >= n;
    g('logLatest').disabled = !n;
    g('logTxt').disabled = this.loading || !this.view.model.length;
    g('logJsonl').disabled = this.loading || !this.view.all.length;
  }

  draw(bottom) {
    this.showSession();
    const box = this.get('events');
    const entries = this.visible().slice(this.offset, this.offset + LOG_PAGE_SIZE);
    if (this.get('logPanel').open) {
      box.replaceChildren(...entries.map(row => logEntry(row, this.review, this.selectedId)));
      box.scrollTop = bottom ? box.scrollHeight : 0;
      this.rendered = entries.length;
    } else {
      this.rendered = 0;
    }
    this.controls();
  }

  export(jsonl) {
    if (this.loading) return;
    const rows = jsonl ? this.view.all : this.view.model;
    if (!rows.length) return;
    const lines = rows.map(row => {
      if (jsonl) return JSON.stringify(row);
      if (typeof row.src !== 'string') return logHeading(row) + '  ' + (row.text ?? row.action);
      return [logHeading(row), ...httpLines(row).map(([label, text]) => '  ' + label + '  ' + text)].join('\n');
    });
    const session = this.sessions.get(this.selectedId);
    const date = session.startedAt.slice(0, 19).replace(/:/g, '-');
    const source = (session.sourceName || session.sourceKind).replace(/[<>:"/\\|?*\x00-\x1f\x7f]/g, '_').slice(0, 64);
    const name = ['omnicommit', date + 'Z', source, session.id.slice(0, 8)].join('-')
      + (jsonl ? '-events.jsonl' : '-turns.txt');
    this.download(name, jsonl ? 'application/x-ndjson;charset=utf-8' : 'text/plain;charset=utf-8', lines.join('\n') + '\n');
  }
}
