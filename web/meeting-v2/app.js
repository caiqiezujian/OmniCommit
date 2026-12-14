const $ = id => document.getElementById(id);
const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const selected = () => document.querySelector("input[name=source]:checked").value;
const player = $("player");
let health, running, mediaURL;
let transcript = [];
let currentParagraph = null;
let gapCount = 0;
const turnAudio = new MeetingTurnAudio();
const reviewPlayer = $("turnReviewPlayer");
const reviewStatus = $("turnReviewStatus");
let reviewURL, reviewRequest = 0, mutedForReview = false;

function reviewMessage(text) {
  reviewStatus.textContent = text;
  reviewStatus.hidden = !text;
}

function restoreFileSound() {
  if (mutedForReview) player.muted = false;
  mutedForReview = false;
}

function stopReview() {
  reviewRequest++;
  if (reviewURL) {
    reviewPlayer.pause();
    reviewPlayer.removeAttribute("src");
    reviewPlayer.load();
    URL.revokeObjectURL(reviewURL);
    reviewURL = null;
  }
  reviewPlayer.hidden = true;
  restoreFileSound();
  reviewMessage("");
}

reviewPlayer.addEventListener("play", () => {
  if (running?.kind === "file" && !player.paused && !player.muted) {
    player.muted = true;
    mutedForReview = true;
  }
});
reviewPlayer.addEventListener("pause", restoreFileSound);
reviewPlayer.addEventListener("ended", restoreFileSound);

const review = {
  available: (id, turn) => turnAudio.has(id, turn),
  availablePair: (id, turn) => turnAudio.hasPair(id, turn),
  stop: stopReview,
  async play(id, turn, previous) {
    stopReview();
    const request = reviewRequest;
    try {
      const wav = await turnAudio.wav(id, turn, {previous});
      if (request !== reviewRequest) return;
      reviewURL = URL.createObjectURL(wav);
      reviewPlayer.src = reviewURL;
      reviewPlayer.hidden = false;
      const capture = running && running.kind !== "file" ? "（采音中，扬声器或共享的电脑声音可能被再次录入）" : "";
      reviewMessage((previous ? `第 ${turn - 1}、${turn} 轮` : `第 ${turn} 轮`) + capture);
      await reviewPlayer.play();
    } catch (error) {
      if (request === reviewRequest) {
        restoreFileSound();
        reviewMessage(reviewURL ? "请点击回听播放器的播放按钮。" : error.message);
      }
    }
  },
  async download(id, turn) {
    try {
      const wav = await turnAudio.wav(id, turn);
      download(`fourth-${id}-turn-${turn}.wav`, "audio/wav", wav);
    } catch (error) { reviewMessage(error.message); }
  }
};
const turnLog = new MeetingTurnLog($, download, review);

function status(message, error = false) {
  $("status").textContent = message;
  $("status").classList.toggle("error", error);
}

function refreshSource() {
  const file = selected() === "file";
  $("fileOptions").hidden = !file;
  $("captureHelp").hidden = file;
  player.hidden = !file || !$("file").files[0] || !$("playback").checked;
  if (!file) player.pause();
}
for (const radio of document.querySelectorAll("input[name=source]")) radio.onchange = refreshSource;
$("playback").onchange = refreshSource;
$("file").onchange = () => {
  if (mediaURL) URL.revokeObjectURL(mediaURL);
  const file = $("file").files[0];
  $("fileStart").value = $("fileEnd").value = "";
  mediaURL = file ? URL.createObjectURL(file) : null;
  if (mediaURL) player.src = mediaURL;
  else player.removeAttribute("src");
  refreshSource();
};

function download(name, type, value) {
  const url = URL.createObjectURL(new Blob([value], {type}));
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 3000);
}
$("saveText").onclick = () => download("fourth.txt", "text/plain;charset=utf-8", transcript.join(""));
$("saveLog").onclick = () => download("fourth.jsonl", "application/x-ndjson", turnLog.current.model.map(e => JSON.stringify(e) + "\n").join(""));

function showResult(result) {
  if (result.type !== "result") return;
  $("saveLog").disabled = false;
  // A DIRECT can be held for a speaker change. Even a WAIT or EOF can release it.
  const http = health?.decode_policy === "http" || "src" in result || "delivered_parts" in result;
  if (http) $("flush").disabled = !result.speaker_delivery?.pending_text || !!running?.stopping;
  if (result.truncation?.status === "gap") {
    const message = gapMessage(result);
    gapCount++;
    $("gapNotice").textContent = "本场有 " + gapCount + " 条转录缺口记录。最近一次：" + message + "。"
      + (result.error || "");
    $("gapNotice").hidden = false;
    if (!http) {
      if (transcript.length) transcript.push("\n");
      transcript.push("[" + message + "]");
      currentParagraph = null;
      $("saveText").disabled = false;
    }
  }
  const parts = http ? result.delivered_parts || []
    : result.action === "DIRECT" ? result.transcript_parts || [{text: result.display_text}] : [];
  if (parts.length) {
    const box = $("words");
    const follow = box.scrollHeight - box.scrollTop - box.clientHeight < 32;
    for (const part of parts) {
      if (!currentParagraph || part.speaker_change) {
        if (transcript.length) transcript.push("\n");
        currentParagraph = document.createElement("div");
        currentParagraph.className = part.speaker_change ? "segment speaker-change" : "segment";
        if (part.speaker_change) currentParagraph.setAttribute("aria-label", "换人");
        box.append(currentParagraph);
      }
      currentParagraph.append(document.createTextNode(part.text));
      transcript.push(part.text);
    }
    if (follow) box.scrollTop = box.scrollHeight;
    $("saveText").disabled = false;
  }
  $("heard").textContent = result.end_seconds.toFixed(1) + " s";
  $("latency").textContent = result.generation_seconds.toFixed(2) + " s";
  if (Number.isFinite(result.window_start_seconds)) {
    const seconds = n => Number(n.toFixed(3));
    let metric = "模型窗口：" + seconds(result.window_start_seconds) + "–" + seconds(result.end_seconds) + " 秒";
    if (result.discarded_seconds > 0) metric += " · 本轮丢弃 " + seconds(result.discarded_seconds) + " 秒";
    if (Number.isInteger(result.num_cached_tokens) && result.num_cached_tokens >= 0) {
      metric += " · KV 命中 " + result.num_cached_tokens + " tokens";
    }
    $("windowStatus").textContent = metric;
    $("windowStatus").hidden = false;
  }
}

class Channel {
  constructor(onFailure, onEvent) {
    this.socket = new WebSocket((location.protocol === "https:" ? "wss:" : "ws:") + "//" + location.host + "/stream");
    this.open = new Promise((resolve, reject) => {
      this.socket.onopen = resolve;
      this.socket.onclose = () => {
        this.error = new Error("转录连接已关闭");
        reject(this.error);
        if (this.pending) this.pending.reject(this.error);
        onFailure(this.error);
      };
      this.socket.onerror = () => reject(new Error("无法连接转录服务"));
    });
    this.socket.onmessage = event => {
      const pending = this.pending;
      if (!pending) return;
      this.pending = null;
      try {
        const row = JSON.parse(event.data);
        onEvent(row, pending.audio);
        if (row.type === "error") throw Error(row.error);
        if (row.type === "file_wait" && pending.canFlush && !running?.stopping) {
          $("flush").disabled = false;
        }
        pending.resolve(row);
      } catch (error) { pending.reject(error); }
    };
  }

  async request(packet) {
    // A manual flush can arrive while capture is waiting for the next audio.
    // Never overwrite its pending response with a new packet or end request.
    if (this.flushing) await this.flushing;
    if (this.error) throw this.error;
    if (this.pending) throw Error("请等待上一包处理完成。");
    return new Promise((resolve, reject) => {
      this.pending = {resolve, reject, canFlush: !$("flush").disabled,
        audio: packet instanceof ArrayBuffer ? packet : null};
      $("flush").disabled = true;
      this.socket.send(packet instanceof ArrayBuffer ? packet : JSON.stringify(packet));
    });
  }
}

function keepTurnAudio(id, row, liveAudio) {
  // Keep waveforms out of JSONL, raw-turn details and the persistent text journal.
  const fileAudio = row.audio_pcm16_b64;
  delete row.audio_pcm16_b64;
  if (row.type !== "result" || row.event !== "audio") return;
  try {
    if (liveAudio) {
      turnAudio.put(id, row, liveAudio);
    } else if (typeof fileAudio === "string") {
      const bytes = atob(fileAudio);
      const pcm = new Uint8Array(bytes.length);
      for (let i = 0; i < bytes.length; i++) pcm[i] = bytes.charCodeAt(i);
      turnAudio.put(id, row, pcm);
    }
  } catch (error) {
    // An unavailable review clip must not interrupt live transcription.
    console.warn("Could not retain audio for turn", row.turn, error);
  }
}

class CaptureQueue {
  constructor() {
    this.chunks = [];
    this.samples = 0;
    this.ended = false;
  }
  push(chunk) {
    if (this.error || this.ended) return;
    this.chunks.push(chunk);
    this.samples += chunk.byteLength / 2;
    this.update();
    if (this.samples > 16000 * 60) {
      this.fail(new Error("音频积压超过 60 秒，已停止录制。已提交的正文可以导出。"));
    }
  }
  update() {
    $("queued").textContent = (this.samples / 16000).toFixed(1) + " s";
    this.wake?.();
  }
  finish() { this.ended = true; this.wake?.(); }
  fail(error) { this.error = error; this.wake?.(); }
  async next() {
    while (!this.chunks.length && !this.ended && !this.error) {
      await new Promise(resolve => { this.wake = resolve; });
    }
    if (this.error) throw this.error;
    const chunk = this.chunks.shift();
    if (chunk) this.samples -= chunk.byteLength / 2;
    this.update();
    return chunk;
  }
}

async function openCapture(state) {
  if (!window.isSecureContext) throw Error("采音需要 HTTPS 或 localhost。");
  const devices = navigator.mediaDevices;
  if (state.kind === "system") {
    if (typeof devices?.getDisplayMedia !== "function") {
      throw Error("当前浏览器未提供屏幕共享，请用支持共享音频的桌面浏览器打开会议页。");
    }
    state.stream = await devices.getDisplayMedia({video: true, audio: true, systemAudio: "include"});
    if (!state.stream.getAudioTracks().length) {
      throw Error("未收到电脑声音。请重新选择提供音频选项的标签页或屏幕，勾选“共享音频”。");
    }
  } else {
    if (typeof devices?.getUserMedia !== "function") throw Error("当前浏览器未提供麦克风采集。");
    state.stream = await devices.getUserMedia({audio: true});
    if (!state.stream.getAudioTracks().length) throw Error("未收到麦克风声音。");
  }
  state.context = new AudioContext({sampleRate: 16000});
  await state.context.suspend();
  if (state.context.sampleRate !== 16000) throw Error("浏览器未提供所需的 16 kHz 采样率。");
  await state.context.audioWorklet.addModule("/web/meeting-v2/capture.js?v=speaker1");
}

async function streamLive(state, channel, ready) {
  const ac = state.context;
  const node = state.node = new AudioWorkletNode(ac, "fourth-capture", {
    processorOptions: {samples: Math.round(16000 * ready.chunk_seconds)}
  });
  node.port.onmessage = e => {
    if (e.data === "stopped") state.queue.finish();
    else state.queue.push(e.data);
  };
  node.onprocessorerror = () => state.queue.fail(new Error("浏览器采音中断"));
  ac.onstatechange = () => {
    if (!state.stopping && ac.state === "interrupted") state.queue.fail(new Error("音频设备中断"));
  };
  state.stream.getAudioTracks()[0].onended = () => stop();
  ac.createMediaStreamSource(state.stream).connect(node);
  node.connect(ac.destination); // The worklet produces silence on the output.
  await ac.resume();
  $("stop").disabled = false;
  let count = 0;
  for (;;) {
    const chunk = await state.queue.next();
    if (!chunk) break;
    showResult(await channel.request(chunk));
    count++;
  }
  if (count) showResult(await channel.request({type: "end"}));
}

function fileRangeOptions() {
  const range = {};
  for (const [id, key] of [["fileStart", "file_start_seconds"], ["fileEnd", "file_end_seconds"]]) {
    const value = $(id).value.trim();
    if (!value) continue;
    const seconds = value.split(":").reduce((total, part) => total * 60 + Number(part), 0);
    if (!/^(?:\d+(?:\.\d+)?|\d+:[0-5]\d(?::[0-5]\d)?(?:\.\d+)?)$/.test(value) || !Number.isFinite(seconds)) {
      throw Error("转录时间请输入非负秒数、分:秒或时:分:秒。");
    }
    range[key] = seconds;
  }
  if (range.file_end_seconds <= (range.file_start_seconds ?? 0)) throw Error("转录终点必须晚于起点。");
  return range;
}

function filePacketPlan(windowSeconds) {
  const input = $("packetPlan").value.trim();
  if (!input) return [];
  const parts = input.split(/[,，\s]+/u);
  if (parts.length > 512) throw Error("最多可指定前 512 包的时长。");
  const limit = Math.min(health.max_packet_seconds ?? 8, 8);
  return parts.map((value, i) => {
    const seconds = Number(value);
    if (!/^\d+(?:\.\d{1,3})?$/.test(value) || seconds < 1 || seconds > limit) {
      throw Error(`第 ${i + 1} 包的时长须为 1 至 ${limit} 秒，最多三位小数。`);
    }
    if (seconds > windowSeconds) throw Error(`第 ${i + 1} 包的时长超过了所选窗口。`);
    return Math.round(seconds * 1000);
  });
}

function waitForPlayer(event, trigger) {
  return new Promise((resolve, reject) => {
    const finish = error => {
      clearTimeout(timer);
      player.removeEventListener(event, done);
      player.removeEventListener("error", failed);
      if (error) reject(error);
      else resolve();
    };
    const done = () => finish();
    const failed = () => finish(Error("播放器无法定位到转录起点，请检查文件或取消勾选跟随播放器。"));
    const timer = setTimeout(failed, 10000);
    player.addEventListener(event, done);
    player.addEventListener("error", failed);
    try { trigger?.(); } catch (error) { finish(error); }
  });
}

async function streamFile(state, channel, ready, upload) {
  const follow = $("playback").checked;
  const start = ready.file_start_seconds, end = ready.file_end_seconds;
  const startFrame = Math.round(start * upload.sample_rate);
  const defaultMs = Math.round(1000 * ready.chunk_seconds);
  let release = start, heard = start, turn = 0, elapsedMs = 0;
  state.fileHeard = start;
  if (follow) {
    if (player.error) throw Error("浏览器无法播放此文件；取消勾选跟随播放器可逐块识别。");
    player.pause();
    if (player.readyState < 1) await waitForPlayer("loadedmetadata");
    if (player.currentTime !== start || player.seeking) {
      await waitForPlayer("seeked", () => { player.currentTime = start; });
    }
    if (Math.abs(player.currentTime - start) > 0.1) throw Error("播放器未能定位到转录起点。");
    state.fileEnd = end;
    state.fileStarted = true;
    try { await player.play(); } catch { status("请点击播放器开始；转录将跟随播放。"); }
  }
  $("stop").disabled = false;
  while (true) {
    if (state.fileError) throw state.fileError;
    if (channel.error) throw channel.error;
    // Keep the same cumulative frame boundary as the server, including at 44.1 kHz.
    const nextMs = elapsedMs + (ready.packet_plan_ms?.[turn] ?? defaultMs);
    const nextFrame = startFrame + Math.ceil(nextMs * upload.sample_rate / 1000);
    if (follow && player.ended && player.currentTime + 0.1 < end) throw Error("播放已提前结束，请取消跟随播放器后重试。");
    const played = follow ? (player.ended ? end : player.currentTime) : nextFrame / upload.sample_rate;
    const target = state.stopping ? state.finalRelease : played;
    release = Math.max(release, Math.min(target, end));
    const final = state.stopping || release >= end;
    if (follow && final && !player.paused) player.pause();
    $("queued").textContent = Math.max(0, release - heard).toFixed(1) + " s";
    if (!final && release < nextFrame / upload.sample_rate) {
      await sleep(60);
      continue;
    }
    const row = await channel.request({type: "file_next", release_seconds: release, final});
    if (row.type === "file_done") break;
    if (row.type === "file_wait") { await sleep(60); continue; }
    showResult(row);
    heard = state.fileHeard = row.source_end_seconds;
    elapsedMs = nextMs;
    turn++;
    if (row.file_complete) break;
  }
  showResult(await channel.request({type: "end"}));
}

function stop() {
  if (!running || running.stopping) return;
  running.stopping = true;
  $("flush").disabled = true;
  $("stop").disabled = true;
  if (running.kind === "file") {
    running.finalRelease = $("playback").checked ? player.currentTime : running.fileHeard;
    player.pause();
  } else {
    running.node?.port.postMessage("stop");
  }
  status("正在提交最后的音频…");
}
$("stop").onclick = stop;
$("flush").onclick = async () => {
  const channel = running?.channel;
  if (!channel || running.stopping || channel.flushing || channel.pending || $("flush").disabled) return;
  $("flush").disabled = true;
  try {
    channel.flushing = channel.request({type: "flush"});
    showResult(await channel.flushing);
  } catch (error) {
    status(error.message, true);
  } finally {
    channel.flushing = null;
  }
};
player.addEventListener("timeupdate", () => {
  if (running?.fileStarted && player.currentTime >= running.fileEnd && !player.paused) player.pause();
});
player.addEventListener("seeking", () => {
  if (running?.kind === "file" && running.fileStarted && !running.stopping) {
    running.fileError = new Error("播放位置已改变，请重新开始转录。");
  }
});
player.addEventListener("error", () => {
  if (running?.kind === "file" && $("playback").checked) {
    running.fileError = new Error("浏览器无法播放此文件；取消勾选跟随播放器可逐块识别。");
  }
});

function packetLengths(info) {
  const http = info.decode_policy === "http";
  // Older single-pass servers accept only their configured step, with no chunk_ms on start.
  if (!http && (info.decode_policy !== "single_pass" ||
      !Number.isInteger(info.min_chunk_ms) || !Number.isInteger(info.max_chunk_ms))) return [];
  const min = http ? 1 : info.min_chunk_ms / 1000;
  const limit = http ? Math.min(8, info.max_packet_seconds ?? 8) : info.max_chunk_ms / 1000;
  const lengths = new Set([info.chunk_seconds]);
  if (!http) {
    if (!(min > 0 && min <= info.chunk_seconds && info.chunk_seconds <= limit && limit <= 8)) {
      throw Error("服务端返回的音频块时长或范围无效。");
    }
    lengths.add(min);
    lengths.add(limit);
  }
  for (let seconds = Math.ceil(min); seconds <= limit; seconds++) lengths.add(seconds);
  return [...lengths].sort((a, b) => a - b);
}

$("start").onclick = async () => {
  if (!health || running) return;
  const http = health.decode_policy === "http";
  const lengths = packetLengths(health);
  const seconds = lengths.length ? Number($("packetSeconds").value) : health.chunk_seconds;
  if (lengths.length && !lengths.includes(seconds)) {
    status("请选择可用的每包时长。", true);
    return;
  }
  let windowOptions = {};
  if (health.context_policy === "window") {
    const windowSeconds = $("windowSeconds").valueAsNumber;
    const discardSeconds = $("discardSeconds").valueAsNumber;
    if (!Number.isFinite(windowSeconds) || windowSeconds < seconds) {
      status("窗口至少需要容纳一个音频块。", true);
      $("windowSeconds").focus();
      return;
    }
    if (Number.isFinite(health.max_window_seconds) && windowSeconds > health.max_window_seconds) {
      status("本服务的窗口上限是 " + health.max_window_seconds + " 秒。", true);
      $("windowSeconds").focus();
      return;
    }
    if (!Number.isFinite(discardSeconds) || discardSeconds <= 0 || discardSeconds > windowSeconds) {
      status("每次丢弃长度须大于零，且不能超过窗口长度。", true);
      $("discardSeconds").focus();
      return;
    }
    windowOptions = {window_seconds: windowSeconds, discard_seconds: discardSeconds};
  }
  const state = running = {kind: selected(), queue: new CaptureQueue(), fileHeard: 0, stopping: false};
  $("start").disabled = $("settings").disabled = true;
  try {
    let upload, range = {}, plan = [];
    status("准备音频…");
    if (state.kind === "file") {
      if (!health.file_input) throw Error("服务器需要 FFmpeg 才能读取音视频文件。");
      const file = $("file").files[0];
      if (!file) throw Error("请选择音视频文件。");
      range = fileRangeOptions();
      if (http) plan = filePacketPlan(windowOptions.window_seconds);
      player.pause();
      const response = await fetch("/api/media", {method: "POST", body: file});
      upload = await response.json();
      if (!response.ok) throw Error(upload.error || "文件上传失败");
    } else await openCapture(state);
    let logStarted = false;
    const channel = state.channel = new Channel(error => state.queue.fail(error), (row, liveAudio) => {
      if (row.type === "ready" && row.protocol === "fourth") {
        turnLog.start(state.kind, state.kind === "file" ? $("file").files[0].name : "");
        turnAudio.start(turnLog.currentId);
        logStarted = true;
        if (!http) $("diagnosticError").hidden = true;
      }
      if (!http && row.log_error && row.log_error !== state.logError) {
        state.logError = row.log_error;
        $("diagnosticError").textContent = row.log_error + " 请下载完整日志 JSONL 保留本次记录。";
        $("diagnosticError").hidden = false;
      }
      if (logStarted) {
        keepTurnAudio(turnLog.currentId, row, liveAudio);
        turnLog.append(row);
      }
    });
    await channel.open;
    const ready = await channel.request({
      type: "start", sample_rate: 16000, source_kind: state.kind, media_id: upload?.media_id,
      ...(lengths.length ? {chunk_ms: Math.round(seconds * 1000)} : {}),
      ...(upload && health.decode_policy === "single_pass" && health.diagnostic_logging
        ? {source_file: $("file").files[0].name.split(/[\\/]/).pop()} : {}),
      ...(plan.length ? {packet_plan_ms: plan} : {}),
      ...(upload ? {include_turn_audio: true} : {}), ...windowOptions, ...range
    });
    if (ready.type !== "ready" || ready.protocol !== "fourth") throw Error("服务未加载 ASR 协议");
    if ((ready.decode_policy === "http") !== http || ready.chunk_seconds !== seconds) {
      throw Error("服务端未确认当前解码策略或分包时长，请刷新后重试。");
    }
    if (upload) {
      const confirmed = ready.packet_plan_ms ?? [];
      if (!Array.isArray(confirmed) || confirmed.length !== plan.length || plan.some((ms, i) => ms !== confirmed[i])) {
        throw Error("服务端未确认文件分包时长，请刷新后重试。");
      }
      const start = ready.file_start_seconds, end = ready.file_end_seconds;
      const tolerance = 1 / upload.sample_rate;
      if (!Number.isFinite(start) || !Number.isFinite(end) || end <= start ||
          Math.abs(start - (range.file_start_seconds ?? 0)) > tolerance ||
          Math.abs(end - (range.file_end_seconds ?? upload.duration_seconds)) > tolerance) {
        throw Error("服务端未确认所选文件区间，请核对 ASR 服务版本并重新开始。");
      }
    }
    if (health.context_policy === "window" && (ready.window_seconds !== windowOptions.window_seconds
        || ready.discard_seconds !== windowOptions.discard_seconds)) {
      throw Error("服务端未确认所选窗口，请核对 ASR 服务版本并重新开始。");
    }
    transcript = [];
    currentParagraph = null;
    gapCount = 0;
    $("gapNotice").hidden = true;
    $("words").replaceChildren();
    $("windowStatus").hidden = true;
    $("heard").textContent = $("queued").textContent = "0.0 s";
    $("saveLog").disabled = $("saveText").disabled = true;
    status("正在转录");
    if (upload) await streamFile(state, channel, ready, upload);
    else await streamLive(state, channel, ready);
    if (upload && !http) $("queued").textContent = "0.0 s";
    status("转录结束");
  } catch (error) {
    status(error.message, true);
  } finally {
    player.pause();
    state.stream?.getTracks().forEach(t => t.stop());
    if (state.context && state.context.state !== "closed") await state.context.close();
    state.channel?.socket.close();
    running = null;
    $("flush").disabled = true;
    $("stop").disabled = true;
    $("start").disabled = $("settings").disabled = false;
  }
};

fetch("/health", {cache: "no-store"}).then(r => r.json()).then(info => {
  if (!info.ready || info.protocol !== "fourth") throw Error("ASR 服务尚未就绪");
  if (!$("flush") || !$("packetPlan") || !$("packetSeconds") || !$("windowSettings") || !$("gapNotice") || !$("fileStart") || !$("fileEnd") || !$("diagnosticPolicy")) {
    // Older HTML may still load this script through its unversioned URL.
    if (location.search === "?ui=single3") throw Error("服务仍返回旧版页面，请确认 ASR 服务已更新并刷新。");
    location.replace("/?ui=single3");
    return;
  }
  const hasWindow = info.context_policy === "window";
  if (hasWindow && (!Number.isFinite(info.window_seconds) || !Number.isFinite(info.discard_seconds))) {
    throw Error("服务端未返回窗口设置，请核对 ASR 服务版本。");
  }
  $("windowSettings").hidden = !hasWindow;
  if (hasWindow) {
    $("windowSeconds").value = String(info.window_seconds);
    $("windowSeconds").min = String(info.chunk_seconds);
    if (Number.isFinite(info.max_window_seconds)) $("windowSeconds").max = String(info.max_window_seconds);
    $("discardSeconds").value = String(info.discard_seconds);
    $("windowSeconds").disabled = $("discardSeconds").disabled = false;
  }
  const http = info.decode_policy === "http";
  const lengths = packetLengths(info);
  $("fixedStep").hidden = !!lengths.length;
  $("packetSettings").hidden = !lengths.length;
  $("packetPlanSettings").hidden = !http;
  $("flush").hidden = !http || !info.speaker_delay_enabled || info.action_protocol !== "speaker";
  if (lengths.length) {
    const menu = $("packetSeconds");
    for (const seconds of lengths) {
      const option = document.createElement("option");
      option.value = String(seconds);
      option.textContent = option.value + (seconds === info.chunk_seconds ? "（默认）" : "");
      menu.append(option);
    }
    menu.value = String(info.chunk_seconds);
    menu.onchange = () => {
      $("windowSeconds").min = menu.value;
      if (!http) describeService(menu.value);
    };
  }
  if (http) {
    $("httpPolicy").textContent = [
      info.speaker_delay_enabled && info.action_protocol === "speaker" ? "换人暂存已开" : "换人暂存已关",
      info.gap_recovery ? "连续 WAIT 满 " + info.recovery_wait_seconds + " 秒复核" : "WAIT 复核已关",
      info.repetition_turns && "跨轮重复 " + info.repetition_turns + " 次干预",
      info.repeat_early_stop_count ? "单轮重复 " + info.repeat_early_stop_count + " 次停止生成" : "单轮早停已关"
    ].filter(Boolean).join(" · ");
    $("httpPolicy").hidden = false;
    $("transcriptHelp").textContent = "只展示 HTTP 回包 src 中的已发正文，换人时另起一段。逐轮日志可对照模型输出、暂存和回包。";
  } else if (info.decode_policy === "single_pass" && typeof info.diagnostic_logging === "boolean") {
    $("transcriptHelp").textContent = "正文按说话人分段。展开逐轮日志可核对模型原始输出、历史、缓存和 token。诊断标记不改动转录。";
    $("diagnosticPolicy").textContent = [
      info.diagnostic_logging ? "服务端保存诊断日志和文件名" : "服务端诊断日志已关闭",
      info.save_audio ? "保存音频" : "不保存音频",
      info.token_logprobs ? "请求 top-" + info.token_logprobs + " logprob" : "未请求 logprob"
    ].join(" · ");
    $("diagnosticPolicy").hidden = false;
  }
  function describeService(seconds) {
    $("health").textContent = [info.backend, info.action_protocol === "speaker" ? "说话人切换" : info.action_protocol === "explicit" ? "显式动作" : "纯正文",
      http ? "HTTP 同款整包解码" : "纯模型 · 每 " + seconds + " 秒解码一次",
      ...(hasWindow ? [] : ["当前策略 " + (info.context_policy || "未知") + "，此会话不支持自选窗口"])].join(" · ");
  }
  health = info;
  describeService(info.chunk_seconds);
  $("step").textContent = Math.round(info.chunk_seconds * 1000) + " ms";
  $("start").disabled = false;
}).catch(error => { $("health").textContent = error.message; });
