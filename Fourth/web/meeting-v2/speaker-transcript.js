// Each ASR delivery carries a meeting-local segment key. Only a MOSS decision
// for that exact key can label its paragraphs, including after the text arrived.
class MeetingSpeakerTranscript {
  constructor(sessionId, record = () => {}) {
    this.id = sessionId;
    this.record = record;
    this.rate = 16000;
    this.lastEvent = -1;
    this.segments = new Map();
    this.paragraph = null;
    this.paragraphCount = 0;
    this.leadingSpaces = "";
  }

  breakParagraph() {
    this.paragraph = null;
  }

  segment(id) {
    if (!this.segments.has(id)) this.segments.set(id, {number: null, paragraphs: [], probe: null});
    return this.segments.get(id);
  }

  labelFor(number) {
    return number === null ? "说话人待定" : "说话人 " + number;
  }

  confirm(segment, number, reason) {
    if (!Number.isInteger(number) || number < 1 || segment.number === number) return;
    const previous = segment.number;
    segment.number = number;
    for (const p of segment.paragraphs) {
      p.label.textContent = this.labelFor(number);
      p.label.title = reason;
      this.record({事件: "网页更新编号", 段落: p.index, 起始交付轮: p.firstTurn, 最近交付轮: p.lastTurn,
        说话段: p.segmentId, 之前编号: previous, 显示编号: number, 当前段落正文: p.text,
        原因: reason, 判断事件号: segment.probe?.event_id, 换人起始轮: segment.probe?.source_turn});
    }
  }

  add(box, part, turn) {
    if (!this.paragraph && !part.text.trim()) {
      this.leadingSpaces += part.text;
      return null;
    }
    const id = Number.isInteger(part.speaker_segment_id) && part.speaker_segment_id > 0
      ? part.speaker_segment_id : null;
    // Parts without a key (e.g. identification offline) still have ASR text.
    // Never borrow an identity based on an overlapping audio range.
    const segment = id === null ? null : this.segment(id);
    if (segment && part.speaker_status === "confirmed" && !segment.probe?.speaker_number) {
      this.confirm(segment, part.speaker_number, "服务在交付正文时已确认编号");
    }
    let added = null;
    if (!this.paragraph || this.paragraph.segmentId !== id || (id === null && part.speaker_change)) {
      const node = document.createElement("div");
      node.className = "segment";
      const label = document.createElement("span");
      label.className = "speaker-label";
      label.textContent = this.labelFor(segment?.number ?? null);
      label.title = segment?.probe?.reason ?? (segment?.number ? "MOSS 已确认" :
        id ? "正在等待本段的声学判断" : "本段未关联声学取样");
      node.append(label);
      box.append(node);
      added = this.paragraph = {node, label, text: "", segmentId: id, index: ++this.paragraphCount, firstTurn: turn};
      if (segment) segment.paragraphs.push(added);
    }
    const text = this.leadingSpaces + part.text;
    this.leadingSpaces = "";
    this.paragraph.node.append(document.createTextNode(text));
    this.paragraph.text += text;
    this.paragraph.lastTurn = turn;
    this.record({事件: added ? "网页另起一段" : "网页追加正文", 轮: turn, 段落: this.paragraph.index,
      说话段: id, 显示编号: segment?.number ?? null, 显示标签: this.paragraph.label.textContent,
      新增显示正文: text, 换人: part.speaker_change === true, 音频范围混合: part.ambiguous === true,
      交付音频_s: Number.isFinite(part.start_seconds) && Number.isFinite(part.end_seconds)
        ? [part.start_seconds, part.end_seconds] : null,
      交付来源轮: part.source_turn, 交付来源段序号: part.source_index,
      判断事件号: segment?.probe?.event_id, 原因: segment?.probe?.reason ??
        (segment?.number ? "服务在交付正文时已确认编号" : id ? "等待本说话段的 MOSS 判断" : "本段未关联声学取样")});
    return added;
  }

  update(snapshot) {
    if (snapshot.session_id !== this.id || snapshot.sample_rate !== this.rate) return [];
    const fresh = [];
    for (const ev of snapshot.events || []) {
      if (!Number.isInteger(ev.event_id) || ev.event_id <= this.lastEvent) continue;
      fresh.push(ev);
      this.lastEvent = ev.event_id;
      if (ev.kind !== "probe" || !Number.isInteger(ev.speaker_segment_id) || ev.speaker_segment_id < 1) continue;
      const segment = this.segment(ev.speaker_segment_id);
      if (ev.speaker_status === "confirmed" || segment.number === null) {
        segment.probe = ev;
        for (const p of segment.paragraphs) p.label.title = ev.reason || p.label.title;
      }
      if (ev.speaker_status === "confirmed") this.confirm(segment, ev.speaker_number,
        ev.reason || "MOSS 对本说话段的音频完成判断");
    }
    return fresh;
  }
}
