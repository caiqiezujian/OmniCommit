// Each session has two clocks in common: both MOSS and delivered spans start at
// sample zero of the selected audio, even when a file range starts mid-recording.
class MeetingSpeakerTranscript {
  constructor(sessionId) {
    this.id = sessionId;
    this.events = [];
    this.pending = new Set();
    this.watermark = 0;
    this.lastEvent = -1;
    this.rate = 16000;
    this.previous = null;
  }

  add(box, part) {
    const label = document.createElement("span");
    label.className = "speaker-label";
    const node = document.createElement("span");
    node.append(label);
    node.append(document.createTextNode(part.text));
    box.append(node);
    const piece = {text: part.text, label, previous: this.previous, next: null,
      change: part.speaker_change === true, speaker: null,
      start: part.start_seconds, end: part.end_seconds};
    if (this.previous) this.previous.next = piece;
    this.previous = piece;
    this.refresh(piece);
    if (!part.ambiguous && Number.isFinite(piece.start) && Number.isFinite(piece.end)
        && piece.start >= 0 && piece.end > piece.start) {
      if (!this.resolve(piece)) this.pending.add(piece);
    }
    return piece;
  }

  refresh(piece) {
    piece.label.textContent = piece.speaker === null ? "说话人待定" : "说话人 " + piece.speaker;
    piece.label.hidden = Boolean(piece.previous && !piece.change && piece.previous.speaker === piece.speaker);
  }

  update(snapshot) {
    if (snapshot.session_id !== this.id || snapshot.sample_rate !== this.rate) return;
    for (const ev of snapshot.events || []) {
      if (ev.event_id <= this.lastEvent) continue;
      this.events.push(ev);
      this.watermark = ev.end_sample;
      this.lastEvent = ev.event_id;
    }
    for (const piece of this.pending) {
      if (this.resolve(piece)) this.pending.delete(piece);
    }
  }

  resolve(piece) {
    const begin = Math.round(piece.start * this.rate), end = Math.round(piece.end * this.rate);
    if (end > this.watermark) return false;
    // The covering windows must be contiguous. An incomplete snapshot, a queue
    // gap, unknown speech or two distinct speakers leaves this text unassigned.
    let low = 0, high = this.events.length;
    while (low < high) {
      const mid = Math.floor((low + high) / 2);
      if (this.events[mid].end_sample <= begin) low = mid + 1;
      else high = mid;
    }
    let covered = begin, voiced = 0, speaker = null;
    for (let i = low; i < this.events.length && covered < end; i++) {
      const ev = this.events[i];
      if (ev.start_sample > covered || ev.kind !== "window") return true;
      for (const seg of ev.segments) {
        const overlap = Math.min(end, seg.end_sample) - Math.max(begin, seg.start_sample);
        if (overlap <= 0) continue;
        if (!Number.isInteger(seg.speaker_id) || seg.speaker_id < 1 ||
            (speaker !== null && speaker !== seg.speaker_id)) return true;
        speaker = seg.speaker_id;
        voiced += overlap;
      }
      covered = ev.end_sample;
    }
    if (covered >= end && speaker !== null && voiced >= Math.min(this.rate, (end - begin) / 2)) {
      piece.speaker = speaker;
      this.refresh(piece);
      if (piece.next) this.refresh(piece.next);
    }
    return true;
  }
}
