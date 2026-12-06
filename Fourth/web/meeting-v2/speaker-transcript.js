// Count only single-speaker audio when assigning a number to Omni's words.
// Two active channels in the same interval can genuinely be talking together.
function singleSpeakerIntervals(segments) {
  const edges = [];
  for (const {start_sample, end_sample, speaker_id} of segments) {
    if (end_sample > start_sample) {
      edges.push([start_sample, speaker_id, 1], [end_sample, speaker_id, -1]);
    }
  }
  edges.sort((a, b) => a[0] - b[0]);
  const intervals = [], active = new Map();
  let previous;
  for (const [at, id, delta] of edges) {
    if (at > previous && active.size === 1) {
      intervals.push({start_sample: previous, end_sample: at, speaker_id: active.keys().next().value});
    }
    const count = (active.get(id) || 0) + delta;
    if (count) active.set(id, count);
    else active.delete(id);
    previous = at;
  }
  return intervals;
}

// Only a delivered Omni change starts a paragraph. Voice evidence uses the
// source audio clock even when the text is held, merged or released on WAIT.
class MeetingSpeakerTranscript {
  constructor(sessionId, provider = "moss") {
    this.id = sessionId;
    this.provider = provider;
    this.events = [];
    this.pending = [];
    this.watermark = 0;
    this.lastEvent = -1;
    this.rate = 16000;
    this.turns = [];
    this.extraNumbers = new Map();
    this.paragraph = null;
    this.leadingSpaces = "";
  }

  breakParagraph() {
    this.paragraph = null;
  }

  add(box, part) {
    let turn = this.turns.at(-1);
    // A leading change can have a whitespace-only opening field in the
    // unbuffered protocol. Keep its spacing with the first actual words.
    if (!turn && !part.text.trim()) {
      this.leadingSpaces += part.text;
      return null;
    }
    if (!turn || part.speaker_change === true) {
      const firstId = this.provider === "moss" && this.turns.length < 2 ? this.turns.length + 1 : null;
      turn = {labels: [], number: firstId, galleryId: null, votes: new Map(), observed: 0, voiced: 0};
      this.turns.push(turn);
      this.paragraph = null;
    }
    let added = null;
    if (!this.paragraph) {
      const node = document.createElement("div");
      node.className = "segment";
      const label = document.createElement("span");
      label.className = "speaker-label";
      label.textContent = this.labelFor(turn.number);
      turn.labels.push(label);
      node.append(label);
      box.append(node);
      added = this.paragraph = {node, label, text: ""};
    }
    const text = this.leadingSpaces + part.text;
    this.leadingSpaces = "";
    this.paragraph.node.append(document.createTextNode(text));
    this.paragraph.text += text;

    if (part.text.trim() && !part.ambiguous && Number.isFinite(part.start_seconds) && Number.isFinite(part.end_seconds)) {
      const begin = Math.round(part.start_seconds * this.rate), end = Math.round(part.end_seconds * this.rate);
      if (begin >= 0 && end > begin) {
        const range = {turn, begin, end};
        if (this.consume(range)) this.pending.push(range);
      }
    }
    return added;
  }

  labelFor(number) {
    return number === null ? "说话人待定" : "说话人 " + number;
  }

  update(snapshot) {
    if (snapshot.session_id !== this.id || snapshot.sample_rate !== this.rate) return;
    for (const ev of snapshot.events || []) {
      if (ev.event_id <= this.lastEvent) continue;
      this.events.push(this.provider === "nemotron" && ev.kind === "window"
        ? {...ev, segments: singleSpeakerIntervals(ev.segments)} : ev);
      this.watermark = ev.end_sample;
      this.lastEvent = ev.event_id;
    }
    this.pending = this.pending.filter(range => this.consume(range));
  }

  consume(range) {
    // A 3-second merged release can already have enough labeled speech in
    // its first second. Advance the cursor so a later snapshot adds it once.
    if (this.provider === "moss" && range.end > this.watermark) return true;
    const end = Math.min(range.end, this.watermark);
    if (end > range.begin) {
      if (this.observe({turn: range.turn, begin: range.begin, end})) {
        if (this.provider === "nemotron") this.setNumber(range.turn, range.turn.galleryId);
        else this.assignNumbers();
      }
      range.begin = end;
    }
    return range.begin < range.end;
  }

  observe({turn, begin, end}) {
    let low = 0, high = this.events.length;
    while (low < high) {
      const mid = Math.floor((low + high) / 2);
      if (this.events[mid].end_sample <= begin) low = mid + 1;
      else high = mid;
    }
    let hasOtherVoice = false;
    for (let i = low; i < this.events.length && this.events[i].start_sample < end; i++) {
      const ev = this.events[i];
      if (ev.kind !== "window") continue;
      turn.observed += Math.min(ev.end_sample, end) - Math.max(ev.start_sample, begin);
      for (const seg of ev.segments) {
        const overlap = Math.min(end, seg.end_sample) - Math.max(begin, seg.start_sample);
        if (overlap <= 0) continue;
        turn.voiced += overlap;
        if (Number.isInteger(seg.speaker_id) && seg.speaker_id > 0) {
          if (seg.speaker_id !== turn.galleryId) hasOtherVoice = true;
          turn.votes.set(seg.speaker_id, (turn.votes.get(seg.speaker_id) || 0) + overlap);
        }
      }
    }
    // Silence, missed MOSS windows and unassigned speech cannot revoke an ID.
    if (!hasOtherVoice) return false;
    // A brief neighbouring speaker at a chunk boundary cannot outweigh a
    // sustained match. Unknown voiced intervals count against a match.
    let best = null;
    const minEvidence = this.provider === "nemotron" ? 0.4 * this.rate : Math.min(this.rate, turn.observed / 2);
    for (const [id, duration] of turn.votes) {
      if (duration >= minEvidence && duration * 3 >= turn.voiced * 2) {
        best = id;
        break;
      }
    }
    if (best === turn.galleryId || (best === null && this.provider === "nemotron")) return false;
    turn.galleryId = best;
    return true;
  }

  assignNumbers() {
    const mapping = new Map();
    const first = this.turns[0].galleryId, second = this.turns[1]?.galleryId;
    // A missing reference could be the apparent newcomer. Map what we can
    // recognize, and reserve new numbers until both initial voices are known.
    if (first != null && first !== second) mapping.set(first, 1);
    if (second != null && second !== first) mapping.set(second, 2);
    const canEnroll = mapping.size === 2;
    for (let i = 2; i < this.turns.length; i++) {
      const turn = this.turns[i];
      const id = turn.galleryId;
      if (id !== null && canEnroll && !mapping.has(id) && !this.extraNumbers.has(id)) {
        this.extraNumbers.set(id, 3 + this.extraNumbers.size);
      }
      const number = mapping.get(id) ?? (canEnroll ? this.extraNumbers.get(id) : null) ?? null;
      this.setNumber(turn, number);
    }
  }

  setNumber(turn, number) {
    if (number === turn.number) return;
    turn.number = number;
    for (const label of turn.labels) label.textContent = this.labelFor(number);
  }
}
