"""A single chronological Web journal linking ASR, delivered text and speaker evidence."""
from datetime import datetime

from .http_debug import BEIJING, DebugArchive


class WebDebugArchive(DebugArchive):
    def web(self, event, **fields):
        if self.detailed:
            self._append("web-debug.jsonl", {
                "时间": datetime.now(BEIJING).isoformat(timespec="milliseconds"),
                "会议号": self.meeting_id, "事件": event, **fields,
            }, None)

    def web_result(self, result):
        def ms(key):
            value = result.get(key)
            return round(value * 1000, 1) if value is not None else None

        fields = {
            "轮": result["turn"], "模式": result["event"],
            "新增音频_s": [result.get("start_seconds"), result.get("end_seconds")],
            "动作": result.get("action"), "模型输出": result.get("text"),
            "本轮发给网页的正文": result["src"], "交付分段": result["delivered_segments"],
            "等解码线程_ms": ms("queue_wait_seconds"), "模型耗时_ms": ms("generation_seconds"),
            "服务耗时_ms": ms("service_seconds"),
        }
        if "source_start_seconds" in result:
            fields["原文件_s"] = [result["source_start_seconds"], result.get("source_end_seconds")]
        for key, label in (("speaker_merge", "换人合并范围"), ("recovery", "连续WAIT复核"),
                           ("repetition", "跨轮重复复核"), ("output_guard", "输出拦截"),
                           ("speaker_probe_state", "当前编号进度"),
                           ("truncation", "截断处理")):
            if result.get(key):
                fields[label] = result[key]
        self.web("转录返回", **fields)

    def speaker_event(self, event):
        state = {"known": "匹配到已登记说话人", "new": "登记新说话人", "pending": "身份待定",
                 "opening_order": "开场参考不足，按首次换人顺序登记2号"}
        self.web("说话人编号", 编号场次=event.get("session_id"), 事件序号=event.get("event_id"),
                 发言段=event.get("speaker_segment_id"), 换人起始轮=event.get("source_turn"),
                 第几次判断=event.get("attempt"),
                 用来判断的会议音频_s=[event["start_sample"] / 16000, event["end_sample"] / 16000],
                 判定=state.get(event.get("decision"), event.get("kind")),
                 说话人=event.get("speaker_number"), 原因=event.get("reason"),
                 从发现本发言段到本次判断_ms=event.get("since_segment_ms"),
                 MOSS排队_ms=event.get("queue_ms"), MOSS推理及比对_ms=event.get("elapsed_ms"),
                 依据=event.get("diagnostics", {}), **({"错误": event["error"]} if event.get("error") else {}))
        kind = event.get("kind")
        if not self.detailed:
            self.note("MOSS说话人判断", 类型=kind, 原因=event.get("reason"),
                      发言段=event.get("speaker_segment_id"), 起始轮=event.get("source_turn"),
                      序号=event.get("event_id"), 编号=event.get("speaker_number"))
