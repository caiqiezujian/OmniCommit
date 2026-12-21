"""缓存和训练共用的整段录音模板。保留 Qwen3-Omni 原来的对话格式。"""
from copy import deepcopy

from swift.llm.template.register import TEMPLATE_MAPPING, register_template
from swift.llm.template.template.qwen import Qwen3OmniTemplate


class FullRecordingTemplate(Qwen3OmniTemplate):
    def replace_tag(self, media_type, index, inputs):
        tags = super().replace_tag(media_type, index, inputs)
        if media_type == "audio":
            # 上一步已经完成读文件和重采样。WhisperFeatureExtractor 默认可能只保留
            # 480000 个采样点。只扩大截断上限，Qwen3 仍按本条录音长度 padding。
            extractor = self.processor.feature_extractor
            samples = len(inputs.audios[index])
            if samples > extractor.n_samples:
                extractor.n_samples = samples
        return tags

    def _encode(self, inputs):
        encoded = super()._encode(inputs)
        samples = len(inputs.audios[0])
        hop = self.processor.feature_extractor.hop_length
        frames = int(encoded["feature_attention_mask"].sum())
        if (frames <= 0 or abs(samples - frames * hop) >= hop
                or encoded["input_features"].shape[-1] != frames):
            raise ValueError(f"录音未完整编码，采样点 {samples}，特征帧 {frames}，帧移 {hop}")
        return encoded


meta = deepcopy(TEMPLATE_MAPPING["qwen3_omni"])
meta.template_type = "offline_asr_qwen3_omni"
meta.template_cls = FullRecordingTemplate
register_template(meta)
