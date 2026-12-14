"""Exercise Fourth's engine and exact-count cache version gates without loading CUDA."""
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from omnicommit_asr.runtime.audio_token_counter import AudioTokenCounter
from omnicommit_asr.runtime.vllm_backend import AUDIO_PLACEHOLDER, VLLMBackend, create_async_engine


@pytest.mark.parametrize("version", ["0.11.1", "0.11.1+cu129"])
def test_engine_accepts_the_web_release_and_cuda_build(tmp_path, monkeypatch, version):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__=version, LLM=object, SamplingParams=object))
    monkeypatch.setitem(sys.modules, "vllm.inputs", SimpleNamespace(TokensPrompt=dict))
    monkeypatch.setitem(sys.modules, "vllm.inputs.preprocess", SimpleNamespace(InputPreprocessor=object))
    monkeypatch.setitem(sys.modules, "vllm.sampling_params", SimpleNamespace(RequestOutputKind=SimpleNamespace(FINAL_ONLY=2)))
    monkeypatch.setitem(sys.modules, "vllm.v1.engine.exceptions", SimpleNamespace(EngineDeadError=RuntimeError))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoTokenizer=object))
    with pytest.raises(FileNotFoundError, match="omnicommit_tokens.json"):
        VLLMBackend(tmp_path)


@pytest.mark.parametrize("flags, eager", [([], True), (["--no-enforce-eager"], False)])
def test_single_pass_web_keeps_cli_eager_default_and_honors_config(tmp_path, monkeypatch, flags, eager):
    from omnicommit_asr import service_backend
    from omnicommit_asr.runtime import vllm_backend
    from omnicommit_asr.web_settings import parse_web_settings

    engine = Mock()
    monkeypatch.setattr(vllm_backend, "VLLMBackend", engine)
    _, args, _ = parse_web_settings(["--model", str(tmp_path), *flags], protocol_detector=lambda _: "speaker")
    service_backend.build_backend(args)
    assert engine.call_args.kwargs["enforce_eager"] is eager


@pytest.mark.parametrize("collect_metrics", [False, True])
@pytest.mark.parametrize("options, resolved, graph_mode", [
    ({}, None, None),
    ({"enforce_eager": False}, False, "FULL_AND_PIECEWISE"),
    ({"enforce_eager": False}, True, "NONE"),
])
def test_http_engine_uses_async_args_and_keeps_multimodal_sampling(
        tmp_path, monkeypatch, collect_metrics, options, resolved, graph_mode):
    sync_llm = Mock(side_effect=AssertionError("HTTP loaded the offline engine"))
    args_cls = Mock()
    native = Mock()
    config = native.from_engine_args.return_value.vllm_config
    config.model_config.enforce_eager = resolved
    config.compilation_config.cudagraph_mode = SimpleNamespace(name=graph_mode) if graph_mode else None
    counter = Mock()
    sampling = Mock()
    tokenizer = Mock(all_special_tokens=["<|im_end|>", "<|endoftext|>"])
    tokenizer.encode.side_effect = lambda s, **kw: [12] if s == "<|im_end|>" else [13]
    tokenizer.apply_chat_template.return_value = "<|im_start|>user\n" + AUDIO_PLACEHOLDER + "<|im_end|>\n<|im_start|>assistant\n"
    modules = {
        "vllm": SimpleNamespace(__version__="0.11.1+cu129", LLM=sync_llm, SamplingParams=sampling),
        "vllm.inputs": SimpleNamespace(TokensPrompt=dict),
        "vllm.inputs.preprocess": SimpleNamespace(InputPreprocessor=counter),
        "vllm.sampling_params": SimpleNamespace(RequestOutputKind=SimpleNamespace(FINAL_ONLY=2)),
        "vllm.v1.engine.exceptions": SimpleNamespace(EngineDeadError=RuntimeError),
        "vllm.engine.arg_utils": SimpleNamespace(AsyncEngineArgs=args_cls),
        "vllm.v1.engine.async_llm": SimpleNamespace(AsyncLLM=native),
        "transformers": SimpleNamespace(AutoTokenizer=Mock(from_pretrained=Mock(return_value=tokenizer))),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    (tmp_path / "omnicommit_tokens.json").write_text('{"token_ids":{"<|WAIT|>":42}}', encoding="utf-8")
    engine_factory = partial(create_async_engine, collect_request_metrics=collect_metrics)
    backend = VLLMBackend(tmp_path, engine_factory=engine_factory, manifest_validator=lambda *a: {"<|WAIT|>"},
                          max_audio_turns=60, max_audio_seconds=24, max_batch_size=4, **options)
    sync_llm.assert_not_called()
    native.from_engine_args.assert_called_once_with(args_cls.return_value)
    assert backend.llm is native.from_engine_args.return_value
    args = args_cls.call_args.kwargs
    assert args["disable_log_stats"] is (not collect_metrics)
    assert args["enforce_eager"] is options.get("enforce_eager", True)
    assert backend.enforce_eager is (resolved if resolved is not None else args["enforce_eager"])
    assert backend.cudagraph_mode == graph_mode
    assert args["max_num_seqs"] == 4 and args["enable_prefix_caching"]
    assert args["limit_mm_per_prompt"]["audio"] == {"count": 60, "length": 3 * 8 * 16000}
    assert sampling.call_args.kwargs["output_kind"] == 2
    assert sampling.call_args.kwargs["stop_token_ids"] == [12, 13, 42]
    counter.assert_called_once_with(backend.llm.vllm_config.model_config, tokenizer, mm_processor_cache=None)


@pytest.mark.parametrize("version", ["0.19.1", "0.11.10", "0.11.1rc1+cu129", "0.11.1.dev1",
                                     "0.11.1.post1", "0.11.1+"])
def test_other_builds_fail_before_private_imports_and_keep_exact_counter(tmp_path, monkeypatch, version):
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(__version__=version))
    with pytest.raises(RuntimeError, match="requires vLLM 0.11.1"):
        VLLMBackend(tmp_path)
    assert AudioTokenCounter.for_preprocessor(None, vllm_version=version).reason == "unverified vLLM version"


def test_cuda_build_uses_same_checked_counter_as_public_release(monkeypatch):
    def processor_instance(module, name, **attributes):
        cls = type(name, (), {"__module__": module})
        obj = cls()
        vars(obj).update(attributes)
        return obj

    feature = processor_instance("transformers.models.whisper.feature_extraction_whisper",
                                 "WhisperFeatureExtractor", sampling_rate=16000, hop_length=160)
    hf = processor_instance("transformers.models.qwen3_omni_moe.processing_qwen3_omni_moe",
                            "Qwen3OmniMoeProcessor", audio_token="<|audio_pad|>", feature_extractor=feature)
    mm = processor_instance("vllm.model_executor.models.qwen3_omni_moe_thinker",
                            "Qwen3OmniMoeThinkerMultiModalProcessor", info=SimpleNamespace(get_hf_processor=lambda: hf))
    proc = SimpleNamespace(_get_mm_processor=lambda: mm,
                           model_config=SimpleNamespace(hf_config=SimpleNamespace(model_type="qwen3_omni_moe")))
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(__version__="4.57.1"))
    for version in ("0.11.1+cu129", "0.11.1"):
        assert AudioTokenCounter.for_preprocessor(proc, vllm_version=version).mode == "length_lru"
    feature.sampling_rate = 48000
    assert AudioTokenCounter.for_preprocessor(proc, vllm_version="0.11.1+cu129").mode == "exact"
