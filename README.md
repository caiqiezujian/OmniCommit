# OmniCommit · Fourth 流式会议转录

`formal_omni` 是 Fourth 的数据构建、训练、评测和部署分支。模型逐轮接收音频，在有新增正文时输出 `<|DIRECT|>`，需要继续听时输出 `<|WAIT|>`，换人处可输出 `<|SPK_CHANGE|>`。会议 HTTP 接口返回可追加的纯正文，例如 `{"src":"会议开始。"}`。

首次部署可以把本分支的最新版本拉到独立目录。

```bash
git clone --branch formal_omni --single-branch --depth 1 https://github.com/caiqiezujian/OmniCommit.git OmniCommit-formal
cd OmniCommit-formal
```

## 启动已经训练好的模型

在推理环境中，将相应配置文件的 `ASR_MODEL` 改为服务器上已合并的 Fourth HF 模型目录，检查 GPU、端口和日志路径。在仓库根目录启动需要的服务。

| 需要的服务 | 配置 | 启动命令 |
| --- | --- | --- |
| 其他系统发音频、接收 `src` | [http_config.sh](Fourth/http_config.sh) | `bash Fourth/start_http.sh` |
| 浏览器里的 HTTPS 会议页 | [web_config.sh](Fourth/web_config.sh) | `bash Fourth/start_server.sh` |

HTTP 脚本默认后台启动。用 `curl -fsS http://127.0.0.1:18892/health` 查看 `ready`，端口以部署配置为准。收包、连续 WAIT、重复拦截、换人晚发和会议结束的例子见[工程场景手册](Fourth/HTTP_ENGINEERING_SCENARIOS.md)。请求格式、错误码和日志路径见 [HTTP 接口文档](Fourth/HTTP_API.md)。

## 从数据开始训练

| 手头有什么 | 下一步 |
| --- | --- |
| 希望补足双语、三语切换的时间戳数据 | 用 [augment_codeswitch.py](Fourth/Data-Scripts/augment_codeswitch.py) 生成拼接音频与组合 JSONL，再进入下一步 |
| 带真实音频路径、语种和说话人标注、逐段时间戳的 JSONL | 要合并短段时先用 [merge_timestamped_segments.py](Fourth/Data-Scripts/merge_timestamped_segments.py)。保留现有分段、直接做 1 秒重铸时用 [recast_1s.py](Fourth/Data-Scripts/recast_1s.py) |
| 已合并的语义段 | 用 [build_sft.py](Fourth/Data-Scripts/build_sft.py) 的 `--release-on merged-unit` 生成训练 JSONL 和 token 清单，用 [check_sft.py](Fourth/SFT-Scripts/check_sft.py) 检查 |
| 训练 JSONL 和基座 | MCore 基座使用 [train_sft.sh](Fourth/SFT-Scripts/train_sft.sh)，Swift 4 HF 基座使用 [train_sft_swift4.sh](Fourth/SFT-Scripts/train_sft_swift4.sh) |
| 训练好的 LoRA checkpoint | 用 [merge_lora.sh](Fourth/SFT-Scripts/merge_lora.sh) 导出合并 HF 模型。HTTP、网页和批量评测读取合并目录 |
| 要评测或继续强化学习的模型 | 多语种清单评测用 [transcribe_manifests.py](Fourth/tools/transcribe_manifests.py)。用 Fourth `speaker` 模型继续做在线 GSPO 时，按 [GSPO 操作指南](ASR-GSPO/README.md) 准备数据和启动训练 |

训练与推理入口均按仓库内的相对路径组织，模型、音频和输出目录使用服务器的实际挂载路径。原始 JSONL 示例、特殊 token 顺序、训练环境、合并参数及批量评测命令见 [Fourth 使用手册](Fourth/README.md)。
