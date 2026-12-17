# WildString Transcribe Worker 工作约定

## 1. 定位与边界

- 本仓库为 [WildString](https://github.com/qingmuhy744/wildstring) 的独立跨平台算力 Worker 与本地离线转写 CLI，覆盖：
  - `ffmpeg` 静音切分与 16 kHz WAV 归一化；
  - `MOSS-Transcribe-Diarize`（Hugging Face CUDA / MPS / CPU 与远端 vLLM）分片推理与重叠接缝去重；
  - `3D-Speaker CAM++ zh-cn` ONNX（`sherpa-onnx` 默认 192 维轻量提取，零 PyTorch；可选 `WeSpeaker ResNet34-LM` 256 维与 `SpeechBrain ECAPA` 兼容后端）簇质心与单句 Cue 声纹种子提取。
- Worker 保持无状态：不存数据库、不配云端 LLM Key；跨期声纹比对、Show Notes 同音字回正与语义校对护栏归属 WildString 服务端，协议见 [docs/worker-protocol-v1.md](docs/worker-protocol-v1.md)。
- 本地 `segments.json` 输出严格保持 WildString Web/Android 播放器兼容（`[{start, end, speaker, text}]`，`start >= 0`、`end > start`、非空文本、按 `start` 升序）。

## 2. 环境与常用命令

- 使用 `uv` 与根目录 `uv.lock` 管理依赖；`.python-version` 为 `3.12`（`requires-python >=3.11,<3.14`）。
- 常用命令统一通过 `Makefile` 执行：
  - `make setup`：按锁文件安装开发依赖并安装 `pre-commit` 与 `commit-msg` Git 钩子；
  - `make check`：运行全部静态检查（`pre-commit` 含 Ruff、Bandit、大文件拦截与私钥检测）；
  - `make test`：运行 `pytest` 单元测试；
  - `make lint` / `make format` / `make security`：单独运行 Ruff 与 Bandit。
- 修改依赖后须同步更新 `uv.lock`，并保持重型 ML 依赖（`torch` / `transformers` / `speechbrain`）与可选 ONNX 声纹依赖（`sherpa-onnx`）留在 optional extras，避免拖慢轻量化与 vLLM 场景安装。

## 3. 安全与数据规范

- Worker Bearer Token 仅允许发往同源 WildString 服务端，严禁透传至 `source_audio_url` 公网 CDN 或跨源重定向目标。
- 不提交音频样本、模型权重（`pretrained/`、`*.safetensors`、`*.ckpt`）或实测临时产物（`runs/`、`*.wav`）。
- 跨平台要求：纯 Python 调度（不新增 `.sh` 依赖），`pathlib.Path` + 显式 `encoding="utf-8"`，SpeechBrain 固定 `local_strategy=LocalStrategy.COPY`，MPS 下跳过 CUDA autocast 并显式释放缓存。

## 4. 提交与交付

- PR 使用 GitHub **Rebase and merge**（`gh pr merge --rebase`），提交信息使用 Conventional Commits（如 `feat(...):`、`fix(...):`、`docs:`、`test:`、`chore:`）。
- 提交说明最后一段不要写 `Co-Authored-By:`，`commit-msg` 钩子会拦截该行。
- 仅将实际运行并通过的命令与测试结果写为已验证；修改协议或配置时同步更新 `docs/worker-protocol-v1.md` 与 `README.md`。
