# Stream Avatar

Train an avatar from one talking-head video. Drive it locally with a microphone, an audio file, streaming speech or interruptible chat.

[![CPU checks](https://github.com/SilentGenesisLab/stream-avatar/actions/workflows/check.yml/badge.svg)](https://github.com/SilentGenesisLab/stream-avatar/actions/workflows/check.yml) · [MIT](LICENSE) · [中文指南](docs/zh.md) · [Architecture](docs/architecture.md)

Use a recording you own or have permission to train on. The browser runs on loopback. Training builds an independent mouth model and an idle loop for each speaker. You can add an avatar without modifying existing ones. Chat keeps generating text while the first phrase is spoken. Sending a new message cancels the previous response.

| Mode | Inputs | Output |
| --- | --- | --- |
| Training | One speaker with synchronized speech | A local profile, silent body loop and model weights |
| Live | Microphone or an audio file | 25 fps target, optional WebM recording |
| Read aloud | Text and a speech backend | Streaming audio and video, optional MP4 and WAV |
| Chat | Text, a speech backend and llama.cpp | Interruptible conversation with idle animation |

The current UI is in Chinese. The included speech adapter supports Mandarin and Mexican Spanish. Your recording supplies mouth appearance, motion and an estimated speaking pace. The synthesized voice comes from the configured TTS engine. This project does **not** clone voices. Body and eye movements follow a loop.

## Quick start

Use Python 3.11, an NVIDIA GPU with a CUDA build of PyTorch, FFmpeg with libx264 on PATH, and Chrome or Edge. Development was tested on Windows with an RTX 4090. Use a fresh virtual environment. The following commands work in PowerShell.

```powershell
git clone https://github.com/SilentGenesisLab/stream-avatar.git
cd stream-avatar
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python studio/assets.py core
python studio/live.py --open
```

For other GPUs choose a compatible [CUDA build of PyTorch](https://pytorch.org/get-started/locally/). Run `python -c "import torch; print(torch.cuda.is_available())"` before training. The core installer fetches [MediaPipe face landmarks](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) and [Whisper Tiny](https://huggingface.co/openai/whisper-tiny) from pinned sources and checks SHA-256 hashes.

1. Open [the training page](http://127.0.0.1:18765/train). With no profiles, the home page goes there automatically.
2. Select a single-person portrait video and enter a display name. Aim for 30–60 seconds with a clear frontal face, distinct vowels, pauses, closed lips, steady light and clean, synchronized speech. Avoid cuts, occlusions and music. The web form accepts up to 512 MB and reads up to 60 seconds. A five-second clip can test the pipeline but limits the available poses.
3. Choose **快速验证** for a first pass or **标准** for longer appearance training. Confirm permission to use the clip and select **开始训练**. The UI reports progress. After completion select **用新人物试播**.
4. Use **音频与麦克风** to test fresh speech. Keep the tab in the foreground. The app uses port 18765 for HTTP and the following port for WebSocket. Pass `--port 18900` to change both. The service supports one active presenter.

The CLI offers the same trainer. New profiles are published with a directory rename after training succeeds. Refresh the studio to discover them.

```sh
python studio/train.py speaker.mp4 --name Demo --preset quick
python studio/train.py other.mp4 --name Studio --preset standard --seconds 60
```

## Optional speech and chat

The core training and audio driver work without the optional packages below. To use the example speech backend, review its licenses and install it separately.

```sh
python -m pip install -r adapters/requirements.txt
python studio/assets.py voices
```

The [Piper](https://github.com/OHF-Voice/piper1-gpl) worker runs in a separate process. It loads [Huayan](https://huggingface.co/rhasspy/piper-voices/tree/main/zh/zh_CN/huayan/medium) and [Ald](https://huggingface.co/rhasspy/piper-voices/tree/main/es/es_MX/ald/medium). See [the worker protocol](docs/architecture.md#speech-worker) to use your own implementation.

For Chat install a CUDA build of [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) including its runtime libraries. We tested build b13522. Place `llama-server` on PATH or set `LLAMA_SERVER` to the executable path. Download the [Qwen3 4B Instruct 2507 Q4_K_M](https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF) model, then start or restart the studio.

```sh
python studio/assets.py chat
python studio/live.py --open
```

With speech and chat configured, the presenter starts in **IDLE**. Press Enter to send and Shift+Enter for a new line. A new message takes over the presenter immediately, including across tabs. Only the last five completed exchanges enter the next prompt. Refresh to clear the conversation.

## Local data

- `data/models/` holds third-party assets. `data/actors/<id>/` contains sensitive derived footage, landmarks and weights. Set `AVATAR_DATA` to use a different data directory.
- `generated/` holds exports. The web trainer removes its temporary upload after normal completion or handled failure. The original file you selected stays on your computer. A forced shutdown can leave temporary files under the data directory.
- Do not expose the loopback studio as a public server. Use trusted recordings and locally trained model directories. Obtain consent and label synthetic output.

## Tests and scope

```sh
python -m unittest discover -s tests -v
python tests/smoke.py
```

Unit tests cover profile publication, interrupted uploads, request validation, chunking and cancellation. The smoke test needs a local profile, downloaded core assets and CUDA. It loads an avatar and renders frames. See the [engineering notes](docs/architecture.md) for limits and timings.

## License

[MIT](LICENSE) covers the original source in this repository. Dependencies, model weights, source recordings, voices and derived media have their own terms. The repository distributes no recordings, trained identities, third-party binaries or pretrained weights. [Piper](https://github.com/OHF-Voice/piper1-gpl) is an optional GPL-3.0-or-later dependency. Review the individual voice cards and datasets for your use case, particularly the [Huayan model card](https://huggingface.co/rhasspy/piper-voices/blob/main/zh/zh_CN/huayan/medium/MODEL_CARD).
