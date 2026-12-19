# Training and runtime

## From one recording to a profile

1. FFmpeg normalizes the first part of a single shot to a 768 × 1344 canvas at 24 fps. Audio is aligned to the start and converted to mono 16 kHz PCM. The trainer checks duration, energy, the number of faces, face size, framing and mouth movement. These checks cannot establish consent or verify that audio is in sync.
2. MediaPipe landmarks define a face-relative 160 × 96 mouth region. A ridge regression maps patch thumbnails to lip contours. The trainer retains at most 15 seconds of silent body footage for the forward and reverse playback cycle.
3. A convolutional autoencoder learns 32 mouth coordinates. Appearance training includes intensity and gradient losses. Ten prototypes sample open, narrow, round and closed poses from the speaker's own footage.
4. A frozen Whisper Tiny encoder supplies acoustic features. Four small temporal networks predict normalized mouth coordinates using different feature depths. Training uses rolling windows and short prefixes. The appearance and acoustic weights are independent per profile.
5. At runtime a speech guide can increase the weight of vowel prototypes and lip closures. The detail pass compares the decoded shape to the actor's own texture bank. A local mask restores mouth texture. The jaw compositor moves the original chin and shadow together. It excludes chin pixels from the replacement patch.
6. After rendering the neutral loop, training writes a profile manifest and publishes the complete directory with a single rename. The server discovers profiles on reload. Training and playback share a lock in the web service. The standalone CLI is independent, so avoid competing for GPU memory.

## Latency and cancellation

The renderer consumes 640 samples at 16 kHz for each 40 ms frame. The speech track retains 882 samples at 22.05 kHz for playback. A rolling history provides context. The default lookahead setting accepts six packets before the first frame. Replay of a fixed CUDA graph reduces dispatch overhead. Set `AVATAR_CUDA_GRAPH=0` to use eager CUDA execution.

The WebSocket carries an ordered sequence of audio and JPEG pairs. The browser enqueues audio after decoding its matching image. The audio worklet clock determines when to display each image. The frontend checks session identity on delayed callbacks. The server rejects stale sequence numbers, cancels the previous session, closes its model response stream and discards pending frames on interruption. The previous turn never enters conversation history unless playback completed.

Chat sends a local prompt to llama.cpp. Spoken phrases are split as tokens arrive. The first phrase can start before all tokens have arrived. Loading a different profile incurs a new preparation cost. Switching to the background stops playback.

## Speech worker

The optional example adapter uses Piper in a separate process. An alternative worker can be set with `AVATAR_TTS_COMMAND`, a JSON array of program and arguments. Use absolute paths. No shell expansion is performed. Standard input and output carry one UTF-8 JSON object per line. Flush every response and send diagnostic logs to stderr.

1. The studio sends `{"voice":"zh","speed":1.0,"warm":true}`. Load any resources and send `{"done":true}`.
2. With `warm` set to false, send `{"next":true}` to request a phrase. The studio replies with `{"text":"你好。"}` or `{"text":null}` for end of input.
3. Send zero or more `{"pcm":"<base64>"}` records. Each contains exactly 882 little-endian signed int16 samples at 22,050 Hz. An optional `guide` field carries ten pose weights followed by contact probability, RMS energy and high-frequency energy as `[[...],contact,rms,high]`. PCM alone also works.
4. Request further phrases as needed. Flush the remaining audio on end of input and send `{"done":true}`. On failure send an `error` string and then a done record. The client drains cancelled phrases before the next request.

## Observations from a local run

These figures describe single runs on an RTX 4090, Python 3.11, CUDA PyTorch 2.5.1 and six short synthetic clips. Each input was 6.16 seconds before frame-rate normalization. The five standard trainings took 34.51 to 35.94 seconds. The one quick training took 22.92 seconds. Different recordings were used, so this is not a controlled speed comparison.

The browser trial with a new Mandarin profile showed a first frame after 1.78 seconds on profile change and 0.34 seconds for a short response after interruption. Switching voice or loading a model can take longer. A Spanish read-aloud test exported 104 matching audio and video frames. Timing observations do not measure phoneme accuracy or guarantee throughput.

Short recordings can produce poor generalization, repeated textures, visible changes between poses and missed closures. A silent or dubbed recording with inaccurate timing can teach the wrong mapping. The system has no semantic gesture animation or voice identity training.
