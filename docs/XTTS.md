# Local XTTS-v2 in Dubber

Dubber can use **Coqui XTTS-v2** as a local Czech TTS provider while keeping the existing OpenAI text workflow and video export.

## Architecture

The main Dubber environment does **not** install PyTorch or Coqui TTS.

Local speech runs in a separate environment:

```text
%LOCALAPPDATA%\Dubber\xtts\
├── .venv\
├── tts\
├── huggingface\
├── voices\
└── model_ready.json
```

This avoids dependency conflicts with PySide6/OpenAI/PyInstaller and keeps the regular Dubber EXE small.

The main process starts a persistent `xtts_worker.py` subprocess for one render batch. The worker:

- loads XTTS-v2 only once,
- keeps the selected device for the batch,
- caches speaker conditioning embeddings in memory by voice profile/reference hash,
- receives exact Czech dialogue text over a local JSON-lines pipe,
- writes one 24 kHz WAV per dialogue,
- never changes or sanitizes the supplied dialogue text.

## License

The maintained **coqui-tts** Python code is MPL-2.0.

The **XTTS-v2 model weights and their outputs use the Coqui Public Model License (CPML)**. The CPML allows non-commercial use only.

For that reason:

- Dubber does not bundle XTTS-v2 weights.
- The GUI requires explicit CPML acknowledgement before the model download.
- The model is downloaded into the user's local Dubber data directory.
- Do not use XTTS-v2 or its output commercially unless you have a separate valid license permitting that use.

License: https://coqui.ai/cpml.txt

## Hardware

Primary supported mode for this Dubber integration is **CPU**.

Target machine:

- Intel Xeon E5-2680 v4
- 32 GB RAM
- NVIDIA Quadro K2200 4 GB

The Quadro K2200 is an old Maxwell GPU. Dubber therefore treats CPU as the safe default.

`Auto` selects CUDA only when:

1. the installed PyTorch build reports CUDA as available, and
2. the detected GPU has at least 6 GB VRAM.

Otherwise it uses CPU.

Explicit CUDA installation uses the PyTorch 2.8 CUDA 12.6 wheel because newer CUDA build families have dropped older GPU architectures. CUDA remains an advanced/optional mode and is not expected to be useful on the K2200.

## Installing from the GUI

1. Open **Vstupy a nastavení**.
2. Set **XTTS data / model** or keep the default.
3. Select **CPU** or **Auto**.
4. Check the CPML acknowledgement box.
5. Click **Instalovat / stáhnout XTTS-v2**.

The managed installer:

1. creates an isolated compatible Python 3.10–3.14 x64 venv,
2. installs the selected PyTorch backend,
3. installs `coqui-tts==0.28.0`,
4. downloads XTTS-v2 (roughly 2.1 GB of model files),
5. loads the model once to verify it,
6. writes `model_ready.json`.

A local **64-bit Python 3.10–3.14** installation is required to create the XTTS virtual environment. When Dubber is run from source, it first reuses the compatible base Python behind the existing Dubber venv; otherwise it discovers a supported version through the Windows Python launcher. The main Dubber EXE itself does not bundle Python for XTTS. All venv/package/model commands are still launched from the GUI; ordinary use does not require running them manually.

## Voice profiles

Choose **Přidat WAV…** and select a clean voice reference.

Recommended reference:

- WAV input (Dubber normalizes it to mono PCM 24 kHz),
- one speaker,
- little/no background noise,
- at least ~3 seconds,
- preferably 6–10 seconds of clear speech.

Dubber copies the selected reference into its XTTS data directory and stores a profile containing:

- profile name,
- local reference path,
- SHA-256 reference fingerprint,
- speed,
- temperature,
- top-p,
- top-k.

The reference fingerprint is part of the TTS cache key.

The scenario table has an **XTTS profil** column. Empty / `(výchozí)` uses the global selected profile. A different profile can be selected per dialogue.

## Subtitle source priority

- **CZ SRT only:** supported; exact Czech text and timing are authoritative.
- **EN SRT only:** supported; OpenAI translates/rephrases to Czech while targeting most of the original speech duration.
- **CZ + EN:** CZ remains authoritative; EN is optional semantic context.
- **Neither:** preparation stops with an input error.

## Provider modes

### Local XTTS-v2

Pipeline:

```text
approved Czech text
→ XTTS-v2 (cs)
→ raw WAV
→ edge-silence trim
→ duration measurement
→ optional native XTTS speed retry
→ optional small FFmpeg atempo correction
→ existing Dubber WAV assembly
→ existing dual-audio MP4 mux
```

## Persistent TTS cache

Raw provider output is cached below:

```text
%LOCALAPPDATA%\Dubber\cache\tts
```

The cache key contains the properties that can change the generated audio, including:

- exact dialogue text,
- XTTS/model + Dubber inference revision,
- XTTS profile,
- reference WAV SHA-256,
- language,
- native XTTS speed and profile parameters.

Changing one dialogue therefore regenerates only that dialogue. A manually forced regeneration bypasses the cache for the selected segment only.

Post-processing is not stored as the expensive source cache. This allows future timing changes to reuse the provider-generated WAV.

## Cancellation and partial work

**Přerušit** sets a cancellation request.

For XTTS, Dubber can terminate the worker process while waiting for a local generation. Completed raw dialogue WAV files already stored in the persistent cache remain reusable.

The project JSON is updated after each segment. If a segment fails, its diagnostic fields include:

- `generation_error`,
- `tts_model_used`,
- `cache_key`,
- `cache_hit`,
- `generation_seconds`.

A failed segment is left silent in a preview export and can be selected in the scenario table and regenerated later.

## Czech dubbing quality and pacing

Dubber uses a conservative XTTS dubbing preset for profiles created with older builds:

- temperature: `0.65`
- repetition penalty: `4.0`
- length penalty: `1.0`
- top-p: `0.80`
- top-k: `40`
- global dubbing speed: `1.08×`

The repetition penalty helps reduce repeated/noisy tails and abnormally long pauses. Dubber calibrates the native XTTS speed iteratively, but deliberately refuses to slow below `0.90×` because stronger slowdown produced unnatural stretched Czech speech.

When **Zkrátit jen nepřirozeně dlouhé vnitřní pauzy XTTS** is enabled, Dubber shortens only silence periods longer than about 280 ms, keeping roughly 120 ms of pause. Ordinary short gaps between words are not removed. A short fade is also applied at the generated tail to soften decoder clicks/noisy endings.

Dubber treats the subtitle interval as the source speaker's speech window. XTTS speed is no longer used as a precise duration controller: short takes keep their spoken samples unchanged and Dubber expands only detected low-energy gaps according to pauses measured in the original audio inside the same SRT window. Long takes may still receive one modest native-speed retry and a final FFmpeg speed-up. If the Czech text remains lexically shorter after pause transfer, the remainder stays silent and the segment is flagged.

## Loudness matching and mixed soundtrack

After all segment timing is complete, Dubber builds one clean Czech WAV and measures loudness from **active speech frames only** inside the subtitle windows:

1. concatenate the original audio inside all active SRT windows,
2. concatenate the Czech dub inside the same windows,
3. measure integrated LUFS for both,
4. apply one transparent gain correction to the full Czech track, capped to ±6 dB,
5. keep a limiter below clipping.

This avoids comparing the Czech voice against long silent/background-only portions of the movie.

When **CZ mix** is enabled, Dubber creates a deterministic SRT-window mix: the original track is attenuated by about 20 dB during each speech window, the Czech dub is mixed about +3 dB above its clean-track level, and the original remains untouched outside those windows. This preserves the original environment but does not fully remove the English voice; true dialogue removal would require source separation such as Demucs/UVR.

## Performance log

Each completed dialogue logs at least:

- text length,
- target time window,
- XTTS model,
- CPU/CUDA device,
- generated WAV duration,
- generation time,
- cache HIT/MISS,

CPU XTTS can be much slower than real time on older CPUs. Persistent cache is therefore enabled by default.

If final synchronization would require FFmpeg `atempo` above the configurable warning threshold (default **1.50×**), Dubber logs and stores a timing warning instead of silently hiding the quality risk.

## Test voice

Use **Test hlasu** after installing XTTS and selecting a profile.

A test WAV is generated into the system temporary directory and its path and generation time are shown in the log.

## Real XTTS integration tests

Normal CI does not download a multi-gigabyte model. Unit tests mock the local worker.

To run the real tests on the target Windows PC, set:

```bat
set RUN_DUBBER_XTTS_INTEGRATION=1
set DUBBER_XTTS_REFERENCE_WAV=C:\path\voice.wav
set DUBBER_XTTS_DEVICE=cpu
.venv\Scripts\python.exe -m pytest -m xtts_integration -q
```

Optional separate male/female references:

```bat
set DUBBER_XTTS_FEMALE_WAV=C:\path\female.wav
set DUBBER_XTTS_MALE_WAV=C:\path\male.wav
```

The integration test contains ordinary, vulgar, and an exact explicit test line previously supplied for Dubber testing. Those strings are not rewritten by the test.


## XTTS-only voice architecture

OpenAI Realtime/Speech TTS and legacy voice fallback are no longer part of Dubber. This removes the content-refusal path from voice rendering and also removes the WebSocket runtime dependency.

For timing, Dubber prefers re-generating XTTS with a calibrated native speed. It does not slow an already generated short WAV with FFmpeg. A take that remains short after calibration is kept natural and the remaining subtitle window stays silent.


## Optional Czech timing-aware text adaptation

Exact Czech SRT remains available as a fully local mode. When timing-aware Czech adaptation is enabled, OpenAI is used only as a text editor after the first local XTTS take has been measured.

The adaptation trigger now focuses on takes below roughly 80% of the SRT speech window. The original local XTTS take remains a valid candidate and an adapted wording is accepted only if its measured render is actually closer to the target. One additional text adaptation may be attempted if the first rewrite remains badly short. Overlong takes are not text-rewritten; they are handled with modest native speed and final atempo instead. OpenAI receives the authoritative original Czech subtitle, current Czech wording, optional English context, measured XTTS duration, and target duration.

This is designed for subtitle translations that are semantically correct but too compressed to serve directly as a dubbing script.

## Deterministic XTTS sampling and source rhythm

Dubber inference revision 4 seeds XTTS deterministically from the exact dialogue text and voice-profile reference hash. Re-generating the same text/profile therefore starts from the same random state.

For short takes, Dubber extracts the original SRT audio window as mono PCM, detects low-energy phrase/word gaps with an adaptive threshold, detects corresponding low-energy gaps in the Czech take, and expands only those Czech gaps toward the source pause budget. Spoken samples themselves are not slowed by this step.
