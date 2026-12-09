# KittenTTS 2 add-on for Subtitld

Offline **text-to-speech and voice cloning** for
[Subtitld](https://github.com/Subtitld/subtitld), powered by KittenML's
[KittenTTS 2](https://huggingface.co/KittenML/kitten-tts-2), run by
[audio.cpp](https://github.com/0xShug0/audio.cpp), a ggml runtime that runs the
whole model natively. On Linux, macOS, Windows and Haiku.

Powered by KittenML.

- Serves the `tts.synthesize` task over Subtitld's add-on protocol.
- **The speaker's own voice.** The add-on clones the speaker from the clip
  Subtitld cuts from the video, and speaks the translated line in that voice,
  in another language too.
- **16 languages, 115 built-in voices.** English (50 voices), Spanish, French,
  German, Italian, Portuguese, Russian, Chinese, Japanese, Korean, Arabic,
  Hindi, Turkish, Dutch, Polish and Indonesian, at 24 kHz.
- **CPU only.** On a laptop CPU (i7-13700T), a second of speech takes about
  1.5 seconds to make, with about 3.2 GB of memory (3.6 GB when cloning). No
  GPU, and no Python packages beyond the standard library.
- **Offline after the first line.** The model, 2.2 GB, downloads on the first
  line. After that nothing leaves the machine: no telemetry, no account.

## The licence of the weights: read this first

The add-on itself is Apache-2.0, and everything in its archive is MIT,
Apache-2.0, BSD or similar. **The KittenTTS 2 weights are not.** The add-on
downloads them from KittenML's repository on your computer, and they are under
the [Stellon Labs Community License](THIRD_PARTY_LICENSES/models/STELLON-LABS-COMMUNITY-LICENSE.md),
which you accept by using them. In short:

- Research, non-commercial and personal use is free.
- Commercial use, dubbing for pay included, is free only while you and your
  affiliates have **less than US$1,000,000 in annual revenue and less than
  US$1,000,000 in total funding**, and you must register with Stellon Labs.
  Above either amount, you need a separate licence from Stellon Labs.
- Use must follow Stellon Labs' Acceptable Use Policy, which is not published
  ("available by contacting us").
- The weights and their output may not be used to train or distill another model.
- The licence is revocable.

This is a summary, not legal advice: read the licence itself before using the
add-on for paid work. Where the terms do not suit you, VoxCPM2 (Apache-2.0)
also clones voices, and Piper, Kokoro and Pocket TTS have permissive built-in
voices.

## Cloning

Pick **Speaker's own voice (cloned from the video)** for a speaker, and turn on
the original voice for them in Subtitld. Subtitld sends a clip of the speaker
and the subtitle text spoken in it, and KittenTTS 2 continues from the clip.
The text is required: a clone without it is refused with a message saying so.
Up to 26.10.1, with KittenML's own runtime, the timbre alone could be cloned
too (the "Clone the timbre only" setting); audio.cpp's KittenTTS 2 always
needs the transcript, so that setting is gone. Clone only voices you have the
right to use.

## Built-in voices

KittenTTS 2 voices carry their language: each is a recording and its
transcript, and the model continues in its accent. So each voice is listed for
its own language, and an English voice reading Portuguese sounds English.
English has 50 voices, among them Bella, Jasper, Luna, Bruno, Rosie, Hugo,
Kiki and Leo (KittenTTS 0.8's), and characters like Marcus (smooth radio DJ)
or Victoria (regal narrator). The other languages have 2 to 7 each, one of
them named after the language (Portuguese, Spanish...), which KittenML
describes as its main voice. KittenML does not say where the voices'
recordings come from.

Chinese starts with the voice News CCTV rather than the one named Chinese: in
a test under 26.10.1, the voice named Chinese fell into silence on 3 lines of 6,
and the other three Chinese voices on none.

The model often opens or closes a line with up to a second and a half of near
silence or a breath. The add-on trims it to a tenth of a second on each side,
so the speech starts where Subtitld places the line.

Up to 26.10.1, KittenML's runtime normalized English numbers, dates and
abbreviations before speaking. The add-on now hands the text to audio.cpp as
written, so write them out in words if they come out wrong.

## Options

Set these in **Settings ▸ Add-ons ▸ KittenTTS 2 ▸ Configure**.

| Option | Default | Env var | Notes |
|--------|---------|---------|-------|
| Delivery | Stable | `KITTENTTS_PRESET` | `stable` or `expressive` (livelier, less predictable). |
| CPU threads | 0 (automatic) | `KITTENTTS_THREADS` | 0 picks the performance cores of a hybrid CPU, else one per core, at most 8. |
| Fallback reference clip | — | `KITTENTTS_VOICE_REF_AUDIO` | For the clone when Subtitld sends no clip. WAV preferred; other formats need ffmpeg. |
| Fallback reference transcript | — | `KITTENTTS_VOICE_REF_TEXT` | The words spoken in the fallback clip; the clone needs them. |

## Requirements

- A 64-bit CPU: x86-64 (ggml picks the best code for the processor), or Apple Silicon.
- About 4 GB of free memory, and 2.6 GB of disk for the model file.
- Linux (glibc 2.28 or newer), macOS 13.3 or newer on Apple Silicon,
  Windows 10/11, or Haiku R1/beta5 or newer (x86-64).

## How it works

| Piece | What it does | Licence |
|---|---|---|
| [audio.cpp](https://github.com/0xShug0/audio.cpp) | runs KittenTTS 2: the Qwen3 language model, the S3 meanflow decoder, HiFT, the S3 tokenizer and the speaker encoders, on ggml; built by `tools/build_native.py` with only KittenTTS 2 in | Apache-2.0 (ggml, cJSON, libyaml: MIT) |
| KittenTTS 2, as audio.cpp's GGUF | downloaded from [audio-cpp/audio.cpp-gguf](https://huggingface.co/audio-cpp/audio.cpp-gguf), pinned by revision and sha256 (see [THIRD_PARTY_LICENSES/models](THIRD_PARTY_LICENSES/models/README.md)) | Stellon Labs Community License; components MIT and Apache-2.0 |

The add-on never redistributes KittenML's weights. Up to 26.10.1 the add-on
ran KittenML's own C++ runtime with LibTorch and a reference encoder of its own,
and downloaded 2.2 GB of KittenML's files; those are removed from the model
cache once the new model has downloaded.

## Building

```
python -m venv .venv && . .venv/bin/activate
pip install -e '.[build,dev]'
python tools/build_native.py        # audio.cpp; Linux releases: tools/build_linux.sh
pytest                              # KITTENTTS_TEST_MODEL=.../kitten-tts2-20261021-tq2_1.gguf for the model tests
pyinstaller pyinstaller.spec --noconfirm
dist/kittentts-addon/kittentts-addon --self-test
```

`tools/pin_models.py` pins the GGUF, and `tools/regen_voices.py` regenerates
the voice list from KittenML's repository. `.github/workflows/release.yml`
builds and tests the Linux, macOS and Windows archives and publishes them on a
`v*` tag; the Haiku archive is built on Haiku (`tools/build_haiku.py`).

## Licence

The add-on's own code is under the Apache License 2.0 (`LICENSE`). Each
release archive lists every bundled component and its licence in
`THIRD_PARTY_LICENSES/README.md`.
