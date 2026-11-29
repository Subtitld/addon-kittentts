# KittenTTS 2 weights and voices

Powered by KittenML.

The add-on archive holds none of the model. On the first line, the add-on
downloads KittenTTS 2 as converted by the audio.cpp project to its GGUF format,
from [audio-cpp/audio.cpp-gguf](https://huggingface.co/audio-cpp/audio.cpp-gguf)
at the revision `kittentts_addon/pins.json` names, checked by its sha256: one
file, `KittenTTS2-GGUF/kitten-tts2-20261021-tq2_1.gguf` (2.2 GB). It holds:

| Part | From | Licence |
|---|---|---|
| The KittenTTS 2 language model (1.7B parameters, ternary weights), its speaker head and 124 prepared voices | [KittenML/kitten-tts-2](https://huggingface.co/KittenML/kitten-tts-2) | Stellon Labs Community License (below) |
| The S3 meanflow decoder, the HiFT vocoder, the S3 speech tokenizer and the CAMPPlus speaker encoder | [ResembleAI/chatterbox-turbo](https://huggingface.co/ResembleAI/chatterbox-turbo) | MIT, [components/chatterbox-LICENSE](components/chatterbox-LICENSE) |
| The S3 tokenizer's design and original weights | [FunAudioLLM/CosyVoice](https://github.com/FunAudioLLM/CosyVoice) | Apache-2.0, [components/CosyVoice-LICENSE](components/CosyVoice-LICENSE), [components/s3tokenizer-LICENSE](components/s3tokenizer-LICENSE) |
| The speaker model (XVector SincNet) | KittenML's `speaker/`, derived from pyannote | MIT, [components/pyannote-speaker-LICENSE](components/pyannote-speaker-LICENSE) |

KittenML's `kittenml` Python package, from which the model's front end comes,
is under Apache-2.0 ([components/kittenml-LICENSE](components/kittenml-LICENSE)).

## The licence: Stellon Labs Community License

KittenML releases these weights under the
[Stellon Labs Community License](STELLON-LABS-COMMUNITY-LICENSE.md), not an
open-source licence. You accept it when you use them. In short, read the full
text before relying on this summary:

- Research, non-commercial and personal use is free.
- Commercial use (including dubbing for pay) is free only while you and your
  affiliates have less than US$1,000,000 in annual revenue and have received
  less than US$1,000,000 in total funding. Above either, the licence ends and
  you need a separate one from Stellon Labs.
- Commercial users must register with Stellon Labs.
- Use must follow Stellon Labs' Acceptable Use Policy, which is "available by
  contacting" Stellon Labs and is not published.
- You may not use the weights or their output to train or distill another model.
- The licence is revocable, and governed by California law.

"This Stellon Labs Model is licensed under the Stellon Labs Community License,
Copyright © Stellon Labs Inc. All Rights Reserved."

## The voices

KittenML does not say where the built-in voices' reference recordings come
from. Each voice is a recording of 8 to 18 seconds and its transcript, which
the model continues from.

## Cloning

A cloned voice is made on your computer from the clip Subtitld cuts from the
video and the subtitle text spoken in it. Clone only voices you have the right
to use.
