#!/usr/bin/env python3
"""Pin the model file the add-on downloads: kittentts_addon/pins.json.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

KittenTTS 2 as audio.cpp's GGUF, from audio-cpp/audio.cpp-gguf at a pinned
revision: its size and sha256 from the Hugging Face tree at that revision.

    python tools/pin_models.py [--revision SHA] [--file KittenTTS2-GGUF/...gguf]
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

REPO = 'audio-cpp/audio.cpp-gguf'
REVISION = '260c7cdefe0c7508190235869deae079782dd5e4'
FILE = 'KittenTTS2-GGUF/kitten-tts2-20261021-tq2_1.gguf'
OUT = Path(__file__).resolve().parents[1] / 'kittentts_addon' / 'pins.json'


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--revision', default=REVISION)
    parser.add_argument('--file', default=FILE)
    args = parser.parse_args(argv)
    folder = args.file.rsplit('/', 1)[0]
    url = f'https://huggingface.co/api/models/{REPO}/tree/{args.revision}/{folder}'
    with urllib.request.urlopen(url, timeout=60) as response:
        tree = {entry['path']: entry for entry in json.loads(response.read())}
    entry = tree.get(args.file)
    if entry is None or not entry.get('lfs'):
        raise SystemExit(f'{args.file} is not at {args.revision}')
    pins = {'repo': REPO, 'revision': args.revision,
            'files': {'model': {'path': args.file, 'size': entry['size'], 'sha256': entry['lfs']['oid']}}}
    OUT.write_text(json.dumps(pins, indent=1) + '\n', encoding='utf-8')
    print(f'{OUT}: {args.file}, {entry["size"] / 1e9:.2f} GB')
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv[1:]))
