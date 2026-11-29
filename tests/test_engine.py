"""engine.py: the clip it reads, the audio it writes, and audio.cpp as tools/build_native.py builds it.

Copyright 2026 Subtitld contributors
SPDX-License-Identifier: Apache-2.0

The tests that load audio.cpp need build/assets/audiocpp/ (run
tools/build_native.py first). The tests marked `weights` also need the
model: KITTENTTS_TEST_MODEL names the GGUF file (local runs only, 2.2 GB).
"""

from __future__ import annotations

import array
import os
import sys
import threading
import wave
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from kittentts_addon import download, engine  # noqa: E402

MODEL = (os.environ.get('KITTENTTS_TEST_MODEL') or '').strip()
needs_model = pytest.mark.skipif(not MODEL, reason='KITTENTTS_TEST_MODEL is not set')


def _pcm_wav(path: Path, rate: int, channels: int = 1, seconds: float = 1.0) -> None:
    frames = int(rate * seconds)
    with wave.open(str(path), 'wb') as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(array.array('h', [(i * 37) % 2000 - 1000 for i in range(frames * channels)]).tobytes())


def test_writes_16_bit_and_trims_silence(tmp_path):
    rate = 1000
    samples = array.array('f', [0.0] * 500 + [0.5, -0.5] * 100 + [0.0] * 500)
    trimmed = engine.trim_silence(samples, rate, keep_sec=0.08)
    assert 200 <= len(trimmed) <= 200 + 2 * 80 + 2 * 20
    assert list(engine.trim_silence(array.array('f', [0.0] * 50), rate)) == [0.0] * 50
    out = tmp_path / 'out.wav'
    engine.write_pcm16(out, array.array('f', [0.0, 0.5, -0.5, 1.5, -2.0]), 24000)
    with wave.open(str(out)) as clip:
        assert (clip.getframerate(), clip.getsampwidth(), clip.getnchannels()) == (24000, 2, 1)
        assert list(array.array('h', clip.readframes(5))) == [0, 16383, -16383, 32767, -32767]


def test_reads_subtitlds_own_clips_without_ffmpeg(tmp_path, monkeypatch):
    clip = tmp_path / 'clip.wav'
    _pcm_wav(clip, 16000)
    monkeypatch.setattr(engine, '_find_ffmpeg', lambda: None)
    read = engine.reference_samples(clip)
    assert (read.frames, read.rate, read.channels) == (16000, 16000, 1)
    assert read.samples[1] == pytest.approx((37 % 2000 - 1000) / 32768)
    # Any 16-bit WAV, as it is: audio.cpp resamples and mixes down itself.
    stereo = tmp_path / 'stereo.wav'
    _pcm_wav(stereo, 44100, channels=2)
    read = engine.reference_samples(stereo)
    assert (read.frames, read.rate, read.channels) == (44100, 44100, 2)


def test_other_clips_need_ffmpeg_and_short_ones_are_refused(tmp_path, monkeypatch):
    clip = tmp_path / 'clip.mp3'
    clip.write_bytes(b'ID3 not a wav')
    monkeypatch.setattr(engine, '_find_ffmpeg', lambda: None)
    with pytest.raises(engine.UnreadableReference, match='ffmpeg'):
        engine.reference_samples(clip)
    short = tmp_path / 'short.wav'
    _pcm_wav(short, 16000, seconds=0.2)
    with pytest.raises(engine.UnreadableReference, match='half a second'):
        engine.reference_samples(short)


def test_a_clone_needs_its_transcript(tmp_path):
    clip = tmp_path / 'clip.wav'
    _pcm_wav(clip, 16000)
    with pytest.raises(engine.UnreadableReference, match='transcript'):
        engine.synthesize('Hello.', tmp_path / 'out.wav', reference=clip, transcript='  ')


def test_the_model_goes_to_the_hosts_model_cache_and_the_old_files_go(monkeypatch, tmp_path):
    monkeypatch.setenv('SUBTITLD_MODELS_DIR', str(tmp_path))
    assert engine.model_path() == tmp_path / 'kittentts' / engine.revision() / 'KittenTTS2-GGUF' / \
        'kitten-tts2-20261021-tq2_1.gguf'
    assert engine.base_pins() == [engine.pins()['files']['model']] and engine.clone_pins() == []
    for name in engine.OLD_FOLDERS:
        (tmp_path / 'kittentts' / name).mkdir(parents=True)
        (tmp_path / 'kittentts' / name / 'x').write_bytes(b'x')
    engine.model_path().parent.mkdir(parents=True)
    assert sorted(p.name for p in engine.retire_old_files()) == sorted(engine.OLD_FOLDERS)
    assert engine.model_path().parent.is_dir() and engine.retire_old_files() == []
    assert download.cache_root() == tmp_path / 'kittentts'


def test_threads():
    assert 1 <= engine.default_threads() <= 8


needs_library = pytest.mark.skipif(
    not (engine.runtime_dir() / engine.LIBRARY.get(sys.platform, engine.LIBRARY['linux'])).is_file(),
    reason='no audio.cpp; run tools/build_native.py')


@needs_library
def test_the_library_has_kitten_tts2():
    engine.load_library()
    assert engine.runtime_version().startswith('audio.cpp 0.9.5 (C ABI 0.')
    assert 'kitten_tts2' in engine.families()


def test_a_missing_library_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(engine, '_lib', None)
    monkeypatch.setenv('KITTENTTS_AUDIOCPP_DIR', str(tmp_path))
    with pytest.raises(engine.EngineError, match='missing'):
        engine.load_library()


@pytest.mark.weights
@needs_model
def test_speaks_a_built_in_voice_and_clones_it(tmp_path, monkeypatch):
    monkeypatch.setattr(engine, 'model_path', lambda: Path(MODEL))
    out = tmp_path / 'line.wav'
    speech = engine.synthesize('We leave at dawn.', out, voice='Bruno', seed=3)
    assert speech.sample_rate == 24000 and 0.6 < speech.duration_sec < 4
    clone = tmp_path / 'clone.wav'
    ref = tmp_path / 'ref.wav'
    with wave.open(str(out)) as line:
        pcm = array.array('h', line.readframes(line.getnframes()))
    with wave.open(str(ref), 'wb') as clip:  # down to 16 kHz by dropping every third sample
        clip.setnchannels(1)
        clip.setsampwidth(2)
        clip.setframerate(16000)
        clip.writeframes(array.array('h', (s for i, s in enumerate(pcm) if i % 3 != 2)).tobytes())
    speech = engine.synthesize('Still here.', clone, reference=ref, transcript='We leave at dawn.', seed=3)
    assert speech.duration_sec > 0.3
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(engine.Cancelled):
        engine.synthesize('Never spoken.', tmp_path / 'never.wav', voice='Bruno', cancel=cancel)
    assert not (tmp_path / 'never.wav').exists()
