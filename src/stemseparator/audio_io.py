# SPDX-FileCopyrightText: 2026 Raphael Eismann
# SPDX-License-Identifier: GPL-3.0-or-later
"""Read tracks (FLAC, WAV, AIFF) and write clamped 24-bit stems."""

from dataclasses import dataclass
from pathlib import Path

import mutagen
import numpy as np
import soundfile as sf

AUDIO_SUFFIXES = (".flac", ".wav", ".aif", ".aiff")
# Audio formats we recognise but refuse; a folder scan reports these instead of skipping them.
REFUSED_AUDIO_SUFFIXES = (".mp3", ".ogg", ".oga", ".opus", ".m4a", ".aac", ".wma", ".mp4",
                          ".alac", ".ape", ".wv")
ACCEPTED_HEADER_FORMATS = ("WAV", "WAVEX", "RF64", "FLAC", "AIFF")
# Largest value PCM_24 can hold; +1.0 would wrap to negative full scale.
MAX_24BIT = 1.0 - 2.0**-23
HEADROOM_PEAK = 10.0 ** (-0.1 / 20.0)  # -0.1 dBFS, where a lowered set's peak sits


@dataclass(frozen=True)
class Tags:
    title: str = ""
    artist: str = ""
    album: str = ""
    albumartist: str = ""


@dataclass(frozen=True)
class Track:
    path: Path
    audio: np.ndarray  # float32, shape (frames, 2)
    sample_rate: int
    tags: Tags

    @property
    def seconds(self) -> float:
        return len(self.audio) / self.sample_rate


class UndecodableError(Exception):
    """The message is the reason shown to the user."""


def unsupported_format_message(format_name: str) -> str:
    return f"{format_name} is not supported: use FLAC, WAV or AIFF"


def _check_suffix(path: Path) -> None:
    if path.suffix.lower() not in AUDIO_SUFFIXES:
        raise UndecodableError(unsupported_format_message(path.suffix.lstrip(".").upper()))


_ACCEPTED_MAGIC = (b"fLaC", b"RIFF", b"RF64", b"FORM")


def _reject_unaccepted_magic(path: Path) -> None:
    # Checked before sf.info: libsndfile probes unknown bytes as MP3 and
    # prints decoder notes to stderr.
    try:
        with open(path, "rb") as file:
            head = file.read(4)
    except OSError as error:
        raise UndecodableError(f"cannot be read: {error}") from error
    if head in _ACCEPTED_MAGIC:
        return
    if head == b"OggS":
        raise UndecodableError(unsupported_format_message("OGG"))
    if head[:3] == b"ID3" or (len(head) > 1 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0):
        raise UndecodableError(unsupported_format_message("MP3"))
    raise UndecodableError("cannot be decoded: unrecognised audio file")


def _read_header(path: Path):
    _reject_unaccepted_magic(path)
    try:
        return sf.info(path)
    except (sf.LibsndfileError, RuntimeError) as error:
        raise UndecodableError(f"cannot be decoded: {error}") from error


def _check_header(info, channels: tuple[int, ...] = (1, 2)) -> None:
    if info.format not in ACCEPTED_HEADER_FORMATS:
        raise UndecodableError(unsupported_format_message(info.format))
    if info.channels not in channels:
        if channels == (1, 2):
            raise UndecodableError(f"{info.channels} channels: only mono or stereo is supported")
        raise UndecodableError(f"{info.channels} channels: expected "
                               f"{' or '.join(str(count) for count in channels)}")
    if info.frames == 0:
        raise UndecodableError("no audio")


def decode_audio(path: Path) -> tuple[np.ndarray, int]:
    """float32 (frames, 2): mono is duplicated to two channels."""
    try:
        audio, rate = sf.read(path, always_2d=True, dtype="float32")
    except (sf.LibsndfileError, RuntimeError) as error:
        raise UndecodableError(f"cannot be decoded: {error}") from error
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    return audio, rate


def _first_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return _first_text(value[0]) if value else ""
    text = getattr(value, "text", None)
    if text is not None:
        return _first_text(text)
    return str(value).strip()


def _mutagen_tags(path: Path) -> Tags:
    try:
        file = mutagen.File(path)
    except Exception:  # mutagen raises many types on damaged tags
        return Tags()
    if file is None or file.tags is None:
        return Tags()
    tags = file.tags
    if hasattr(tags, "getall"):  # ID3 (WAV, AIFF)
        def frame(name):
            return _first_text(tags.getall(name))
        return Tags(frame("TIT2"), frame("TPE1"), frame("TALB"), frame("TPE2"))
    def comment(name):  # Vorbis comments (FLAC)
        return _first_text(tags.get(name))
    return Tags(comment("title"), comment("artist"), comment("album"), comment("albumartist"))


def _soundfile_tags(path: Path) -> Tags:
    try:
        with sf.SoundFile(path) as file:
            return Tags(
                title=(file.title or "").strip(),
                artist=(file.artist or "").strip(),
                album=(file.album or "").strip(),
            )
    except (sf.LibsndfileError, RuntimeError):
        return Tags()


def read_tags(path: Path) -> Tags:
    primary = _mutagen_tags(path)
    fallback = _soundfile_tags(path)
    return Tags(
        title=primary.title or fallback.title,
        artist=primary.artist or fallback.artist,
        album=primary.album or fallback.album,
        albumartist=primary.albumartist,
    )


def read_info(path: Path, channels: tuple[int, ...] = (1, 2)):
    """The header (soundfile's info) alone, with the same refusals as read_track; `channels` are
    the channel counts taken (the analyze job takes four stereo stems as eight)."""
    path = Path(path)
    _check_suffix(path)
    info = _read_header(path)
    _check_header(info, channels)
    return info


def read_seconds(path: Path) -> float:
    """Length from the header alone, with the same refusals as read_track."""
    info = read_info(path)
    return info.frames / info.samplerate


def read_track(path: Path) -> Track:
    path = Path(path)
    _check_suffix(path)
    _check_header(_read_header(path))
    audio, rate = decode_audio(path)
    return Track(path=path, audio=audio, sample_rate=rate, tags=read_tags(path))


def peak_of(stems: np.ndarray) -> float:
    return float(np.max(np.abs(stems))) if stems.size else 0.0


def lower_to_avoid_clipping(stems: np.ndarray) -> tuple[np.ndarray, float]:
    """All stems of a set times one common factor, so that none exceeds full scale.

    A set whose peak is within full scale comes back unchanged with factor 1. Otherwise the peak
    lands at HEADROOM_PEAK. One factor for every stem keeps their balance, and they still add up
    to the mix times that factor.
    """
    peak = peak_of(stems)
    if peak <= MAX_24BIT:
        return stems, 1.0
    factor = HEADROOM_PEAK / peak
    lowered = (stems * np.float32(factor)).astype(np.float32, copy=False)
    # Never clamp silently: a float32 rounding slip must fail here, not turn into wrapped audio.
    if not peak_of(lowered) <= MAX_24BIT:
        raise ValueError("stems still exceed full scale after lowering")
    return lowered, factor


def write_stem_24bit(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write a 24-bit WAV or FLAC, by the path's suffix. Refuses audio beyond full scale."""
    # libsndfile does not clip float to int, it wraps; so this is a hard stop, not a clamp.
    if not (audio.size == 0 or (float(np.max(audio)) <= MAX_24BIT and float(np.min(audio)) >= -1.0)):
        raise ValueError("audio exceeds full scale; lower_to_avoid_clipping comes first")
    sf.write(path, audio, sample_rate, subtype="PCM_24")
