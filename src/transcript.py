"""YouTube URL parsing and transcript fetching utilities."""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import (
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
    YouTubeTranscriptApi,
)

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}


def extract_video_id(url_or_id: str) -> str:
    """Extract and validate an 11-character YouTube video ID from a URL or raw ID."""
    candidate = (url_or_id or "").strip()
    if not candidate:
        raise ValueError("Please provide a YouTube video URL or video ID.")

    if _VIDEO_ID_RE.match(candidate):
        return candidate

    parsed = urlparse(candidate)
    host = parsed.netloc.lower()
    if host not in _YOUTUBE_HOSTS:
        raise ValueError(f"Unsupported YouTube URL or invalid video ID: {url_or_id!r}")

    video_id = ""
    path_parts = [part for part in parsed.path.split("/") if part]

    if "youtu.be" in host:
        video_id = path_parts[0] if path_parts else ""
    elif parsed.path == "/watch":
        video_id = parse_qs(parsed.query).get("v", [""])[0]
    elif len(path_parts) >= 2 and path_parts[0] in {"shorts", "embed", "live", "v"}:
        video_id = path_parts[1]

    if not _VIDEO_ID_RE.match(video_id):
        raise ValueError(f"Could not extract a valid YouTube video ID from: {url_or_id!r}")

    return video_id


def fetch_transcript(
    url_or_id: str,
    languages: tuple[str, ...] = ("en",),
) -> tuple[str, str]:
    """Fetch the transcript for a YouTube video and return ``(video_id, raw_text)``."""
    video_id = extract_video_id(url_or_id)
    try:
        fetched = YouTubeTranscriptApi().fetch(video_id, languages=languages)
    except TranscriptsDisabled as exc:
        raise ValueError(
            f"Captions/transcripts are disabled for YouTube video {video_id!r}."
        ) from exc
    except NoTranscriptFound as exc:
        raise ValueError(
            f"No transcript was found in language(s) {languages} for video {video_id!r}."
        ) from exc
    except VideoUnavailable as exc:
        raise ValueError(
            f"YouTube video {video_id!r} is unavailable, private, or removed."
        ) from exc

    segments: list[str] = []
    for item in fetched:
        text = item.text if hasattr(item, "text") else item["text"]
        cleaned = " ".join(str(text).split())
        if cleaned:
            segments.append(cleaned)

    raw_transcript = " ".join(segments).strip()
    if not raw_transcript:
        raise ValueError(f"Transcript for video {video_id!r} is empty.")

    return video_id, raw_transcript
