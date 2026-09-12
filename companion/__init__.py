"""Companion: a local voice assistant that remembers.

Everything runs on this machine. Speech in (faster-whisper), speech out
(Kokoro), reasoning (Ollama), long-term memory (SQLite + embeddings),
reminders, screen reading (portal screenshot -> vision model) and
keyboard/mouse control (uinput) with a hard rule: the human's own input
always wins.
"""
__version__ = "0.1.0"
