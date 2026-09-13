"""Nova on your phone through Discord.

Runs inside the daemon (own thread, own asyncio loop) when `discord_token`
is set. Same brain, same memory, same conversation as the laptop:

  text     a DM, or a message in any channel of a server the bot is in, from
           the paired owner -> daemon.on_utterance(..., speak=False) -> reply
  voice    when the owner sits in a voice channel of that server, the bot
           joins, listens (own VAD + the shared Whisper), answers with Kokoro
           into the channel. iOS keeps a Discord call alive with the screen
           locked, which is what makes this feel like a live assistant.
  DMs      background announcements (reminders, finished videos) also land in
           the owner's DMs, so they reach the phone.

Pairing: `ai discord pair` prints a code; the owner DMs it to the bot once.
Only the paired user id is ever listened to.
"""
from __future__ import annotations

import asyncio
import logging
import secrets
import threading
import time
from typing import Optional

import numpy as np

try:
    import discord                      # discord.py fork with DAVE (E2EE voice) via discord-ext-voice-recv
    from discord.ext import voice_recv
except ImportError:                     # the bridge is optional; the daemon must still start
    discord = None
    voice_recv = None

log = logging.getLogger("companion.discord")

DISCORD_RATE = 48000          # what Discord sends and expects: 48 kHz, 16-bit, stereo
FRAME_BYTES = 3840            # 20 ms of that
VAD_FRAME = 512               # silero frame at 16 kHz
MAX_MSG = 1900


def _to_16k_mono(pcm48_stereo: bytes) -> np.ndarray:
    x = np.frombuffer(pcm48_stereo, dtype="<i2").astype(np.float32) / 32768.0
    if x.size % 2:
        x = x[:-1]
    mono = x.reshape(-1, 2).mean(axis=1)
    n = (mono.size // 3) * 3
    return mono[:n].reshape(-1, 3).mean(axis=1)          # 48k -> 16k; averaging is a fair low-pass for speech


def _to_discord(audio24k: np.ndarray) -> bytes:
    """Kokoro's 24 kHz mono float -> 48 kHz stereo int16."""
    from scipy.signal import resample_poly
    up = resample_poly(audio24k.astype(np.float32), 2, 1)
    pcm = (np.clip(up, -1.0, 1.0) * 32767.0).astype("<i2")
    return np.repeat(pcm, 2).tobytes()


class _Listener:
    """Per-user endpointing: VAD over 16 kHz frames, utterance ends after
    `tail_ms` of silence; then Whisper, then a turn. One per voice session."""

    def __init__(self, bridge: "DiscordBridge") -> None:
        from .speech import Vad
        self.bridge = bridge
        self.vad = Vad(bridge.daemon.cfg.vad_threshold)      # own state, never shared with the mic loop
        self.buf = np.zeros(0, dtype=np.float32)               # 16 kHz samples not yet framed
        self.utt: list = []
        self.speaking = False
        self.last_voice = 0.0
        self.lock = threading.Lock()

    def feed(self, pcm48: bytes) -> None:
        if self.bridge.playing.is_set():
            return                                             # no barge-in from the phone for now: keep it simple
        with self.lock:
            self.buf = np.concatenate([self.buf, _to_16k_mono(pcm48)])
            while self.buf.size >= VAD_FRAME:
                frame, self.buf = self.buf[:VAD_FRAME], self.buf[VAD_FRAME:]
                voiced = self.vad.is_speech((np.clip(frame, -1, 1) * 32767).astype("<i2").tobytes())
                now = time.monotonic()
                if voiced:
                    if not self.speaking:
                        self.speaking = True; self.utt = []
                    self.last_voice = now
                if self.speaking:
                    self.utt.append(frame)
                    if not voiced and now - self.last_voice > self.bridge.daemon.cfg.end_silence_ms / 1000.0:
                        audio = np.concatenate(self.utt); self.utt = []; self.speaking = False
                        self.vad.reset()
                        if audio.size >= 16000 * 0.4:
                            self.bridge.pool_submit(self.bridge.handle_speech, audio)

    def tick(self) -> None:
        """Called every ~200 ms: Discord stops sending packets in silence, so
        an utterance can end without a single unvoiced frame arriving."""
        with self.lock:
            if self.speaking and time.monotonic() - self.last_voice > self.bridge.daemon.cfg.end_silence_ms / 1000.0 + 0.2:
                audio = np.concatenate(self.utt) if self.utt else np.zeros(0, dtype=np.float32)
                self.utt = []; self.speaking = False; self.vad.reset()
                if audio.size >= 16000 * 0.4:
                    self.bridge.pool_submit(self.bridge.handle_speech, audio)


class DiscordBridge:
    def __init__(self, daemon) -> None:
        self.daemon = daemon
        self.cfg = daemon.cfg
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.client = None
        self.vc = None
        self.listener: Optional[_Listener] = None
        self.playing = threading.Event()
        self.pair_code: Optional[str] = None
        self.pair_expires = 0.0
        self.connected = False
        self.last_channel = None          # where the last text came from: replies + announcements go there
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    # ------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if not self.cfg.discord_token or self._thread:
            return
        if discord is None:
            log.warning("discord bridge: discord.py / discord-ext-voice-recv not installed"); return
        self._thread = threading.Thread(target=self._run, name="discord-bridge", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self.loop and self.client:
            try:
                asyncio.run_coroutine_threadsafe(self.client.close(), self.loop).result(timeout=5)
            except Exception:
                pass

    def status(self) -> dict:
        return {"enabled": bool(self.cfg.discord_token), "connected": self.connected,
                "owner": self.cfg.discord_owner_id or None, "voice": bool(self.vc and self.vc.is_connected()),
                "user": str(self.client.user) if self.client and self.client.user else None}

    def new_pair_code(self) -> str:
        self.pair_code = f"{secrets.randbelow(900000) + 100000}"
        self.pair_expires = time.time() + 600
        return self.pair_code

    def pool_submit(self, fn, *args) -> None:
        threading.Thread(target=fn, args=args, daemon=True).start()

    def _run(self) -> None:
        intents = discord.Intents.default()
        intents.message_content = True
        intents.members = False
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.client = discord.Client(intents=intents)
        bridge = self

        @self.client.event
        async def on_ready():
            bridge.connected = True
            log.info("discord: connected as %s (owner %s)", bridge.client.user, bridge.cfg.discord_owner_id or "not paired")
            bridge.loop.create_task(bridge._voice_watch())
            bridge.loop.create_task(bridge._ticker())

        @self.client.event
        async def on_disconnect():
            bridge.connected = False

        @self.client.event
        async def on_message(message):
            await bridge._on_message(message)

        @self.client.event
        async def on_voice_state_update(member, before, after):
            await bridge._maybe_join(member, after)

        try:
            self.loop.run_until_complete(self.client.start(self.cfg.discord_token))
        except Exception as exc:
            log.error("discord bridge stopped: %s", exc)
        finally:
            self.connected = False

    # ------------------------------------------------------------ text
    def _is_owner(self, user) -> bool:
        return bool(self.cfg.discord_owner_id) and str(user.id) == str(self.cfg.discord_owner_id)

    async def _on_message(self, message) -> None:
        if message.author == self.client.user or message.author.bot:
            return
        text = (message.content or "").strip()
        if not text:
            return
        # pairing: a 6-digit code in a DM while a code is active
        if not self._is_owner(message.author):
            if (isinstance(message.channel, discord.DMChannel) and self.pair_code and text == self.pair_code
                    and time.time() < self.pair_expires):
                self.cfg.discord_owner_id = str(message.author.id); self.cfg.save()
                self.pair_code = None
                log.info("discord: paired with %s (%s)", message.author, message.author.id)
                await message.channel.send(f"Paired. I'm {self.cfg.name} - talk to me here, or join a voice channel and I'll come.")
            return
        self.last_channel = message.channel
        async with message.channel.typing():
            reply = await self.loop.run_in_executor(None, self._turn, text)
        for chunk in self._chunks(reply or "(no reply)"):
            await message.channel.send(chunk)

    def _turn(self, text: str) -> str:
        try:
            return self.daemon.on_utterance(text, source="remote") or ""
        except Exception as exc:
            log.exception("discord turn failed")
            return f"(error: {exc})"

    @staticmethod
    def _chunks(text: str):
        while text:
            yield text[:MAX_MSG]; text = text[MAX_MSG:]

    def announce(self, text: str) -> None:
        """Background news (reminders, finished jobs) -> the owner's DMs."""
        if not (self.connected and self.cfg.discord_owner_id and self.loop):
            return
        async def _send():
            try:
                user = await self.client.fetch_user(int(self.cfg.discord_owner_id))
                await user.send(text[:MAX_MSG])
            except Exception as exc:
                log.warning("discord announce failed: %s", exc)
        asyncio.run_coroutine_threadsafe(_send(), self.loop)

    # ------------------------------------------------------------ voice
    async def _voice_watch(self) -> None:
        """On connect: if the owner is already sitting in a voice channel, join it."""
        if not self.cfg.discord_owner_id:
            return
        for guild in self.client.guilds:
            for ch in guild.voice_channels:
                for m in ch.members:
                    if self._is_owner(m):
                        await self._join(ch)
                        return

    async def _maybe_join(self, member, after) -> None:
        if not self._is_owner(member):
            return
        if after.channel is None:
            await self._leave()
        elif self.vc is None or self.vc.channel != after.channel:
            await self._join(after.channel)

    async def _join(self, channel) -> None:
        try:
            await self._leave()
            self.vc = await channel.connect(cls=voice_recv.VoiceRecvClient)
            self.listener = _Listener(self)
            bridge = self

            class Sink(voice_recv.AudioSink):
                def wants_opus(self) -> bool:
                    return False
                def write(self, user, data):
                    if user is not None and bridge._is_owner(user) and bridge.listener and data.pcm:
                        bridge.listener.feed(data.pcm)
                def cleanup(self):
                    pass

            self.vc.listen(Sink())
            log.info("discord: joined voice channel %s (dave_ready=%s)", channel, getattr(self.vc, "dave_ready", None))
            await self._say_async(f"{self.cfg.name} here.")
        except Exception as exc:
            log.warning("discord: could not join voice: %s", exc)
            self.vc = None

    async def _leave(self) -> None:
        vc, self.vc = self.vc, None
        self.listener = None
        if vc:
            try:
                if vc.is_listening():
                    vc.stop_listening()
                await vc.disconnect(force=True)
            except Exception:
                pass

    async def _ticker(self) -> None:
        while not self._stop.is_set():
            await asyncio.sleep(0.2)
            if self.listener:
                try:
                    self.listener.tick()
                except Exception as exc:
                    log.warning("discord listener tick: %s", exc)

    def handle_speech(self, audio16k: np.ndarray) -> None:
        """Worker thread: transcribe, think, speak back into the channel."""
        d = self.daemon
        try:
            d._ensure_loaded()
            text, nsp, lp = d.speech.stt.transcribe_scored(audio16k)
            words = text.split()
            if not text or nsp > 0.7 or lp < -1.3 or (len(words) <= 2 and (nsp > 0.4 or lp < -0.8)):
                return
            log.info("discord heard: %s", text)
            reply = d.on_utterance(text, source="remote") or ""
            if reply:
                self.say(reply)
        except Exception as exc:
            log.exception("discord speech turn failed: %s", exc)

    def say(self, text: str) -> None:
        if not (self.vc and self.vc.is_connected()):
            return
        fut = asyncio.run_coroutine_threadsafe(self._say_async(text), self.loop)
        try:
            fut.result(timeout=300)
        except Exception as exc:
            log.warning("discord say failed: %s", exc)

    async def _say_async(self, text: str) -> None:
        from .speaker import clean_for_speech
        text = clean_for_speech(text)
        if not text.strip() or not (self.vc and self.vc.is_connected()):
            return
        source = _StreamSource()
        tts = self.daemon.speech.tts
        voice, speed = self.cfg.voice, self.cfg.speed

        def synth():
            try:
                for chunk in tts.synth(text, voice, speed):
                    source.push(_to_discord(chunk))
            except Exception as exc:
                log.warning("discord tts: %s", exc)
            finally:
                source.finish()
        self.playing.set()
        threading.Thread(target=synth, daemon=True).start()
        done = asyncio.Event()
        loop = self.loop

        def after(err):
            loop.call_soon_threadsafe(done.set)
        try:
            if self.vc.is_playing():
                self.vc.stop_playing()
            self.vc.play(source, after=after)
            await done.wait()
        finally:
            self.playing.clear()


class _StreamSource(discord.AudioSource if discord else object):
    """discord.AudioSource fed from another thread: 20 ms frames, silence
    while the synthesizer is still working, end when finished and drained."""

    def __init__(self) -> None:
        self.buf = bytearray()
        self.lock = threading.Lock()
        self.finished = False

    def push(self, data: bytes) -> None:
        with self.lock:
            self.buf += data

    def finish(self) -> None:
        self.finished = True

    def is_opus(self) -> bool:
        return False

    def read(self) -> bytes:
        with self.lock:
            if len(self.buf) >= FRAME_BYTES:
                out = bytes(self.buf[:FRAME_BYTES]); del self.buf[:FRAME_BYTES]
                return out
            if self.finished:
                if self.buf:
                    out = bytes(self.buf) + b"\x00" * (FRAME_BYTES - len(self.buf)); self.buf.clear()
                    return out
                return b""
        return b"\x00" * FRAME_BYTES

    def cleanup(self) -> None:
        pass
