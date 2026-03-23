"""
Gemini Live Voice Chat — FastAPI Backend
v2: Light theme, language lock, fast interruption, seamless audio
"""

import os, time, queue, asyncio, threading
import numpy as np
import pyaudio
from typing import Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from dotenv import load_dotenv

load_dotenv()

SEND_RATE = 16000
RECV_RATE = 24000
CHUNK = 512           # smaller chunks → faster interruption
MODEL = "gemini-2.5-flash-native-audio-preview-12-2025"
API_KEY = os.getenv("GOOGLE_API_KEY", "")

app = FastAPI()

# ━━━ Audio Devices (deduplicated) ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def get_audio_devices():
    pa = pyaudio.PyAudio()
    inputs, outputs = [], []
    seen_in, seen_out = set(), set()
    for i in range(pa.get_device_count()):
        try:
            info = pa.get_device_info_by_index(i)
            name = info.get("name", f"Device {i}")
            try:
                name = name.encode("latin-1").decode("utf-8")
            except (UnicodeDecodeError, UnicodeEncodeError):
                pass
            key = name.strip().lower()
            if info["maxInputChannels"] > 0 and key not in seen_in:
                seen_in.add(key)
                inputs.append({"index": i, "name": name.strip()})
            if info["maxOutputChannels"] > 0 and key not in seen_out:
                seen_out.add(key)
                outputs.append({"index": i, "name": name.strip()})
        except Exception:
            continue
    pa.terminate()
    return inputs, outputs

@app.get("/api/devices")
async def api_devices():
    i, o = get_audio_devices()
    return {"inputs": i, "outputs": o}

@app.get("/")
async def index():
    with open("index.html", "r", encoding="utf-8") as f:
        return HTMLResponse(f.read())

# ━━━ Voice Session ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class VoiceSession:
    def __init__(self, msg_q, voice, input_idx, output_idx,
                 system_prompt, language):
        self.msg_q = msg_q
        self.voice = voice
        self.input_idx = input_idx
        self.output_idx = output_idx
        self.language = language or "English"
        self.system_prompt = system_prompt or ""
        self.mic_level = 0.0
        self.speaking = False
        self._alive = False

    @property
    def is_running(self):
        return self._alive

    def start(self):
        self._alive = True
        threading.Thread(target=self._entry, daemon=True).start()

    def stop(self):
        self._alive = False

    def _emit(self, t, **kw):
        try:
            self.msg_q.put_nowait({"type": t, **kw})
        except queue.Full:
            pass

    def _entry(self):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._run())
        except Exception as e:
            self._emit("log", message=f"❌ {e}")
            self._emit("status", status="error", message=str(e))
        finally:
            loop.close()
            self._alive = False
            self._emit("status", status="disconnected")

    async def _run(self):
        from google import genai

        pya = pyaudio.PyAudio()
        client = genai.Client(api_key=API_KEY)

        # Build system instruction with language lock
        lang_rule = (
            f"\n\nLANGUAGE RULE: You MUST speak and respond ONLY in "
            f"{self.language}. Regardless of what language the user speaks, "
            f"you MUST always reply in {self.language}. Never switch to any "
            f"other language under any circumstances."
        )
        full_prompt = (self.system_prompt + lang_rule).strip()

        config = {
            "response_modalities": ["AUDIO"],
            "system_instruction": full_prompt,
            "speech_config": {
                "voice_config": {
                    "prebuilt_voice_config": {"voice_name": self.voice}
                }
            },
            "input_audio_transcription": {},
            "output_audio_transcription": {},
        }

        mic_q = asyncio.Queue(maxsize=20)
        spk_q = asyncio.Queue(maxsize=200)
        interrupt_ev = asyncio.Event()
        mic_stream = None

        # ── Mic capture ──────────────────────────────────────────────
        async def listen():
            nonlocal mic_stream
            dev = pya.get_device_info_by_index(self.input_idx)
            self._emit("log", message=f"🎤 {dev['name']}")
            mic_stream = await asyncio.to_thread(
                pya.open, format=pyaudio.paInt16, channels=1,
                rate=SEND_RATE, input=True,
                input_device_index=self.input_idx,
                frames_per_buffer=CHUNK,
            )
            while self._alive:
                data = await asyncio.to_thread(
                    mic_stream.read, CHUNK,
                    exception_on_overflow=False,
                )
                arr = np.frombuffer(data, dtype=np.int16).astype(np.float32)
                self.mic_level = float(
                    min(1.0, np.sqrt(np.mean(arr ** 2)) / 10000.0)
                )
                await mic_q.put({"data": data, "mime_type": "audio/pcm"})

        # ── Send to Gemini ───────────────────────────────────────────
        async def send(session):
            while self._alive:
                msg = await mic_q.get()
                await session.send_realtime_input(audio=msg)

        # ── Receive from Gemini ──────────────────────────────────────
        async def receive(session):
            while self._alive:
                try:
                    was_interrupted = False
                    turn = session.receive()
                    async for r in turn:
                        if not self._alive:
                            return
                        sc = r.server_content
                        if not sc:
                            continue

                        # Audio data
                        if sc.model_turn:
                            for part in sc.model_turn.parts:
                                if (part.inline_data and
                                        isinstance(part.inline_data.data, bytes)):
                                    try:
                                        spk_q.put_nowait(part.inline_data.data)
                                    except asyncio.QueueFull:
                                        try:
                                            spk_q.get_nowait()
                                            spk_q.put_nowait(part.inline_data.data)
                                        except:
                                            pass
                                    self.speaking = True

                        # Output transcript
                        if hasattr(sc, "output_audio_transcription"):
                            tx = sc.output_audio_transcription
                            if tx and hasattr(tx, "text") and tx.text:
                                self._emit("transcript", role="assistant",
                                           text=tx.text)

                        # Input transcript
                        if hasattr(sc, "input_transcription"):
                            tx = sc.input_transcription
                            if tx and hasattr(tx, "text") and tx.text:
                                self._emit("transcript", role="user",
                                           text=tx.text)

                        # INTERRUPTION — flush immediately
                        if hasattr(sc, "interrupted") and sc.interrupted:
                            was_interrupted = True
                            break

                    if was_interrupted:
                        while not spk_q.empty():
                            try:
                                spk_q.get_nowait()
                            except:
                                break
                        interrupt_ev.set()
                        self.speaking = False
                        self._emit("log", message="⚡ Interrupted")

                except Exception as e:
                    if self._alive:
                        self._emit("log", message=f"⚠️ Recv: {e}")
                    break

        # ── Speaker playback ─────────────────────────────────────────
        async def play():
            dev = pya.get_device_info_by_index(self.output_idx)
            self._emit("log", message=f"🔊 {dev['name']}")
            stream = await asyncio.to_thread(
                pya.open, format=pyaudio.paInt16, channels=1,
                rate=RECV_RATE, output=True,
                output_device_index=self.output_idx,
                frames_per_buffer=CHUNK,
            )
            while self._alive:
                # Check interrupt — flush OS audio buffer
                if interrupt_ev.is_set():
                    interrupt_ev.clear()
                    try:
                        await asyncio.to_thread(stream.stop_stream)
                        await asyncio.to_thread(stream.start_stream)
                    except Exception:
                        pass
                    self.speaking = False
                    continue

                try:
                    data = await asyncio.wait_for(
                        spk_q.get(), timeout=0.08
                    )
                    self.speaking = True
                    # Write in small sub-chunks for faster interrupt check
                    step = CHUNK * 2  # 2 bytes per sample
                    for i in range(0, len(data), step):
                        if interrupt_ev.is_set():
                            break
                        await asyncio.to_thread(
                            stream.write, data[i:i + step]
                        )
                except asyncio.TimeoutError:
                    self.speaking = False

            stream.stop_stream()
            stream.close()

        # ── Connect ──────────────────────────────────────────────────
        self._emit("status", status="connecting")
        self._emit("log",
                    message=f"🔌 Connecting… (lang={self.language})")

        connected = False
        for attempt in range(2):
            try:
                if attempt == 1:
                    config.pop("input_audio_transcription", None)
                    config.pop("output_audio_transcription", None)
                    self._emit("log",
                               message="⚠️ Retrying without transcription")

                async with client.aio.live.connect(
                    model=MODEL, config=config
                ) as session:
                    connected = True
                    self._emit("status", status="connected")
                    self._emit("log", message="✅ Connected")
                    async with asyncio.TaskGroup() as tg:
                        tg.create_task(listen())
                        tg.create_task(send(session))
                        tg.create_task(receive(session))
                        tg.create_task(play())
                break
            except Exception as e:
                if attempt == 0 and "transcription" in str(e).lower():
                    continue
                raise
            finally:
                if mic_stream:
                    mic_stream.close()
                pya.terminate()

# ━━━ WebSocket ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    msg_q = queue.Queue(maxsize=500)
    session: Optional[VoiceSession] = None
    alive = True

    async def sender():
        nonlocal alive
        tick = 0.0
        while alive:
            batch = []
            while not msg_q.empty() and len(batch) < 30:
                try:
                    batch.append(msg_q.get_nowait())
                except queue.Empty:
                    break
            for m in batch:
                try:
                    await ws.send_json(m)
                except:
                    alive = False; return
            now = time.time()
            if session and session.is_running and now - tick > 0.06:
                tick = now
                try:
                    await ws.send_json({
                        "type": "level",
                        "mic": round(session.mic_level, 3),
                        "speaking": session.speaking,
                    })
                except:
                    alive = False; return
            await asyncio.sleep(0.03)

    async def receiver():
        nonlocal session, alive
        try:
            while True:
                data = await ws.receive_json()
                if data["type"] == "start":
                    if session and session.is_running:
                        session.stop()
                        await asyncio.sleep(0.3)
                    session = VoiceSession(
                        msg_q=msg_q,
                        voice=data.get("voice", "Puck"),
                        input_idx=data.get("inputDevice", 0),
                        output_idx=data.get("outputDevice", 0),
                        system_prompt=data.get("systemPrompt", ""),
                        language=data.get("language", "English"),
                    )
                    session.start()
                elif data["type"] == "stop":
                    if session:
                        session.stop(); session = None
        except WebSocketDisconnect:
            pass
        except:
            pass
        finally:
            alive = False
            if session: session.stop()

    try:
        await asyncio.gather(sender(), receiver())
    except:
        pass
    finally:
        alive = False
        if session: session.stop()

if __name__ == "__main__":
    import uvicorn
    if not API_KEY:
        print("⚠️  Set GOOGLE_API_KEY in .env")
    print("🚀 http://localhost:9222")
    uvicorn.run(app, host="0.0.0.0", port=9222)