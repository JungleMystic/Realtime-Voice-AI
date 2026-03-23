"""
🎙️ Gemini Live Voice Chat
Real-time voice-to-voice using PyAudio + Gemini Live API + Streamlit
With audio device selection
"""

import os
import time
import queue
import asyncio
import threading
import numpy as np
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  CONSTANTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SEND_SAMPLE_RATE = 16000
RECEIVE_SAMPLE_RATE = 24000
CHUNK_SIZE = 1024
MODEL_ID = "gemini-2.5-flash-native-audio-preview-12-2025"
VOICES = ["Puck", "Charon", "Kore", "Fenrir", "Aoede"]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  AUDIO DEVICE ENUMERATION
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
@st.cache_data(ttl=30)
def get_audio_devices():
    """
    Returns two lists:
      input_devices  = [(index, name), ...]
      output_devices = [(index, name), ...]
    Cached for 30 seconds so PyAudio isn't re-initialized on every rerun.
    """
    import pyaudio

    pa = pyaudio.PyAudio()
    input_devices = []
    output_devices = []

    for i in range(pa.get_device_count()):
        try:
            info = pa.get_device_info_by_index(i)
            name = info.get("name", f"Device {i}")

            # Clean up device name encoding (Windows sometimes returns garbled text)
            try:
                name = name.encode("latin-1").decode("utf-8")
            except (UnicodeDecodeError, UnicodeEncodeError):
                pass

            if info.get("maxInputChannels", 0) > 0:
                input_devices.append((i, f"🎤 {name}"))

            if info.get("maxOutputChannels", 0) > 0:
                output_devices.append((i, f"🔊 {name}"))

        except Exception:
            continue

    pa.terminate()
    return input_devices, output_devices


def get_default_device_indices():
    """Get OS default input/output device indices."""
    import pyaudio

    pa = pyaudio.PyAudio()
    try:
        default_input = pa.get_default_input_device_info()["index"]
    except Exception:
        default_input = 0
    try:
        default_output = pa.get_default_output_device_info()["index"]
    except Exception:
        default_output = 0
    pa.terminate()
    return default_input, default_output


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  VOICE CHAT ENGINE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class GeminiVoiceChat:

    def __init__(self):
        self.speaker_q: queue.Queue = queue.Queue(maxsize=500)
        self.log_q: queue.Queue = queue.Queue(maxsize=300)
        self.level: float = 0.0
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    def start(
        self,
        api_key: str,
        system_prompt: str,
        voice: str,
        input_device_index: int,
        output_device_index: int,
    ):
        if self._running:
            return

        for q in (self.speaker_q, self.log_q):
            while not q.empty():
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

        self._running = True
        threading.Thread(
            target=self._run_event_loop,
            args=(api_key, system_prompt, voice,
                  input_device_index, output_device_index),
            daemon=True,
            name="gemini-live",
        ).start()

    def stop(self):
        self._running = False
        self.log_q.put("🔴 Session stopped")

    # ── asyncio entry ────────────────────────────────────────────────────
    def _run_event_loop(
        self, api_key, sys_prompt, voice,
        input_idx, output_idx,
    ):
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(
                self._main(api_key, sys_prompt, voice, input_idx, output_idx)
            )
        except asyncio.CancelledError:
            pass
        except Exception as e:
            self.log_q.put(f"❌ Gemini crashed: {e}")
        finally:
            loop.close()
            self._running = False

    # ── main session ─────────────────────────────────────────────────────
    async def _main(
        self, api_key, sys_prompt, voice,
        input_device_index, output_device_index,
    ):
        import pyaudio
        from google import genai

        pya = pyaudio.PyAudio()

        client = genai.Client(api_key=api_key)

        config = {
            "response_modalities": ["AUDIO"],
            "system_instruction": sys_prompt,
            "speech_config": {
                "voice_config": {
                    "prebuilt_voice_config": {
                        "voice_name": voice,
                    }
                }
            },
        }

        audio_queue_mic = asyncio.Queue(maxsize=5)
        audio_queue_output = asyncio.Queue()
        audio_stream = None

        # ── Task 1: Mic capture ──────────────────────────────────────────
        async def listen_audio():
            nonlocal audio_stream
            try:
                # Log which device we're using
                dev_info = pya.get_device_info_by_index(input_device_index)
                dev_name = dev_info.get("name", f"Device {input_device_index}")
                self.log_q.put(f"🎤 Mic: {dev_name}")

                audio_stream = await asyncio.to_thread(
                    pya.open,
                    format=pyaudio.paInt16,
                    channels=1,
                    rate=SEND_SAMPLE_RATE,
                    input=True,
                    input_device_index=input_device_index,
                    frames_per_buffer=CHUNK_SIZE,
                )

                while self._running:
                    data = await asyncio.to_thread(
                        audio_stream.read,
                        CHUNK_SIZE,
                        exception_on_overflow=False,
                    )

                    arr = np.frombuffer(data, dtype=np.int16).astype(np.float32)
                    rms = float(np.sqrt(np.mean(arr ** 2)))
                    self.level = min(1.0, rms / 15000.0)

                    await audio_queue_mic.put(
                        {"data": data, "mime_type": "audio/pcm"}
                    )
            except Exception as e:
                self.log_q.put(f"❌ Mic error: {e}")
                self._running = False

        # ── Task 2: Send to Gemini ───────────────────────────────────────
        async def send_realtime(session):
            while self._running:
                msg = await audio_queue_mic.get()
                await session.send_realtime_input(audio=msg)

        # ── Task 3: Receive from Gemini ──────────────────────────────────
        async def receive_audio(session):
            while self._running:
                try:
                    turn = session.receive()
                    async for response in turn:
                        if (
                            response.server_content
                            and response.server_content.model_turn
                        ):
                            for part in response.server_content.model_turn.parts:
                                if (
                                    part.inline_data
                                    and isinstance(
                                        part.inline_data.data, bytes
                                    )
                                ):
                                    audio_queue_output.put_nowait(
                                        part.inline_data.data
                                    )
                                if hasattr(part, "text") and part.text:
                                    self.log_q.put(f"🤖 {part.text}")

                    while not audio_queue_output.empty():
                        audio_queue_output.get_nowait()

                except Exception as e:
                    if self._running:
                        self.log_q.put(f"⚠️ Receive error: {e}")
                    break

        # ── Task 4: Speaker playback ─────────────────────────────────────
        async def play_audio():
            try:
                dev_info = pya.get_device_info_by_index(output_device_index)
                dev_name = dev_info.get("name", f"Device {output_device_index}")
                self.log_q.put(f"🔊 Speaker: {dev_name}")

                stream = await asyncio.to_thread(
                    pya.open,
                    format=pyaudio.paInt16,
                    channels=1,
                    rate=RECEIVE_SAMPLE_RATE,
                    output=True,
                    output_device_index=output_device_index,
                )

                while self._running:
                    bytestream = await audio_queue_output.get()
                    await asyncio.to_thread(stream.write, bytestream)

                stream.stop_stream()
                stream.close()
            except Exception as e:
                self.log_q.put(f"❌ Speaker error: {e}")

        # ── Connect and run ──────────────────────────────────────────────
        self.log_q.put("🔌 Connecting to Gemini Live …")
        try:
            async with client.aio.live.connect(
                model=MODEL_ID, config=config
            ) as session:
                self.log_q.put("✅ Connected! Start speaking …")

                async with asyncio.TaskGroup() as tg:
                    tg.create_task(listen_audio())
                    tg.create_task(send_realtime(session))
                    tg.create_task(receive_audio(session))
                    tg.create_task(play_audio())

        except asyncio.CancelledError:
            pass
        finally:
            if audio_stream:
                audio_stream.close()
            pya.terminate()
            self.log_q.put("🔌 Audio devices released")


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STREAMLIT UI
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def main():
    st.set_page_config(
        page_title="Gemini Live Voice Chat",
        page_icon="🎙️",
        layout="wide",
    )

    if "chat" not in st.session_state:
        st.session_state.chat = GeminiVoiceChat()
    if "logs" not in st.session_state:
        st.session_state.logs = []

    chat: GeminiVoiceChat = st.session_state.chat

    # ── enumerate devices ────────────────────────────────────────────────
    input_devices, output_devices = get_audio_devices()
    default_in, default_out = get_default_device_indices()

    # find default selection positions
    input_indices = [d[0] for d in input_devices]
    output_indices = [d[0] for d in output_devices]

    default_in_pos = (
        input_indices.index(default_in) if default_in in input_indices else 0
    )
    default_out_pos = (
        output_indices.index(default_out) if default_out in output_indices else 0
    )

    # ── sidebar ──────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Configuration")

        api_key = st.text_input(
            "Google AI API Key",
            type="password",
            value=os.getenv("GOOGLE_API_KEY", ""),
            help="https://aistudio.google.com/apikey",
        )

        voice = st.selectbox("🗣️ Gemini Voice", VOICES, index=0)

        system_prompt = st.text_area(
            "📝 System Prompt",
            value="You are a helpful and friendly AI assistant.",
            height=100,
        )

        # ── audio device selectors ───────────────────────────────────────
        st.divider()
        st.subheader("🎛️ Audio Devices")

        if not input_devices:
            st.error("No microphone found!")
            selected_input_idx = 0
        else:
            selected_input = st.selectbox(
                "🎤 Microphone",
                options=input_devices,
                index=default_in_pos,
                format_func=lambda x: x[1],
                help="Select the microphone to capture your voice",
            )
            selected_input_idx = selected_input[0]

        if not output_devices:
            st.error("No speaker found!")
            selected_output_idx = 0
        else:
            selected_output = st.selectbox(
                "🔊 Speaker / Headphones",
                options=output_devices,
                index=default_out_pos,
                format_func=lambda x: x[1],
                help="Select the output device for Gemini's voice",
            )
            selected_output_idx = selected_output[0]

        # refresh devices button
        if st.button("🔄 Refresh Devices", use_container_width=True):
            get_audio_devices.clear()
            st.rerun()

        # ── connect / disconnect ─────────────────────────────────────────
        st.divider()

        if chat.is_running:
            st.success("🟢 Voice chat active")
            if st.button("⏹ Stop", use_container_width=True):
                chat.stop()
                time.sleep(0.5)
                st.rerun()
        else:
            st.info("⚪ Idle")
            start_disabled = not api_key or not input_devices or not output_devices
            if st.button(
                "🎙️ Start Voice Chat",
                use_container_width=True,
                type="primary",
                disabled=start_disabled,
            ):
                chat.start(
                    api_key=api_key,
                    system_prompt=system_prompt,
                    voice=voice,
                    input_device_index=selected_input_idx,
                    output_device_index=selected_output_idx,
                )
                time.sleep(2)
                st.rerun()

        st.divider()
        st.markdown(
            """
            ### 🎧 Use headphones!
            Prevents Gemini from hearing its
            own voice and interrupting itself.

            ### How to use
            1. Paste your **API Key**
            2. Select **mic & speaker**
            3. Click **Start Voice Chat**
            4. **Speak** into your mic
            5. Interrupt anytime — just talk!
            """
        )

    # ── main area ────────────────────────────────────────────────────────
    st.title("🎙️ Gemini Live — Voice Chat")
    st.caption(
        f"Model: `{MODEL_ID}` · "
        f"Input: {SEND_SAMPLE_RATE // 1000}kHz · "
        f"Output: {RECEIVE_SAMPLE_RATE // 1000}kHz"
    )

    if not api_key:
        st.warning("👈 Enter your **Google AI API Key** in the sidebar.")
        st.stop()

    col_status, col_log = st.columns([1, 2])

    with col_status:
        st.subheader("📊 Status")
        if chat.is_running:
            st.success("🎧 Active — speak now!")
            st.markdown("**Mic Level**")
            st.progress(float(min(chat.level, 1.0)))
            st.metric("Speaker Queue", chat.speaker_q.qsize())
        else:
            st.info("Press **Start Voice Chat** to begin.")

        # show selected devices
        st.divider()
        st.markdown("**Active Devices**")
        if input_devices:
            st.caption(f"In: {input_devices[default_in_pos][1]}")
        if output_devices:
            st.caption(f"Out: {output_devices[default_out_pos][1]}")

    with col_log:
        st.subheader("📝 Event Log")
        _render_logs(chat)

    st.divider()
    col_a, col_b = st.columns([3, 1])
    with col_a:
        st.caption(
            "Gemini Live API · Voice-to-voice · "
            "VAD (server-side) · Supports interruption"
        )
    with col_b:
        if st.button("🗑️ Clear Logs"):
            st.session_state.logs = []
            st.rerun()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  AUTO-REFRESHING LOG
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
@st.fragment(run_every=2)
def _render_logs(chat: GeminiVoiceChat):
    while not chat.log_q.empty():
        try:
            msg = chat.log_q.get_nowait()
            st.session_state.logs.append(
                f"[{time.strftime('%H:%M:%S')}] {msg}"
            )
        except queue.Empty:
            break

    container = st.container(height=420)
    with container:
        if st.session_state.logs:
            for line in st.session_state.logs[-60:]:
                st.text(line)
        else:
            st.caption("Events will appear here …")


if __name__ == "__main__":
    main()