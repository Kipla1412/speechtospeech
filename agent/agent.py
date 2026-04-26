from __future__ import annotations
from typing import AsyncGenerator, Awaitable, Callable
from agent.events import AgentEvent, AgentEventType
from agent.session import Session
from client.response import StreamEventType, TokenUsage, ToolCall, ToolResultMessage, parse_tool_call_arguments
from config.config import Config
from prompts.system import create_loop_breaker_prompt
from tools.base import ToolConfirmation
import json
from datetime import datetime
import asyncio
from speechtospeech.webvad import VoiceActivityDetector
from agent.stt import SpeechToTextAgent
import re
import numpy as np
import time


class Agent:
    def __init__(
        self,
        config: Config,
        confirmation_callback: Callable[[ToolConfirmation], bool] | None = None,
    ):
        self.config = config
        self.session: Session | None = Session(self.config)
        self.stt_lock = asyncio.Lock()
        self.stt_service = SpeechToTextAgent(self.config.stt_engine)
        self.tts_engine = self.config.tts_engine

        if confirmation_callback is not None:
            self.session.approval_manager.confirmation_callback = confirmation_callback

    async def run(self, message: str):

        self.session.start_mlflow_run(message)
        
        await self.session.hook_system.trigger_before_agent(message)

        yield AgentEvent.agent_start(message)
        
        self.session.context_manager.add_user_message(message)

        final_response: str | None = None

        async for event in self._agentic_loop():
            yield event

            if event.type == AgentEventType.TEXT_COMPLETE:
                final_response = event.data.get("content")

        await self.session.hook_system.trigger_after_agent(message, final_response)

        # Extract tools used and token usage from the session
        tools_used = []  # You can populate this from the session context
        token_usage = None  # You can extract this from the LLM client response
        
        yield AgentEvent.agent_end(final_response)

        self.session.end_mlflow_run()

    async def _agentic_loop(self) -> AsyncGenerator[AgentEvent, None]:
        max_turns = self.config.max_turns

        for turn_num in range(max_turns):
            self.session.increment_turn()
            
            while not self.session.event_queue.empty():

                event = await self.session.event_queue.get()

                data = event["data"]
                
                print("DEBUG: agent emitting approval event", data)

                yield AgentEvent.approval_request(
                    approval_id=data["approval_id"],
                    tool_name=data["tool_name"],
                    description=data["description"],
                    params=data.get("params")
                )
            
            response_text = ""

            # check for context overflow
            if self.session.context_manager.needs_compression():
                summary, usage = await self.session.chat_compactor.compress(
                    self.session.context_manager
                )

                if summary:
                    self.session.context_manager.replace_with_summary(summary)
                    self.session.context_manager.set_latest_usage(usage)
                    self.session.context_manager.add_usage(usage)

            tool_schemas = self.session.tool_registry.get_schemas()

            tool_calls: list[ToolCall] = []
            usage: TokenUsage | None = None

            async for event in self.session.client.chat_completion(
                self.session.context_manager.get_messages(),
                tools=tool_schemas if tool_schemas else None,
            ):
                if event.type == StreamEventType.TEXT_DELTA:
                    if event.text_delta:
                        content = event.text_delta.content
                        response_text += content
                        yield AgentEvent.text_delta(content)
                elif event.type == StreamEventType.TOOL_CALL_COMPLETE:
                    if event.tool_call:
                        tool_calls.append(event.tool_call)
                elif event.type == StreamEventType.ERROR:
                    yield AgentEvent.agent_error(
                        event.error or "Unknown error occurred.",
                    )
                elif event.type == StreamEventType.MESSAGE_COMPLETE:
                    usage = event.usage

                    if usage:
                        self.session.mlflow_tracker.log_metrics({
                            "prompt_tokens": usage.prompt_tokens,
                            "completion_tokens": usage.completion_tokens,
                            "total_tokens": usage.total_tokens
                        })

            self.session.context_manager.add_assistant_message(
                response_text or "",
                (
                    [
                        {
                            "id": tc.call_id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for tc in tool_calls
                    ]
                    if tool_calls
                    else None
                ),
            )
            
            if response_text:
                yield AgentEvent.text_complete(response_text)
                self.session.loop_detector.record_action(
                    "response",
                    text=response_text,
                )

            if not tool_calls:
                if usage:
                    self.session.context_manager.set_latest_usage(usage)
                    self.session.context_manager.add_usage(usage)

                self.session.context_manager.prune_tool_outputs()
                return

            tool_call_results: list[ToolResultMessage] = []

            for tool_call in tool_calls:
                yield AgentEvent.tool_call_start(
                    tool_call.call_id,
                    tool_call.name,
                    tool_call.arguments,
                )

                self.session.loop_detector.record_action(
                    "tool_call",
                    tool_name=tool_call.name,
                    args=tool_call.arguments,
                )
                # parsed_args = parse_tool_call_arguments(tool_call.arguments)
                
                print(f"DEBUG: Tool {tool_call.name} called with args: {tool_call.arguments}")
                
                with self.session.mlflow_tracker.start_span(
                    name=tool_call.name,
                    attributes={
                        "span_type": "tool",
                        "tool.name": tool_call.name,
                        "tool.args": json.dumps(tool_call.arguments)[:500],
                    },
                ):
                    # result = await self.session.tool_registry.invoke(
                    #     tool_call.name,
                    #     tool_call.arguments,
                    #     self.config.cwd,
                    #     self.session.hook_system,
                    #     self.session.approval_manager,
                    # )

                    # Wrap the tool invocation in a task so it runs in the background
                    invocation_task = asyncio.create_task(
                        self.session.tool_registry.invoke(
                            tool_call.name,
                            tool_call.arguments,
                            self.config.cwd,
                            self.session.hook_system,
                            self.session.approval_manager,
                        )
                    )

                    # While the tool is running (it might be paused waiting for approval!)
                    # We "drain" the event queue and yield requests to the frontend
                    result = None
                    while not invocation_task.done():
                        try:
                            # Check queue every 0.1s. If an approval is added, yield it immediately.
                            event_data = await asyncio.wait_for(self.session.event_queue.get(), timeout=0.1)
                            data = event_data["data"]
                            yield AgentEvent.approval_request(
                                approval_id=data["approval_id"],
                                tool_name=data["tool_name"],
                                description=data["description"],
                                params=data.get("params")
                            )
                        except asyncio.TimeoutError:
                            continue 
                    
                    result = await invocation_task
                    

                    yield AgentEvent.tool_call_complete(
                        tool_call.call_id,
                        tool_call.name,
                        result,
                    )

                    tool_call_results.append(
                        ToolResultMessage(
                            tool_call_id=tool_call.call_id,
                            content=result.to_model_output(),
                            is_error=not result.success,
                        )
                    )

            for tool_result in tool_call_results:
                self.session.context_manager.add_tool_result(
                    tool_result.tool_call_id,
                    tool_result.content,
                )

            loop_detection_error = self.session.loop_detector.check_for_loop()
            if loop_detection_error:
                loop_prompt = create_loop_breaker_prompt(loop_detection_error)
                self.session.context_manager.add_user_message(loop_prompt)

            if usage:
                self.session.context_manager.set_latest_usage(usage)
                self.session.context_manager.add_usage(usage)

            self.session.context_manager.prune_tool_outputs()
        yield AgentEvent.agent_error(f"Maximum turns ({max_turns}) reached")
    

    async def run_audio(self, audio, rate, session: Session | None = None):

        active_session = session or self.session

        if not hasattr(self, "vad"):
            self.vad = VoiceActivityDetector()

        # INIT session vars
        if not hasattr(active_session, "audio_buffer"):
            active_session.audio_buffer = []

        if not hasattr(active_session, "last_speech_time"):
            active_session.last_speech_time = time.time()

        if not hasattr(active_session, "is_processing"):
            active_session.is_processing = False

        if not hasattr(active_session, "agent_speaking"):
            active_session.agent_speaking = False

        if not hasattr(active_session, "last_process_time"):
            active_session.last_process_time = 0

        if not hasattr(active_session, "last_text"):
            active_session.last_text = ""

        # BLOCK MIC WHILE AI SPEAKING
        if active_session.agent_speaking:
            return None

        # ADD AUDIO
        active_session.audio_buffer.append(audio)

        # PREVENT DUPLICATE PROCESSING
        if active_session.is_processing:
            return None

        # COOLDOWN (VERY IMPORTANT)
        if time.time() - active_session.last_process_time < 1.8:
            return None

        # VAD
        if self.vad.is_speech(audio):
            active_session.last_speech_time = time.time()

        # SETTINGS
        min_chunks = 10
        silence_time = 1.2
        sample_rate = 16000
        max_audio_seconds = 3.5

        buffer_audio = b''.join(active_session.audio_buffer)
        duration = len(buffer_audio) / (sample_rate * 2)
        time_since_last_speech = time.time() - active_session.last_speech_time

        # TRIGGER CONDITION
        if (
            len(active_session.audio_buffer) > min_chunks and
            (time_since_last_speech > silence_time or duration >= max_audio_seconds)
        ):

            active_session.is_processing = True
            active_session.last_process_time = time.time()

            total_audio = buffer_audio
            active_session.audio_buffer = []

            if len(total_audio) < int(16000 * 0.4 * 2):
                active_session.is_processing = False
                return None

            try:
                # ======================
                # 1. STT
                # ======================
                stt_start = time.time()
                user_text = await self.stt_service.run(total_audio)

                if not user_text or not user_text.strip():
                    # active_session.is_processing = False
                    return None

                user_text = user_text.strip()

                # REMOVE DUPLICATES
                if user_text == active_session.last_text:
                    # active_session.is_processing = False
                    return None

                active_session.last_text = user_text

                print(f"[{time.strftime('%H:%M:%S')}] {user_text}")
                print(f"STT: {time.time() - stt_start:.2f}s")

                # ======================
                # 2. LLM
                # ======================
                async def get_response():
                    async for event in self.run(user_text):
                        if event.type == AgentEventType.TEXT_COMPLETE:
                            return event.data.get("content", "")
                    return ""

                try:
                    ai_response = await asyncio.wait_for(get_response(), timeout=10)
                except asyncio.TimeoutError:
                    print("LLM timeout")
                    ai_response = "Sorry, I didn't catch that properly."

                if not ai_response:
                    # active_session.is_processing = False
                    return None

                print(f"AI: {ai_response}")

                # ======================
                # 3. TTS
                # ======================
                active_session.agent_speaking = True   # IMPORTANT

                try:
                    audio_out, sr = await asyncio.wait_for(
                        self.tts_engine.synthesize(ai_response),
                        timeout=10
                    )

                    audio_bytes = self.tts_engine.processor.array_to_wav_bytes(audio_out, sr)

                except Exception as e:
                    print(f"TTS error: {e}")
                    # active_session.is_processing = False
                    return {"text": ai_response, "audio": None}

                finally:
                    active_session.agent_speaking = False  # IMPORTANT

                return {
                    "user_text": user_text,
                    "text": ai_response,
                    "audio": audio_bytes
                }

            except Exception as e:
                print(f"Pipeline Error: {e}")
                # active_session.is_processing = False
                return None

            finally:
                active_session.is_processing = False

        return None

    # async def run_audio(self, audio, rate, session: Session | None = None):

    #     active_session = session or self.session

    #     if not hasattr(self, "vad"):
    #         self.vad = VoiceActivityDetector()

    #     # Add audio chunk
    #     if not hasattr(active_session, "audio_buffer"):
    #         active_session.audio_buffer = []

    #     if not hasattr(active_session, "last_speech_time"):
    #         active_session.last_speech_time = time.time()

    #     if not hasattr(active_session, "is_processing"):
    #         active_session.is_processing = False

    #     if not hasattr(active_session, "last_text"):
    #         active_session.last_text = ""
            
    #     active_session.audio_buffer.append(audio)

    #     if active_session.is_processing:
    #         return None

    #     # Prevent duplicate processing
    #     # if getattr(active_session, 'is_processing', False):
    #     #     return

    #     # Speech detection
    #     if self.vad.is_speech(audio):
    #         active_session.last_speech_time = time.time()

    #     #  tuned values (better latency)
    #     min_chunks = 7         # before 5
    #     silence_time = 0.8      # before 0.8

    #     sample_rate = 16000
    #     max_audio_seconds = 1.5

    #     buffer_audio = b''.join(active_session.audio_buffer)
    #     duration = len(buffer_audio) / (sample_rate * 2)
    #     # If silence → process
    #     # if (
    #     #     len(active_session.audio_buffer) > min_chunks and
    #     #     (
    #     #         time.time() - active_session.last_speech_time > silence_time
    #     #         or duration >= max_audio_seconds   # 🔥 THIS IS THE KEY
    #     #     )
    #     # ):
    #     time_since_last_speech = time.time() - active_session.last_speech_time

    #     if (
    #         len(active_session.audio_buffer) > min_chunks and
    #         (
    #             time_since_last_speech > silence_time
    #             or duration >= max_audio_seconds
    #         )
    #     ):

            
    #         active_session.is_processing = True

    #         total_audio = buffer_audio
    #         # active_session.reset_audio_buffer()
    #         active_session.audio_buffer = []   # safer, explicit

    #         # Minimum audio check
    #         # min_bytes = int(16000 * 0.3 * 2)
    #         # minimum audio length
    #         if len(total_audio) < int(16000 * 0.4 * 2):
    #             active_session.is_processing = False
    #             return

    #         result = None

    #         try:
    #             stt_start = time.time()
    #             user_text = await self.stt_service.run(total_audio)

    #             if not user_text or not user_text.strip():
    #                 return None

    #             if user_text == active_session.last_text:
    #                 return None

    #             active_session.last_text = user_text
    #             print(f"[{time.strftime('%H:%M:%S')}] {user_text}")
    #             print(f"STT: {time.time() - stt_start:.2f}s")
                
    #             # ======================
    #             # 2. LLM (Agent)
    #             # ======================
    #             llm_start = time.time()

             
    #             async def get_response():
    #                 async for event in self.run(user_text):
    #                     if event.type == AgentEventType.TEXT_COMPLETE:
    #                         return event.data.get("content", "")
    #                 return ""

    #             try:
    #                 ai_response = await asyncio.wait_for(get_response(), timeout=8)
    #             except asyncio.TimeoutError:
    #                 print("LLM timeout")
    #                 ai_response = "Sorry, I didn't catch that properly."


    #             if not ai_response:
    #                 return None

    #             print(f"{ai_response}")
    #             print(f"LLM: {time.time() - llm_start:.2f}s")

    #             # ======================
    #             # 3. TTS (SAFE)
    #             # ======================
    #             tts_start = time.time()

    #             try:
    #                 audio_out, sr = await asyncio.wait_for(
    #                     self.tts_engine.synthesize(ai_response),
    #                     timeout=8
    #                 )
    #                 audio_bytes = self.tts_engine.processor.array_to_wav_bytes(audio_out, sr)

    #             except asyncio.TimeoutError:
    #                 print("TTS timeout")
    #                 return {"text": ai_response, "audio": None}

    #             except Exception as e:
    #                 print(f"TTS error: {e}")
    #                 return {"text": ai_response, "audio": None}

    #             print(f"TTS: {time.time() - tts_start:.2f}s")

    #             result = {
    #                 "text": ai_response,
    #                 "audio": audio_bytes
    #             }

    #         except Exception as e:
    #             print(f"Pipeline Error: {e}")

    #         finally:
    #             # ALWAYS RESET (VERY IMPORTANT)
    #             active_session.is_processing = False

    #         return result
        
    #     return None

        
    async def __aenter__(self) -> Agent:
        
        await self.session.initialize()
        for tool in self.session.tool_registry.get_tools():
            # Check if the tool class has a 'session' attribute
            if hasattr(tool, 'session'):
                tool.session = self.session
                print(f"DEBUG: Linked Session to Tool: {tool.name}")
        return self

    async def __aexit__(
        self,
        exc_type,
        exc_val,
        exc_tb,  
    ) -> None:
        if self.session and self.session.client:
            await self.session.client.close()
            # Cleanup MLflow run
            self.session.cleanup()
            self.session = None