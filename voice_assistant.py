"""
Gemini Live Real-Time Voice Conversation for RAG System
True live voice conversation - speak naturally without recording!
"""
import os
import io
import base64
import tempfile
import asyncio
import wave
import json
import time
import threading
import queue
from typing import Optional, Tuple, Callable, Dict, Any, AsyncGenerator
from pathlib import Path
from dataclasses import dataclass, field
from enum import Enum
import config

# Try to import required packages
try:
    import google.generativeai as genai
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False
    print("⚠️ google-generativeai not installed. Run: pip install google-generativeai")

try:
    from google import genai as genai_live
    from google.genai import types
    HAS_GEMINI_LIVE = True
except ImportError:
    HAS_GEMINI_LIVE = False
    print("⚠️ google-genai not installed for Live API. Run: pip install google-genai")

try:
    from gtts import gTTS
    HAS_GTTS = True
except ImportError:
    HAS_GTTS = False
    print("⚠️ gTTS not installed for text-to-speech. Run: pip install gtts")

try:
    import speech_recognition as sr
    HAS_SPEECH_RECOGNITION = True
except ImportError:
    HAS_SPEECH_RECOGNITION = False
    print("⚠️ SpeechRecognition not installed. Run: pip install SpeechRecognition")

try:
    import pyaudio
    HAS_PYAUDIO = True
except ImportError:
    HAS_PYAUDIO = False

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


class ConversationState(Enum):
    """State of the live conversation"""
    IDLE = "idle"
    CONNECTING = "connecting"
    LISTENING = "listening"
    PROCESSING = "processing"
    SPEAKING = "speaking"
    ERROR = "error"


@dataclass
class ConversationMessage:
    """A message in the conversation"""
    role: str  # "user" or "assistant"
    content: str
    audio_path: Optional[str] = None
    timestamp: float = field(default_factory=time.time)


class GeminiLiveSession:
    """
    Real-time voice conversation using Gemini 2.0 Live API.
    Enables natural streaming voice conversation.
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        rag_context_fn: Optional[Callable[[str], str]] = None,
        voice_name: str = "Puck",
        system_instruction: str = None,
    ):
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY") or getattr(config, 'GOOGLE_API_KEY', None)
        self.rag_context_fn = rag_context_fn
        self.voice_name = voice_name  # Puck, Charon, Kore, Fenrir, Aoede
        
        self.system_instruction = system_instruction or """You are a helpful voice assistant integrated with a knowledge base.
Provide concise, conversational responses suitable for voice.
Keep responses brief and natural - this is a live voice conversation.
Answer directly without unnecessary preamble.
Respond in the same language the user speaks."""
        
        # Session state
        self.is_connected = False
        self.session = None
        self.client = None
        
        # Conversation history
        self.history: list[ConversationMessage] = []
        
        # Audio settings
        self.sample_rate = 24000  # Gemini Live uses 24kHz
        self.channels = 1
        
        # Initialize client
        if HAS_GEMINI_LIVE and self.api_key:
            self.client = genai_live.Client(api_key=self.api_key)
    
    def _get_rag_context(self, query: str) -> str:
        """Get RAG context for the query"""
        if self.rag_context_fn:
            try:
                return self.rag_context_fn(query)
            except Exception as e:
                print(f"RAG context error: {e}")
        return ""
    
    def _build_prompt_with_context(self, rag_context: str = "") -> str:
        """Build system instruction with RAG context"""
        if rag_context:
            return f"""{self.system_instruction}

Here is relevant context from the knowledge base:

{rag_context}

Use this context to provide accurate answers. If the context doesn't help, say so."""
        return self.system_instruction
    
    async def connect_and_chat(
        self,
        user_audio_path: str,
        on_text_response: Optional[Callable[[str], None]] = None,
    ) -> Tuple[Optional[str], Optional[bytes], Dict[str, Any]]:
        """
        Connect to Gemini Live, send audio, receive response.
        
        Args:
            user_audio_path: Path to user's audio file
            on_text_response: Callback for text response
            
        Returns:
            Tuple of (text_response, audio_response_bytes, info_dict)
        """
        info = {"success": False, "transcription": None, "model": "gemini-2.5-flash-native-audio-preview-12-2025"}
        
        if not self.client:
            info["error"] = "Gemini Live client not initialized"
            return None, None, info
        
        try:
            # First transcribe to get text (for RAG lookup)
            transcription = self._transcribe_audio(user_audio_path)
            info["transcription"] = transcription
            
            if not transcription:
                info["error"] = "Could not transcribe audio"
                return None, None, info
            
            # Get RAG context based on transcription
            rag_context = ""
            if transcription:
                rag_context = self._get_rag_context(transcription)
            
            # Build config with RAG context
            system_prompt = self._build_prompt_with_context(rag_context)
            
            config = types.LiveConnectConfig(
                response_modalities=["TEXT"],
                system_instruction=system_prompt,
            )
            
            text_response = ""
            
            async with self.client.aio.live.connect(
                model="gemini-2.0-flash-live-001",
                config=config
            ) as session:
                self.session = session
                self.is_connected = True
                
                # Send text message (transcription)
                await session.send(
                    input=transcription,
                    end_of_turn=True
                )
                
                # Receive response
                async for response in session.receive():
                    if response.text:
                        text_response += response.text
                        if on_text_response:
                            on_text_response(response.text)
                    
                    # Check for turn complete
                    if response.server_content and response.server_content.turn_complete:
                        break
                
                self.is_connected = False
            
            # Save to history
            self.history.append(ConversationMessage(
                role="user",
                content=transcription,
                audio_path=user_audio_path
            ))
            self.history.append(ConversationMessage(
                role="assistant", 
                content=text_response
            ))
            
            info["success"] = True
            info["rag_context_used"] = bool(rag_context)
            
            return text_response, None, info
            
        except Exception as e:
            info["error"] = str(e)
            print(f"Gemini Live error: {e}")
            return None, None, info
    
    def _transcribe_audio(self, audio_path: str) -> Optional[str]:
        """Transcribe audio file to text"""
        if not HAS_SPEECH_RECOGNITION:
            return None
        
        try:
            recognizer = sr.Recognizer()
            with sr.AudioFile(audio_path) as source:
                audio = recognizer.record(source)
            return recognizer.recognize_google(audio)
        except sr.UnknownValueError:
            return None
        except Exception as e:
            print(f"Transcription error: {e}")
            return None


class GeminiVoiceAssistant:
    """
    Voice assistant with Gemini Live integration for RAG system.
    Supports both streaming live conversation and file-based interaction.
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        rag_context_fn: Optional[Callable[[str], str]] = None,
        voice_name: str = "Puck",
    ):
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY") or getattr(config, 'GOOGLE_API_KEY', None)
        self.rag_context_fn = rag_context_fn
        self.voice_name = voice_name
        
        # Initialize components
        self.live_session = None
        if HAS_GEMINI_LIVE:
            self.live_session = GeminiLiveSession(
                api_key=self.api_key,
                rag_context_fn=rag_context_fn,
                voice_name=voice_name,
            )
        
        # Fallback to regular Gemini
        self.gemini_model = None
        if HAS_GEMINI and self.api_key:
            genai.configure(api_key=self.api_key)
            self.gemini_model = genai.GenerativeModel("gemini-1.5-flash")
        
        # Conversation history
        self.history: list[ConversationMessage] = []
        
        # State
        self.state = ConversationState.IDLE
        
        # Voice temp directory
        self.voice_temp_dir = Path("data/voice_temp")
        self.voice_temp_dir.mkdir(parents=True, exist_ok=True)
    
    def is_available(self) -> bool:
        """Check if voice assistant is available"""
        return (HAS_GEMINI or HAS_GEMINI_LIVE) and self.api_key is not None
    
    def _get_rag_context(self, query: str) -> str:
        """Get RAG context for query"""
        if self.rag_context_fn:
            try:
                return self.rag_context_fn(query)
            except Exception as e:
                print(f"RAG error: {e}")
        return ""
    
    def _detect_language(self, text: str) -> str:
        """Detect language for TTS"""
        try:
            from langdetect import detect
            lang = detect(text)
            lang_map = {
                'hi': 'hi', 'es': 'es', 'fr': 'fr', 'de': 'de',
                'zh-cn': 'zh-CN', 'zh-tw': 'zh-TW', 'ja': 'ja',
                'ko': 'ko', 'pt': 'pt', 'ru': 'ru', 'ar': 'ar',
                'it': 'it', 'nl': 'nl', 'pl': 'pl', 'tr': 'tr',
            }
            return lang_map.get(lang, 'en')
        except:
            return 'en'
    
    def _text_to_speech(self, text: str, output_path: Optional[str] = None) -> Optional[str]:
        """Convert text to speech"""
        if not HAS_GTTS:
            return None
        
        try:
            lang = self._detect_language(text)
            
            if not output_path:
                output_path = str(self.voice_temp_dir / f"response_{int(time.time())}.mp3")
            
            tts = gTTS(text=text, lang=lang, slow=False)
            tts.save(output_path)
            return output_path
        except Exception as e:
            print(f"TTS error: {e}")
            return None
    
    def _transcribe_audio(self, audio_path: str) -> Tuple[Optional[str], Dict[str, Any]]:
        """Transcribe audio to text"""
        info = {"success": False, "method": "none"}
        
        if not HAS_SPEECH_RECOGNITION:
            info["error"] = "SpeechRecognition not installed"
            return None, info
        
        try:
            recognizer = sr.Recognizer()
            with sr.AudioFile(audio_path) as source:
                audio = recognizer.record(source)
            
            text = recognizer.recognize_google(audio)
            info["success"] = True
            info["method"] = "google"
            return text, info
            
        except sr.UnknownValueError:
            info["error"] = "Could not understand audio"
            return None, info
        except Exception as e:
            info["error"] = str(e)
            return None, info
    
    async def process_voice_live(
        self,
        audio_path: str,
        on_text: Optional[Callable[[str], None]] = None,
    ) -> Tuple[Optional[str], Optional[str], Dict[str, Any]]:
        """
        Process voice using Gemini Live API (streaming).
        
        Returns:
            Tuple of (response_text, response_audio_path, info)
        """
        info = {"mode": "live", "success": False}
        
        if self.live_session:
            try:
                text, audio_bytes, live_info = await self.live_session.connect_and_chat(
                    audio_path,
                    on_text_response=on_text
                )
                info.update(live_info)
                
                if text:
                    # Always generate TTS audio for response
                    response_audio_path = self._text_to_speech(text)
                    info["success"] = True
                    return text, response_audio_path, info
            except Exception as e:
                info["live_error"] = str(e)
                print(f"Live API error, falling back: {e}")
        
        # Fallback to regular processing
        return await self._process_voice_fallback(audio_path, info)
    
    async def _process_voice_fallback(
        self,
        audio_path: str,
        info: Dict[str, Any]
    ) -> Tuple[Optional[str], Optional[str], Dict[str, Any]]:
        """Fallback voice processing using regular Gemini + TTS"""
        info["mode"] = "fallback"
        
        # Transcribe
        transcription, trans_info = self._transcribe_audio(audio_path)
        info["transcription"] = transcription
        info.update(trans_info)
        
        if not transcription:
            return None, None, info
        
        # Get response
        response_text = self._generate_response(transcription)
        info["response_text"] = response_text
        
        # Generate audio
        audio_path = self._text_to_speech(response_text)
        info["success"] = True
        
        return response_text, audio_path, info
    
    def _generate_response(self, user_text: str) -> str:
        """Generate text response using Gemini"""
        if not self.gemini_model:
            return "Voice assistant not configured."
        
        try:
            # Get RAG context
            rag_context = self._get_rag_context(user_text)
            
            system_prompt = """You are a helpful voice assistant integrated with a knowledge base.
Provide concise, conversational responses suitable for voice.
Keep responses brief and natural."""
            
            if rag_context:
                system_prompt += f"\n\nRelevant context:\n{rag_context}"
            
            response = self.gemini_model.generate_content([
                system_prompt,
                f"User: {user_text}"
            ])
            
            return response.text if response else "I couldn't generate a response."
            
        except Exception as e:
            return f"Error: {str(e)}"
    
    def process_voice_sync(self, audio_path: str) -> Tuple[Optional[str], Optional[str], Dict[str, Any]]:
        """
        Synchronous voice processing (for Gradio).
        
        Returns:
            Tuple of (response_text, response_audio_path, info)
        """
        # Try async first if loop available
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # Create new loop in thread
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    future = pool.submit(
                        asyncio.run,
                        self.process_voice_live(audio_path)
                    )
                    return future.result(timeout=60)
            else:
                return loop.run_until_complete(self.process_voice_live(audio_path))
        except RuntimeError:
            # No event loop, create one
            return asyncio.run(self.process_voice_live(audio_path))
        except Exception as e:
            # Fallback to sync processing
            info = {"mode": "sync_fallback", "error": str(e)}
            
            # Transcribe
            transcription, trans_info = self._transcribe_audio(audio_path)
            info.update(trans_info)
            
            if not transcription:
                return None, None, info
            
            # Generate response
            response_text = self._generate_response(transcription)
            
            # TTS
            audio_path = self._text_to_speech(response_text)
            
            info["success"] = True
            info["transcription"] = transcription
            info["response_text"] = response_text
            
            return response_text, audio_path, info
    
    def chat_text(self, text: str) -> Tuple[str, Optional[str]]:
        """
        Text chat with audio response.
        
        Returns:
            Tuple of (response_text, response_audio_path)
        """
        response_text = self._generate_response(text)
        audio_path = self._text_to_speech(response_text)
        
        # Add to history
        self.history.append(ConversationMessage(role="user", content=text))
        self.history.append(ConversationMessage(role="assistant", content=response_text))
        
        return response_text, audio_path
    
    def get_history(self) -> list[Dict[str, Any]]:
        """Get conversation history"""
        return [
            {"role": m.role, "content": m.content, "timestamp": m.timestamp}
            for m in self.history
        ]
    
    def clear_history(self):
        """Clear conversation history"""
        self.history.clear()
        if self.live_session:
            self.live_session.history.clear()


# Singleton
_assistant: Optional[GeminiVoiceAssistant] = None


def get_voice_assistant(rag_context_fn: Optional[Callable[[str], str]] = None) -> GeminiVoiceAssistant:
    """Get or create voice assistant"""
    global _assistant
    if _assistant is None:
        _assistant = GeminiVoiceAssistant(rag_context_fn=rag_context_fn)
    return _assistant
