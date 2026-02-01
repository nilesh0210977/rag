"""
LLM Integration for RAG responses
Supports OpenAI, Groq, and Google Gemini with Multilingual Support
"""
import os
from typing import Optional, Generator, List, Dict, Any
from abc import ABC, abstractmethod
import config
from multilingual import (
    detect_language, 
    get_multilingual_system_prompt,
    get_multilingual_rag_prompt,
    LANGUAGE_NAMES
)


class BaseLLM(ABC):
    """Base class for LLM providers"""
    
    @abstractmethod
    def generate(self, prompt: str, system_prompt: str = None, stream: bool = False) -> str:
        pass
    
    @abstractmethod
    def generate_stream(self, prompt: str, system_prompt: str = None) -> Generator[str, None, None]:
        pass


class OpenAILLM(BaseLLM):
    """OpenAI GPT integration"""
    
    def __init__(self, model: str = None, api_key: str = None):
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=api_key or config.OPENAI_API_KEY)
            self.model = model or config.OPENAI_MODEL
        except ImportError:
            raise ImportError("openai package not installed. Run: pip install openai")
    
    def generate(self, prompt: str, system_prompt: str = None, stream: bool = False) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.7,
            max_tokens=2000
        )
        
        return response.choices[0].message.content
    
    def generate_stream(self, prompt: str, system_prompt: str = None) -> Generator[str, None, None]:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.7,
            max_tokens=2000,
            stream=True
        )
        
        for chunk in response:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


class GroqLLM(BaseLLM):
    """Groq LLM integration (fast inference)"""
    
    def __init__(self, model: str = None, api_key: str = None):
        try:
            from groq import Groq
            self.client = Groq(api_key=api_key or config.GROQ_API_KEY)
            self.model = model or config.GROQ_MODEL
        except ImportError:
            raise ImportError("groq package not installed. Run: pip install groq")
    
    def generate(self, prompt: str, system_prompt: str = None, stream: bool = False) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.7,
            max_tokens=2000
        )
        
        return response.choices[0].message.content
    
    def generate_stream(self, prompt: str, system_prompt: str = None) -> Generator[str, None, None]:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.7,
            max_tokens=2000,
            stream=True
        )
        
        for chunk in response:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


class GeminiLLM(BaseLLM):
    """Google Gemini LLM integration with multilingual support"""
    
    def __init__(self, model: str = None, api_key: str = None):
        try:
            import google.generativeai as genai
            self.genai = genai
            
            api_key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise ValueError("GOOGLE_API_KEY or GEMINI_API_KEY not set")
            
            genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel(
                model_name=model or "gemini-2.5-flash-native-audio-preview-12-2025",
                generation_config={
                    "temperature": 0.7,
                    "top_p": 0.95,
                    "max_output_tokens": 2048,
                }
            )
        except ImportError:
            raise ImportError("google-generativeai not installed. Run: pip install google-generativeai")
    
    def generate(self, prompt: str, system_prompt: str = None, stream: bool = False) -> str:
        full_prompt = ""
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n"
        full_prompt += prompt
        
        response = self.model.generate_content(full_prompt)
        return response.text
    
    def generate_stream(self, prompt: str, system_prompt: str = None) -> Generator[str, None, None]:
        full_prompt = ""
        if system_prompt:
            full_prompt = f"{system_prompt}\n\n"
        full_prompt += prompt
        
        response = self.model.generate_content(full_prompt, stream=True)
        for chunk in response:
            if chunk.text:
                yield chunk.text


def get_llm(provider: str = None) -> BaseLLM:
    """
    Get LLM instance based on provider
    
    Args:
        provider: 'openai', 'groq', or 'gemini' (defaults to config setting)
        
    Returns:
        LLM instance
    """
    provider = provider or config.LLM_PROVIDER
    
    if provider.lower() == "openai":
        return OpenAILLM()
    elif provider.lower() == "groq":
        return GroqLLM()
    elif provider.lower() == "gemini":
        return GeminiLLM()
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")


# Multilingual RAG System Prompts
RAG_SYSTEM_PROMPT = """You are a helpful multilingual AI assistant with access to a knowledge base. 
Your task is to answer questions based on the provided context.

Guidelines:
1. ALWAYS respond in the SAME LANGUAGE as the user's question
2. If the user writes in transliterated form (e.g., Hindi in English letters like "mujhe batao"), respond in the NATIVE SCRIPT (e.g., Hindi in Devanagari)
3. If the user asks in Hindi, respond in Hindi script. If in Spanish, respond in Spanish, etc.
4. Answer based ONLY on the provided context when possible
5. If the context doesn't contain enough information, say so clearly (in the user's language)
6. Be concise but comprehensive
7. Format your response clearly using markdown when appropriate

Remember: Match the user's intended language (detect transliteration) and respond in native script."""


def create_rag_prompt(query: str, context: str) -> str:
    """Create a multilingual RAG prompt with context, supports transliteration"""
    import re
    # Detect language of the query
    detected_lang, confidence = detect_language(query)
    
    # Check if it's transliterated (Roman script for non-English language)
    is_transliterated = False
    if detected_lang != 'en':
        roman_chars = len(re.findall(r'[a-zA-Z]', query))
        total_alpha = len(re.findall(r'\w', query))
        if total_alpha > 0 and roman_chars / total_alpha > 0.8:
            is_transliterated = True
    
    return get_multilingual_rag_prompt(query, context, detected_lang, is_transliterated)
