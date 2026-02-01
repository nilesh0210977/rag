"""
Aesthetic Gradio UI for Hybrid RAG System
Modern chat interface with document upload, web crawling, multilingual support, and voice capabilities
"""
import gradio as gr
from typing import List, Tuple, Optional
import time
import tempfile
import os
from pathlib import Path

# Try to import speech recognition for STT
try:
    import speech_recognition as sr
    HAS_SPEECH_RECOGNITION = True
except ImportError:
    HAS_SPEECH_RECOGNITION = False
    print("⚠️ SpeechRecognition not available for mic input. Install: pip install SpeechRecognition")

from rag_engine import rag_engine
from hybrid_retriever import hybrid_retriever
from multilingual import detect_language, LANGUAGE_NAMES
import config

# Try to import voice assistant
try:
    from voice_assistant import GeminiVoiceAssistant
    VOICE_AVAILABLE = True
except ImportError:
    VOICE_AVAILABLE = False
    print("⚠️ Voice assistant not available. Install: pip install google-generativeai gTTS SpeechRecognition")

# Custom CSS for aesthetic UI
CUSTOM_CSS = """
/* Main theme colors */
:root {
    --primary-color: #6366f1;
    --primary-hover: #4f46e5;
    --secondary-color: #8b5cf6;
    --accent-color: #06b6d4;
    --background-dark: #0f172a;
    --background-card: #1e293b;
    --text-primary: #f1f5f9;
    --text-secondary: #94a3b8;
    --border-color: #334155;
    --success-color: #10b981;
    --warning-color: #f59e0b;
    --error-color: #ef4444;
}

/* Global styles */
.gradio-container {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0f172a 100%) !important;
    min-height: 100vh;
}

/* Header styling */
.header-container {
    background: linear-gradient(90deg, rgba(99, 102, 241, 0.1) 0%, rgba(139, 92, 246, 0.1) 100%);
    border: 1px solid rgba(99, 102, 241, 0.3);
    border-radius: 16px;
    padding: 24px;
    margin-bottom: 20px;
    backdrop-filter: blur(10px);
}

.header-title {
    font-size: 2.5rem;
    font-weight: 700;
    background: linear-gradient(90deg, #6366f1, #8b5cf6, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 8px;
}

.header-subtitle {
    color: #94a3b8;
    font-size: 1rem;
}

/* Chat container */
.chat-container {
    border: 1px solid #334155;
    border-radius: 16px;
    background: rgba(30, 41, 59, 0.8);
    backdrop-filter: blur(10px);
}

/* Input styling */
.input-container textarea {
    background: rgba(30, 41, 59, 0.9) !important;
    border: 2px solid #334155 !important;
    border-radius: 12px !important;
    color: #f1f5f9 !important;
    font-size: 1rem !important;
    transition: all 0.3s ease !important;
}

.input-container textarea:focus {
    border-color: #6366f1 !important;
    box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.2) !important;
}

/* Button styling */
.primary-btn {
    background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
    border: none !important;
    border-radius: 12px !important;
    color: white !important;
    font-weight: 600 !important;
    padding: 12px 24px !important;
    transition: all 0.3s ease !important;
}

.primary-btn:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(99, 102, 241, 0.4) !important;
}

.secondary-btn {
    background: rgba(51, 65, 85, 0.8) !important;
    border: 1px solid #475569 !important;
    border-radius: 12px !important;
    color: #f1f5f9 !important;
    font-weight: 500 !important;
    transition: all 0.3s ease !important;
}

.secondary-btn:hover {
    background: rgba(71, 85, 105, 0.9) !important;
    border-color: #6366f1 !important;
}

/* Mic button styling */
.mic-btn {
    background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%) !important;
    border: none !important;
    border-radius: 50% !important;
    width: 45px !important;
    height: 45px !important;
    min-width: 45px !important;
    padding: 0 !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    font-size: 1.2rem !important;
    transition: all 0.3s ease !important;
    cursor: pointer !important;
}

.mic-btn:hover {
    transform: scale(1.1) !important;
    box-shadow: 0 4px 15px rgba(239, 68, 68, 0.4) !important;
}

.mic-btn.recording {
    animation: pulse-mic 1s infinite !important;
}

@keyframes pulse-mic {
    0%, 100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.6); }
    50% { box-shadow: 0 0 0 12px rgba(239, 68, 68, 0); }
}

/* Hidden audio input */
#chat-mic-input {
    display: none !important;
}

#chat-mic-input .record-button {
    background: linear-gradient(135deg, #ef4444 0%, #dc2626 100%) !important;
    border-radius: 50% !important;
}

#chat-mic-input audio {
    display: none !important;
}

/* Voice button styling */
.voice-btn {
    background: linear-gradient(135deg, #10b981 0%, #059669 100%) !important;
    animation: pulse 2s infinite;
}

@keyframes pulse {
    0%, 100% { box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.4); }
    50% { box-shadow: 0 0 0 10px rgba(16, 185, 129, 0); }
}

/* Language badge */
.lang-badge {
    display: inline-block;
    padding: 4px 12px;
    background: linear-gradient(135deg, #8b5cf6 0%, #6366f1 100%);
    border-radius: 20px;
    font-size: 0.8rem;
    color: white;
    margin-left: 8px;
}

/* Tab styling */
.tabs {
    background: transparent !important;
}

.tab-nav {
    background: rgba(30, 41, 59, 0.5) !important;
    border-radius: 12px !important;
    padding: 4px !important;
    border: 1px solid #334155 !important;
}

.tab-nav button {
    background: transparent !important;
    color: #94a3b8 !important;
    border-radius: 8px !important;
    font-weight: 500 !important;
    transition: all 0.3s ease !important;
}

.tab-nav button.selected {
    background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
    color: white !important;
}

/* Card styling */
.card {
    background: rgba(30, 41, 59, 0.8);
    border: 1px solid #334155;
    border-radius: 16px;
    padding: 20px;
    backdrop-filter: blur(10px);
}

/* File upload styling */
.upload-container {
    border: 2px dashed #475569 !important;
    border-radius: 16px !important;
    background: rgba(30, 41, 59, 0.5) !important;
    transition: all 0.3s ease !important;
}

.upload-container:hover {
    border-color: #6366f1 !important;
    background: rgba(99, 102, 241, 0.1) !important;
}

/* Label styling */
label {
    color: #f1f5f9 !important;
    font-weight: 500 !important;
}

/* Scrollbar styling */
::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}

::-webkit-scrollbar-track {
    background: #1e293b;
    border-radius: 4px;
}

::-webkit-scrollbar-thumb {
    background: #475569;
    border-radius: 4px;
}

::-webkit-scrollbar-thumb:hover {
    background: #6366f1;
}
"""


class RAGChatbot:
    """
    Gradio-based RAG Chatbot with aesthetic UI, multilingual support, and voice capabilities
    """
    
    def __init__(self):
        self.chat_history = []
        self.voice_assistant = None
        self._init_voice()
    
    def _init_voice(self):
        """Initialize voice assistant with RAG context function"""
        if VOICE_AVAILABLE and config.GOOGLE_API_KEY:
            try:
                # Create RAG context function
                def get_rag_context(query: str) -> str:
                    """Get RAG context for voice queries"""
                    try:
                        response, sources = rag_engine.query(query, top_k=3)
                        # Return just the context, not full response
                        context_parts = []
                        for src in sources[:3]:
                            if 'content' in src:
                                context_parts.append(src['content'][:500])
                        return "\n\n".join(context_parts)
                    except:
                        return ""
                
                self.voice_assistant = GeminiVoiceAssistant(
                    api_key=config.GOOGLE_API_KEY,
                    rag_context_fn=get_rag_context
                )
                print("✅ Gemini Live Voice assistant initialized")
            except Exception as e:
                print(f"⚠️ Voice assistant init failed: {e}")
                self.voice_assistant = None
    
    def speech_to_text(self, audio_path) -> Tuple[str, None]:
        """Convert speech to text for chat input"""
        if audio_path is None:
            return "", None
        
        try:
            import speech_recognition as sr
            recognizer = sr.Recognizer()
            with sr.AudioFile(audio_path) as source:
                audio = recognizer.record(source)
            text = recognizer.recognize_google(audio)
            return text, None  # Return text and clear audio
        except Exception as e:
            print(f"STT Error: {e}")
            return "", None
    
    def chat(self, message: str, history):
        """Process chat message and return response (multilingual)"""
        if not message.strip():
            return "", history
        
        import re
        
        # Detect language
        detected_lang, confidence = detect_language(message)
        lang_name = LANGUAGE_NAMES.get(detected_lang, 'English')
        
        # Check if it's transliterated (Roman script for non-English language)
        is_transliterated = False
        if detected_lang != 'en':
            roman_chars = len(re.findall(r'[a-zA-Z]', message))
            total_alpha = len(re.findall(r'\w', message))
            if total_alpha > 0 and roman_chars / total_alpha > 0.8:
                is_transliterated = True
        
        # Query RAG system
        response, sources = rag_engine.query(message)
        
        # Add language indicator if not English
        if detected_lang != 'en' and confidence > 0.5:
            if is_transliterated:
                lang_indicator = f"\n\n🌐 *Detected: {lang_name} (transliterated) → Responding in native script*"
            else:
                lang_indicator = f"\n\n🌐 *Detected: {lang_name}*"
        else:
            lang_indicator = ""
        
        # Format sources info
        if sources:
            source_info = "\n\n---\n📚 **Sources:**\n"
            for i, src in enumerate(sources[:3], 1):
                source_methods = ", ".join(src.get("sources", ["unknown"]))
                metadata = src.get("metadata", {})
                source_name = metadata.get("source", metadata.get("url", "Knowledge Base"))[:50]
                source_info += f"- [{i}] *{source_name}* (via {source_methods})\n"
            response += source_info
        
        response += lang_indicator
        
        history = history or []
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": response})
        return "", history
    
    def voice_chat(self, audio_input, conversation_history):
        """Process voice input and return voice response with conversation update"""
        if not VOICE_AVAILABLE or not self.voice_assistant:
            return None, "❌ Voice assistant not available. Set GOOGLE_API_KEY.", conversation_history or []
        
        if audio_input is None:
            return None, "🎤 Please record or speak your question", conversation_history or []
        
        try:
            # Process voice through Gemini Live + RAG
            response_text, audio_path, info = self.voice_assistant.process_voice_sync(audio_input)
            
            transcription = info.get('transcription', '')
            mode = info.get('mode', 'unknown')
            
            if not response_text and not transcription:
                return None, "🔇 **No speech detected.** Speak clearly and try again.", conversation_history or []
            
            if not response_text:
                return None, "❌ Could not generate response. Try again.", conversation_history or []
            
            # Update conversation history
            conversation_history = conversation_history or []
            conversation_history.append({"role": "user", "content": f"🎤 {transcription}"})
            conversation_history.append({"role": "assistant", "content": response_text})
            
            # Build status message
            mode_icon = "🚀" if mode == "live" else "⚡"
            status = f"{mode_icon} **Gemini {'Live' if mode == 'live' else 'Flash'}** • 🎤 You: \"{transcription[:80]}...\""
            
            return audio_path, status, conversation_history
            
        except Exception as e:
            return None, f"❌ Voice error: {str(e)}", conversation_history or []
    
    def ingest_url(self, url: str, max_depth: int, max_pages: int) -> str:
        """Crawl and ingest URL"""
        if not url.strip():
            return "❌ Please enter a valid URL"
        
        try:
            result = rag_engine.ingest_url(url, max_depth=int(max_depth), max_pages=int(max_pages))
            
            if result["status"] == "success":
                return f"""✅ **Successfully crawled website!**

📊 **Statistics:**
- Pages crawled: {result.get('pages_crawled', 0)}
- Chunks created: {result.get('chunks_created', 0)}
- Source: {result.get('source_url', url)}

The content is now available for querying!"""
            else:
                return f"❌ **Error:** {result.get('message', 'Unknown error')}"
        except Exception as e:
            return f"❌ **Error:** {str(e)}"
    
    def ingest_pdf(self, file) -> str:
        """Process and ingest PDF"""
        if file is None:
            return "❌ Please upload a PDF file"
        
        try:
            # Handle both file path string and file object
            file_path = file if isinstance(file, str) else file.name
            result = rag_engine.ingest_pdf(file_path)
            
            if result["status"] == "success":
                return f"""✅ **Successfully processed PDF!**

📄 **File:** {result.get('filename', 'Unknown')}
📊 **Statistics:**
- Pages: {result.get('pages', 0)}
- Chunks created: {result.get('chunks_created', 0)}

The content is now available for querying!"""
            else:
                return f"❌ **Error:** {result.get('message', 'Unknown error')}"
        except Exception as e:
            return f"❌ **Error:** {str(e)}"
    
    def ingest_text(self, text: str, source_name: str) -> str:
        """Ingest raw text"""
        if not text.strip():
            return "❌ Please enter some text"
        
        try:
            result = rag_engine.ingest_text(text, source=source_name or "Manual Input")
            
            if result["status"] == "success":
                return f"""✅ **Successfully ingested text!**

📊 **Statistics:**
- Source: {result.get('source', 'Manual Input')}
- Chunks created: {result.get('chunks_created', 0)}

The content is now available for querying!"""
            else:
                return f"❌ **Error:** {result.get('message', 'Unknown error')}"
        except Exception as e:
            return f"❌ **Error:** {str(e)}"
    
    def get_stats(self) -> str:
        """Get system statistics"""
        stats = rag_engine.get_stats()
        
        vector_count = stats.get("vector_store", {}).get("document_count", 0)
        bm25_count = stats.get("bm25_index", {}).get("document_count", 0)
        graph_nodes = stats.get("knowledge_graph", {}).get("node_count", 0)
        graph_edges = stats.get("knowledge_graph", {}).get("edge_count", 0)
        
        return f"""## 📊 System Statistics

### Vector Store (Dense Retrieval)
- **Documents:** {vector_count}

### BM25 Index (Sparse Retrieval)
- **Documents:** {bm25_count}

### Knowledge Graph
- **Entities (Nodes):** {graph_nodes}
- **Relationships (Edges):** {graph_edges}

### LLM Provider
- **Active:** {stats.get('llm_provider', 'Not configured')}
"""
    
    def clear_data(self) -> str:
        """Clear all data"""
        try:
            rag_engine.clear_all_data()
            return "✅ All data has been cleared successfully!"
        except Exception as e:
            return f"❌ Error clearing data: {str(e)}"


def create_ui() -> gr.Blocks:
    """Create the Gradio UI"""
    
    chatbot = RAGChatbot()
    
    # Create theme
    theme = gr.themes.Base(
        primary_hue="indigo",
        secondary_hue="purple",
        neutral_hue="slate",
    )
    
    with gr.Blocks(
        title="🧠 Hybrid RAG Assistant",
        theme=theme,
        css=CUSTOM_CSS
    ) as demo:
        
        # Header
        gr.HTML("""
        <div class="header-container">
            <div class="header-title">🧠 Hybrid RAG Assistant</div>
            <div class="header-subtitle">
                🌐 Multilingual • 🎤 Voice-Enabled • Dense + BM25 + Knowledge Graph | 
                Upload PDFs • Crawl Websites • Ask in Any Language
            </div>
        </div>
        """)
        
        with gr.Tabs() as tabs:
            # Chat Tab
            with gr.TabItem("💬 Chat", id="chat"):
                with gr.Row():
                    with gr.Column(scale=4):
                        chat_display = gr.Chatbot(
                            label="Chat",
                            height=500,
                            show_label=False,
                        )
                        
                        with gr.Row():
                            chat_input = gr.Textbox(
                                placeholder="Ask me anything in any language... (हिंदी, Español, 中文, العربية, etc.)",
                                show_label=False,
                                container=False,
                                scale=8,
                            )
                            mic_btn = gr.Button("🎤", elem_classes=["mic-btn"], scale=0)
                            send_btn = gr.Button("Send", variant="primary", scale=1)
                        
                        # State to track mic visibility
                        mic_visible = gr.State(False)
                        
                        # Hidden audio recorder
                        mic_audio = gr.Audio(
                            sources=["microphone"],
                            type="filepath",
                            label="🎤 Click to record, then click Stop when done",
                            visible=False,
                        )
                        
                        mic_status = gr.Markdown("", visible=False)
                        
                        gr.Examples(
                            examples=[
                                "What are the main topics in my documents?",
                                "इस दस्तावेज़ का सारांश दें",  # Hindi: Summarize this document
                                "¿Cuáles son los puntos clave?",  # Spanish: What are the key points?
                                "总结一下主要内容",  # Chinese: Summarize the main content
                                "Zusammenfassung bitte",  # German: Summary please
                            ],
                            inputs=chat_input,
                            label="💡 Example Questions (Multiple Languages)"
                        )
                    
                    with gr.Column(scale=1):
                        gr.Markdown("### ⚙️ Retrieval Options")
                        use_dense = gr.Checkbox(label="Dense (Semantic)", value=True)
                        use_bm25 = gr.Checkbox(label="BM25 (Keyword)", value=True)
                        use_graph = gr.Checkbox(label="Knowledge Graph", value=True)
                        top_k = gr.Slider(minimum=1, maximum=10, value=5, step=1, label="Results Count")
                        
                        gr.Markdown("### 🌐 Language")
                        gr.Markdown("*Auto-detected from your query*")
                        
                        clear_chat_btn = gr.Button("🗑️ Clear Chat", variant="secondary")
            
            # Voice Tab - Gemini Live
            with gr.TabItem("🎤 Voice Chat", id="voice"):
                gr.Markdown("""
                ### 🎤 Gemini Live Voice Conversation
                
                **Speak naturally and get instant voice responses!**
                Powered by **Gemini 2.0 Flash** with your **RAG Knowledge Base**.
                
                ✨ **How it works:**
                1. 🎙️ Click the microphone and speak your question
                2. 🚀 Gemini Live processes your voice in real-time
                3. 📚 Your knowledge base provides context
                4. 🔊 Get a natural voice response instantly!
                
                🌐 **Multilingual:** Speak in any language - Hindi, Spanish, French, German, Chinese, Japanese, and more!
                """)
                
                with gr.Row():
                    with gr.Column(scale=2):
                        voice_input = gr.Audio(
                            sources=["microphone"],
                            type="filepath",
                            label="🎙️ Speak your question",
                            streaming=False,
                        )
                        with gr.Row():
                            voice_btn = gr.Button(
                                "🚀 Ask Gemini Live", 
                                variant="primary", 
                                elem_classes=["voice-btn"], 
                                scale=2
                            )
                    
                    with gr.Column(scale=2):
                        voice_output = gr.Audio(
                            label="🔊 Voice Response",
                            type="filepath",
                            autoplay=True,
                        )
                
                voice_status = gr.Markdown("*🎙️ Click the microphone, speak your question, then click 'Ask Gemini Live'*")
                
                # Conversation display
                with gr.Accordion("💬 Conversation Transcript", open=True):
                    conversation_display = gr.Chatbot(
                        label="Voice Conversation",
                        height=200,
                        show_label=False,
                    )
                
                gr.Markdown("""
                ---
                **💡 Tips for best results:**
                - 🎙️ Speak clearly and naturally
                - ⏱️ Wait for the microphone indicator before speaking
                - 🌐 Speak in any language - responses match your language
                - 📚 Ask questions about your uploaded documents
                """)
                
                if not VOICE_AVAILABLE:
                    gr.Markdown("""
                    ⚠️ **Voice features require setup:**
                    ```bash
                    pip install google-generativeai google-genai gTTS SpeechRecognition
                    export GOOGLE_API_KEY="your-api-key"
                    ```
                    """)
            
            # Data Sources Tab
            with gr.TabItem("📚 Add Knowledge", id="sources"):
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### 🌐 Crawl Website")
                        url_input = gr.Textbox(
                            label="Website URL",
                            placeholder="https://example.com",
                        )
                        with gr.Row():
                            crawl_depth = gr.Slider(minimum=1, maximum=3, value=2, step=1, label="Crawl Depth")
                            crawl_pages = gr.Slider(minimum=5, maximum=50, value=20, step=5, label="Max Pages")
                        crawl_btn = gr.Button("🕷️ Crawl Website", variant="primary")
                        crawl_status = gr.Markdown()
                    
                    with gr.Column():
                        gr.Markdown("### 📄 Upload PDF")
                        pdf_upload = gr.File(
                            label="Drop PDF here",
                            file_types=[".pdf"],
                        )
                        pdf_btn = gr.Button("📤 Process PDF", variant="primary")
                        pdf_status = gr.Markdown()
                
                gr.Markdown("---")
                
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("### ✏️ Add Text Directly")
                        text_input = gr.Textbox(
                            label="Text Content",
                            placeholder="Paste your text here...",
                            lines=8,
                        )
                        source_name = gr.Textbox(
                            label="Source Name (optional)",
                            placeholder="e.g., Company Policy Document",
                        )
                        text_btn = gr.Button("📝 Add Text", variant="primary")
                        text_status = gr.Markdown()
            
            # Statistics Tab
            with gr.TabItem("📊 Statistics", id="stats"):
                stats_display = gr.Markdown()
                with gr.Row():
                    refresh_stats_btn = gr.Button("🔄 Refresh Stats", variant="secondary")
                    clear_data_btn = gr.Button("🗑️ Clear All Data", variant="stop")
                clear_status = gr.Markdown()
        
        # Event handlers
        send_btn.click(
            chatbot.chat,
            inputs=[chat_input, chat_display],
            outputs=[chat_input, chat_display]
        )
        
        chat_input.submit(
            chatbot.chat,
            inputs=[chat_input, chat_display],
            outputs=[chat_input, chat_display]
        )
        
        # Mic button click - toggle audio recorder visibility
        def toggle_mic_recorder(is_visible):
            new_visible = not is_visible
            status_text = "🎤 *Click the microphone icon to record, then Stop when done*" if new_visible else ""
            return new_visible, gr.update(visible=new_visible), gr.update(value=status_text, visible=new_visible)
        
        mic_btn.click(
            toggle_mic_recorder,
            inputs=[mic_visible],
            outputs=[mic_visible, mic_audio, mic_status]
        )
        
        # Mic STT handler - converts speech to text in chat input
        def process_audio_and_hide(audio_path):
            if audio_path is None:
                return "", None, False, gr.update(visible=False), gr.update(visible=False)
            text, _ = chatbot.speech_to_text(audio_path)
            return text, None, False, gr.update(visible=False), gr.update(visible=False)
        
        mic_audio.stop_recording(
            process_audio_and_hide,
            inputs=[mic_audio],
            outputs=[chat_input, mic_audio, mic_visible, mic_audio, mic_status]
        )
        
        clear_chat_btn.click(
            lambda: [],
            outputs=[chat_display]
        )
        
        # Voice handlers - Gemini Live
        voice_btn.click(
            chatbot.voice_chat,
            inputs=[voice_input, conversation_display],
            outputs=[voice_output, voice_status, conversation_display]
        )
        
        crawl_btn.click(
            chatbot.ingest_url,
            inputs=[url_input, crawl_depth, crawl_pages],
            outputs=[crawl_status]
        )
        
        pdf_btn.click(
            chatbot.ingest_pdf,
            inputs=[pdf_upload],
            outputs=[pdf_status]
        )
        
        text_btn.click(
            chatbot.ingest_text,
            inputs=[text_input, source_name],
            outputs=[text_status]
        )
        
        refresh_stats_btn.click(
            chatbot.get_stats,
            outputs=[stats_display]
        )
        
        clear_data_btn.click(
            chatbot.clear_data,
            outputs=[clear_status]
        )
        
        # Load initial stats
        demo.load(chatbot.get_stats, outputs=[stats_display])
    
    return demo


# Create and launch
app = create_ui()

if __name__ == "__main__":
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        show_error=True
    )
