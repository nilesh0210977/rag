"""
Multilingual Support for RAG System
Handles language detection, translation, and multilingual responses
"""
import re
from typing import Optional, Tuple, Dict, Any

# Try to use langdetect for better accuracy
try:
    from langdetect import detect, detect_langs
    LANGDETECT_AVAILABLE = True
except ImportError:
    LANGDETECT_AVAILABLE = False


# Language detection patterns (fallback)
LANGUAGE_PATTERNS = {
    'hi': r'[\u0900-\u097F]',  # Hindi (Devanagari)
    'zh': r'[\u4e00-\u9fff]',  # Chinese
    'ja': r'[\u3040-\u309f\u30a0-\u30ff]',  # Japanese (Hiragana + Katakana)
    'ko': r'[\uac00-\ud7af]',  # Korean
    'ar': r'[\u0600-\u06FF]',  # Arabic
    'ru': r'[\u0400-\u04FF]',  # Russian (Cyrillic)
    'th': r'[\u0e00-\u0e7f]',  # Thai
    'bn': r'[\u0980-\u09FF]',  # Bengali
    'ta': r'[\u0B80-\u0BFF]',  # Tamil
    'te': r'[\u0C00-\u0C7F]',  # Telugu
    'mr': r'[\u0900-\u097F]',  # Marathi (shares Devanagari)
    'gu': r'[\u0A80-\u0AFF]',  # Gujarati
    'kn': r'[\u0C80-\u0CFF]',  # Kannada
    'ml': r'[\u0D00-\u0D7F]',  # Malayalam
    'pa': r'[\u0A00-\u0A7F]',  # Punjabi (Gurmukhi)
    'ur': r'[\u0600-\u06FF]',  # Urdu (shares Arabic script)
    'vi': r'[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]',  # Vietnamese
    'de': r'\b(und|der|die|das|ist|nicht|ich|sie|es|wir|ein|eine|zu|haben|werden)\b',  # German
    'fr': r'\b(le|la|les|de|du|des|et|est|que|qui|dans|pour|pas|une|un|je|vous|nous)\b',  # French
    'es': r'\b(el|la|los|las|de|en|que|y|es|un|una|por|con|para|del|al|se|no|más)\b',  # Spanish
    'pt': r'\b(o|a|os|as|de|em|que|é|um|uma|para|com|por|do|da|dos|das|não|se)\b',  # Portuguese
    'it': r'\b(il|la|i|le|di|che|è|un|una|per|con|non|sono|del|della|dei|delle)\b',  # Italian
    'nl': r'\b(de|het|een|van|in|is|dat|op|te|en|voor|met|zijn|wordt|aan|niet)\b',  # Dutch
    'pl': r'\b(i|w|na|do|z|się|nie|to|jest|że|co|jak|o|po|za|od|ale)\b',  # Polish
    'tr': r'\b(ve|bir|bu|için|ile|de|da|ne|var|olan|gibi|daha|çok|kadar)\b',  # Turkish
}

# Transliterated language patterns (Roman script for other languages)
# Note: Patterns should be specific enough to avoid false positives with English
TRANSLITERATION_PATTERNS = {
    'hi': [  # Hindi written in English (Hinglish/Romanized Hindi)
        r'\b(kya|kaise|kahan|kyun|kaun|kitna|kitne|kitni)\b',  # Question words
        r'\b(hai|hain|tha|thi|hoga|hogi|honge|rahega|rahegi)\b',  # Verb forms of 'to be'
        r'\b(mein|mujhe|tumhe|usse|isse|humko|tumko|unko|inko)\b',  # Pronouns with postpositions
        r'\b(aur|lekin|agar|toh|phir|abhi|yahan|wahan|isliye|kyunki)\b',  # Conjunctions/adverbs
        r'\b(karna|karta|karti|karte|karenge|karunga|karungi|karoge)\b',  # 'to do' forms
        r'\b(hona|hota|hoti|hote|hogi|honge|hoke)\b',  # 'to be' forms
        r'\b(jana|jata|jati|jate|jayega|jayegi|jaenge|jaoge|jaunga)\b',  # 'to go' forms
        r'\b(aana|aata|aati|aate|aayega|aayegi|aaenge|aaoge|aaunga)\b',  # 'to come' forms
        r'\b(dena|deta|deti|dete|dega|degi|denge|doge|dunga)\b',  # 'to give' forms
        r'\b(lena|leta|leti|lete|lega|legi|lenge|loge|lunga)\b',  # 'to take' forms
        r'\b(bolna|bolta|bolti|bolte|bolega|bolegi|bolenge|bolo)\b',  # 'to speak' forms
        r'\b(dekhna|dekhta|dekhti|dekhte|dekhega|dekhegi|dekhenge|dekho)\b',  # 'to see' forms
        r'\b(sunna|sunta|sunti|sunte|sunega|sunegi|sunenge|suno)\b',  # 'to hear' forms
        r'\b(samajhna|samajhta|samajhti|samajhte|samjha|samjhi|samjhe|samjho)\b',  # 'to understand'
        r'\b(batana|batata|batati|batate|batao|bataiye|batayega|batado)\b',  # 'to tell' forms
        r'\b(chahiye|chahte|chahti|chahunga|chahungi|chahoge)\b',  # 'want/need' forms
        r'\b(achha|acchi|achhe|bura|buri|bure|badiya)\b',  # 'good/bad' adjectives
        r'\b(bahut|thoda|zyada|sabse|bilkul|ekdum)\b',  # Adverbs (removed 'kam')
        r'\b(kuch|kahin|kabhi|hamesha|kabhie)\b',  # Indefinite pronouns (removed 'sab', 'koi')
        r'\b(main|mera|meri|mere|tumhara|tumhari|tumhare)\b',  # Personal pronouns (removed 'mai', 'tum')
        r'\b(aapka|aapki|aapke|uska|uski|uske)\b',  # Formal/3rd person pronouns (removed short ones)
        r'\b(iska|iski|iske|hamara|hamari|hamare)\b',  # This/We pronouns (removed short 'yeh', 'ye', 'hum')
        r'\b(nahi|nahin|sirf|bilkul)\b',  # Negation/emphasis (removed short 'mat', 'na', 'bhi', 'bas', 'hi')
        r'\b(pehle|baad|dusra|dusri|dusre|teesra|pichla|agla)\b',  # Ordinals/sequence
        r'\b(ghar|kaam|paani|khana|raat|waqt|jagah)\b',  # Common nouns (removed 'log', 'din')
        r'\b(zindagi|pyar|dost|duniya|sapna|khushi)\b',  # Abstract nouns (removed 'dil')
        r'\b(namaste|dhanyavad|shukriya|alvida|theek|sahi|galat)\b',  # Greetings/common words
    ],
    'ta': [  # Tamil written in English (Romanized Tamil)
        r'\b(enna|epdi|enga|yaar|evlo)\b',  # Question words (removed 'yen')
        r'\b(irukku|irukken|irukkanga|iruntha|irundha)\b',  # 'to be' forms
        r'\b(panna|pannunga|pannuren|pannuvom)\b',  # 'to do' forms
        r'\b(vanakkam|nandri|poidren|vanga|ponga)\b',  # Greetings
        r'\b(illai|aana|aanaa|thaan)\b',  # Negation/emphasis (removed short 'illa', 'um')
        r'\b(antha|intha|ethana)\b',  # Articles/pronouns (removed short 'oru', 'enna')
        r'\b(solluga|sollu|sonnen|sonnanga)\b',  # 'to say' forms
        r'\b(theriyum|theriyathu|therinjukkonga)\b',  # 'to know' forms
        r'\b(kudukka|kuduththa|kuduppom)\b',  # 'to give' forms (removed 'kudu')
        r'\b(vaanga|vanthom|varuvom)\b',  # 'to come' forms (removed 'vaa')
    ],
    'te': [  # Telugu written in English (Romanized Telugu)
        r'\b(enti|ekkada|enduku|evaru|entha)\b',  # Question words (removed 'ela')
        r'\b(undi|unnaru|undhi|undedi)\b',  # 'to be' forms
        r'\b(cheyyi|cheyyandi|chesthunna|chestharu)\b',  # 'to do' forms
        r'\b(namaskar|dhanyavadalu|velthunna)\b',  # Greetings
        r'\b(kaadu|ledu|kani|mariyu|kuda)\b',  # Negation/conjunctions
        r'\b(nenu|nuvvu|meeru|vaadu|aame|vaallu)\b',  # Pronouns
        r'\b(cheppandi|cheppu|cheppanu|chepparu)\b',  # 'to say' forms
    ],
    'bn': [  # Bengali written in English (Romanized Bengali)
        r'\b(ki|kemon|kothay|keno|ke|koto)\b',  # Question words
        r'\b(ache|achhi|achen|chhilo|chhilen)\b',  # 'to be' forms
        r'\b(kora|kori|korchi|korben|korbo)\b',  # 'to do' forms
        r'\b(namaskar|dhonyobad|asche|jabo)\b',  # Greetings
        r'\b(na|noi|kintu|ar|o|ta)\b',  # Negation/conjunctions
        r'\b(ami|tumi|apni|se|tara|amra)\b',  # Pronouns
        r'\b(bolo|bolchi|bolun|bollam)\b',  # 'to say' forms
    ],
    'mr': [  # Marathi written in English (Romanized Marathi)
        r'\b(kay|kasa|kashi|kuthe|ka|kon|kiti)\b',  # Question words
        r'\b(aahe|aahes|aahet|hota|hoti|hote)\b',  # 'to be' forms
        r'\b(karaycha|karto|karte|kartoy|karaych)\b',  # 'to do' forms
        r'\b(namaskar|dhanyavad|yeto|jato)\b',  # Greetings
        r'\b(nahi|pan|ani|mhanun|tar)\b',  # Negation/conjunctions
        r'\b(mi|tu|tumhi|to|ti|te|amhi)\b',  # Pronouns
        r'\b(sangaycha|sangto|sangte|sangitla)\b',  # 'to say' forms
    ],
    'gu': [  # Gujarati written in English (Romanized Gujarati)
        r'\b(shu|kem|kya|kyan|kone|ketlu)\b',  # Question words
        r'\b(chhe|chhu|chho|hatu|hati|hata)\b',  # 'to be' forms
        r'\b(karvu|karu|karo|karso|karish)\b',  # 'to do' forms
        r'\b(namaste|aabhar|aavjo|chalo)\b',  # Greetings
        r'\b(nahi|pan|ane|etle|to)\b',  # Negation/conjunctions
        r'\b(hu|tu|tame|te|teo|ame)\b',  # Pronouns
    ],
    'pa': [  # Punjabi written in English (Romanized Punjabi)
        r'\b(ki|kiven|kithe|kyon|kaun|kitna)\b',  # Question words
        r'\b(hai|hain|si|san|hove|hona)\b',  # 'to be' forms
        r'\b(karna|karda|kardi|karde|karanga)\b',  # 'to do' forms
        r'\b(sat sri akal|dhanyavaad|ji|haan)\b',  # Greetings
        r'\b(nahi|par|te|fer|vi)\b',  # Negation/conjunctions
        r'\b(mai|tu|tusi|oh|assi)\b',  # Pronouns
    ],
    'ur': [  # Urdu written in English (Romanized Urdu)
        r'\b(kya|kaise|kahan|kyun|kaun|kitna)\b',  # Question words (similar to Hindi)
        r'\b(hai|hain|tha|the|thi|hoga|hogi)\b',  # 'to be' forms
        r'\b(karna|karta|karti|karte|karenge)\b',  # 'to do' forms
        r'\b(salam|khuda hafiz|shukriya|jee)\b',  # Greetings
        r'\b(nahi|magar|aur|phir|lekin)\b',  # Negation/conjunctions
        r'\b(mujhe|aap|tum|woh|hum)\b',  # Pronouns
    ],
    'es': [  # Spanish written in English-like phonetics
        r'\b(como|donde|cuando|porque|quien|cuanto)\b',  # Question words
        r'\b(hola|gracias|adios|buenos|buenas)\b',  # Greetings
        r'\b(tengo|tienes|tiene|tenemos|tienen)\b',  # 'to have' forms
        r'\b(quiero|quieres|quiere|queremos)\b',  # 'to want' forms
        r'\b(puedo|puedes|puede|podemos)\b',  # 'can' forms
    ],
    'fr': [  # French
        r'\b(comment|ou|quand|pourquoi|qui|combien)\b',  # Question words
        r'\b(bonjour|merci|au revoir|salut|bonsoir)\b',  # Greetings
        r'\b(suis|est|sont|sommes|etes)\b',  # 'to be' forms
        r'\b(veux|veut|voulons|voulez|veulent)\b',  # 'to want' forms
        r'\b(peux|peut|pouvons|pouvez|peuvent)\b',  # 'can' forms
    ],
}

# Language names for display
LANGUAGE_NAMES = {
    'en': 'English',
    'hi': 'Hindi (हिन्दी)',
    'zh': 'Chinese (中文)',
    'zh-cn': 'Chinese (中文)',
    'zh-tw': 'Chinese (中文)',
    'ja': 'Japanese (日本語)',
    'ko': 'Korean (한국어)',
    'ar': 'Arabic (العربية)',
    'ru': 'Russian (Русский)',
    'th': 'Thai (ไทย)',
    'bn': 'Bengali (বাংলা)',
    'ta': 'Tamil (தமிழ்)',
    'te': 'Telugu (తెలుగు)',
    'mr': 'Marathi (मराठी)',
    'gu': 'Gujarati (ગુજરાતી)',
    'kn': 'Kannada (ಕನ್ನಡ)',
    'ml': 'Malayalam (മലയാളം)',
    'pa': 'Punjabi (ਪੰਜਾਬੀ)',
    'ur': 'Urdu (اردو)',
    'vi': 'Vietnamese (Tiếng Việt)',
    'de': 'German (Deutsch)',
    'fr': 'French (Français)',
    'es': 'Spanish (Español)',
    'pt': 'Portuguese (Português)',
    'it': 'Italian (Italiano)',
    'nl': 'Dutch (Nederlands)',
    'pl': 'Polish (Polski)',
    'tr': 'Turkish (Türkçe)',
}

# TTS language codes (for gTTS)
TTS_LANGUAGE_MAP = {
    'en': 'en',
    'hi': 'hi',
    'zh': 'zh-CN',
    'zh-cn': 'zh-CN',
    'zh-tw': 'zh-TW',
    'ja': 'ja',
    'ko': 'ko',
    'ar': 'ar',
    'ru': 'ru',
    'th': 'th',
    'bn': 'bn',
    'ta': 'ta',
    'te': 'te',
    'mr': 'mr',
    'gu': 'gu',
    'kn': 'kn',
    'ml': 'ml',
    'pa': 'pa',
    'ur': 'ur',
    'vi': 'vi',
    'de': 'de',
    'fr': 'fr',
    'es': 'es',
    'pt': 'pt',
    'it': 'it',
    'nl': 'nl',
    'pl': 'pl',
    'tr': 'tr',
}


def detect_language(text: str) -> Tuple[str, float]:
    """
    Detect the language of input text.
    Uses langdetect if available, falls back to pattern matching.
    Also detects transliterated text (e.g., Hindi written in English letters).
    
    Returns:
        Tuple of (language_code, confidence)
    """
    if not text or not text.strip():
        return 'en', 0.0
    
    text = text.strip()
    text_lower = text.lower()
    
    # First check for script-based languages (most reliable)
    script_languages = ['hi', 'zh', 'ja', 'ko', 'ar', 'ru', 'th', 'bn', 'ta', 'te', 'gu', 'kn', 'ml', 'pa']
    
    for lang in script_languages:
        pattern = LANGUAGE_PATTERNS.get(lang)
        if pattern:
            matches = re.findall(pattern, text)
            if matches:
                # Calculate confidence based on character ratio
                match_chars = sum(len(m) for m in matches)
                confidence = min(match_chars / len(text), 1.0)
                if confidence > 0.1:  # At least 10% of text in this script
                    return lang, confidence
    
    # Check for transliterated text (Roman script for other languages)
    # Only check if text is long enough and has enough words
    word_count = len(text.split())
    
    if word_count >= 2:  # Need at least 2 words to detect transliteration
        transliteration_scores = {}
        transliteration_match_counts = {}
        
        for lang, patterns in TRANSLITERATION_PATTERNS.items():
            total_matches = 0
            for pattern in patterns:
                matches = re.findall(pattern, text_lower, re.IGNORECASE)
                total_matches += len(matches)
            
            if total_matches > 0:
                # Score based on matches relative to word count
                score = total_matches / max(word_count, 1)
                transliteration_scores[lang] = score
                transliteration_match_counts[lang] = total_matches
        
        # If we found transliterated text, return the best match
        if transliteration_scores:
            best_lang = max(transliteration_scores, key=transliteration_scores.get)
            best_score = transliteration_scores[best_lang]
            match_count = transliteration_match_counts[best_lang]
            
            # Require at least 30% of words matching AND at least 2 matches for confidence
            # This prevents false positives from common words
            if best_score >= 0.3 and match_count >= 2:
                return best_lang, min(best_score, 0.95)
            # Or if 40%+ matches (even with 1 match in short text)
            elif best_score >= 0.4:
                return best_lang, min(best_score, 0.90)
    
    # Try langdetect for longer text (more accurate for longer text)

    if LANGDETECT_AVAILABLE and len(text) > 10:
        try:
            langs = detect_langs(text)
            if langs:
                best = langs[0]
                return str(best.lang), best.prob
        except:
            pass  # Fall back to pattern matching
    
    # Check for Vietnamese (special characters)
    vi_matches = re.findall(LANGUAGE_PATTERNS['vi'], text.lower())
    if vi_matches and len(vi_matches) > 2:
        return 'vi', 0.7
    
    # Check for European languages based on common words
    word_based_languages = ['de', 'fr', 'es', 'pt', 'it', 'nl', 'pl', 'tr']
    
    best_match = ('en', 0.0)
    for lang in word_based_languages:
        pattern = LANGUAGE_PATTERNS.get(lang)
        if pattern:
            matches = re.findall(pattern, text_lower)
            if matches:
                confidence = min(len(matches) / (len(text.split()) + 1), 1.0)
                if confidence > best_match[1] and confidence > 0.15:
                    best_match = (lang, confidence)
    
    if best_match[1] > 0.15:
        return best_match
    
    # Default to English
    return 'en', 0.5


def detect_transliterated_language(text: str) -> Tuple[str, float]:
    """
    Specifically detect transliterated text (text written in Roman script
    that belongs to another language like Hindi, Tamil, etc.)
    
    Returns:
        Tuple of (language_code, confidence) or ('en', 0.0) if no transliteration detected
    """
    if not text or not text.strip():
        return 'en', 0.0
    
    text_lower = text.lower().strip()
    
    scores = {}
    for lang, patterns in TRANSLITERATION_PATTERNS.items():
        total_matches = 0
        for pattern in patterns:
            matches = re.findall(pattern, text_lower, re.IGNORECASE)
            total_matches += len(matches)
        
        if total_matches > 0:
            word_count = len(text.split())
            score = total_matches / max(word_count, 1)
            scores[lang] = (total_matches, score)
    
    if scores:
        # Find the language with highest score
        best_lang = max(scores, key=lambda x: scores[x][1])
        match_count, score = scores[best_lang]
        
        if score >= 0.15 or match_count >= 2:
            return best_lang, min(score, 0.95)
    
    return 'en', 0.0


def get_multilingual_system_prompt(detected_language: str, is_transliterated: bool = False) -> str:
    """
    Generate a system prompt that instructs the LLM to respond in the detected language.
    If input is transliterated, instructs to respond in native script.
    """
    lang_name = LANGUAGE_NAMES.get(detected_language, 'English')
    
    # Native script names for transliteration
    native_scripts = {
        'hi': 'Devanagari (हिन्दी)',
        'ta': 'Tamil script (தமிழ்)',
        'te': 'Telugu script (తెలుగు)',
        'bn': 'Bengali script (বাংলা)',
        'mr': 'Devanagari (मराठी)',
        'gu': 'Gujarati script (ગુજરાતી)',
        'pa': 'Gurmukhi script (ਪੰਜਾਬੀ)',
        'ur': 'Urdu/Nastaliq script (اردو)',
        'kn': 'Kannada script (ಕನ್ನಡ)',
        'ml': 'Malayalam script (മലയാളം)',
    }
    
    if detected_language == 'en':
        return """You are a helpful AI assistant with access to a knowledge base.
Answer questions based on the provided context.
Be concise, accurate, and helpful."""
    
    # For transliterated input, respond in native script
    if is_transliterated and detected_language in native_scripts:
        native_script = native_scripts[detected_language]
        return f"""You are a multilingual AI assistant with access to a knowledge base.
The user is writing in transliterated {lang_name} (using Roman/English letters).

CRITICAL INSTRUCTIONS:
1. You MUST respond in {lang_name} using the NATIVE SCRIPT: {native_script}
2. Do NOT respond in English or Roman letters
3. Write your entire response in {native_script}
4. If technical terms don't have a good translation, you may transliterate them but write explanation in native script
5. Use culturally appropriate expressions for {lang_name}

Example: If user writes "mujhe batao ki yeh kya hai", respond in Hindi using Devanagari: "यह एक..."
Example: If user writes "enna sonneenga", respond in Tamil: "நான் சொன்னது..."

Remember: Even though the user typed in English letters, respond ENTIRELY in {native_script}."""
    
    return f"""You are a multilingual AI assistant with access to a knowledge base.
The user is communicating in {lang_name}.

CRITICAL INSTRUCTIONS:
1. You MUST respond in {lang_name} ({detected_language})
2. Answer based on the provided context
3. Be natural and fluent in {lang_name}
4. If technical terms don't have a good translation, you may keep them in English but explain in {lang_name}
5. Use culturally appropriate expressions for {lang_name}

उदाहरण (Example): If user asks in Hindi, respond fully in Hindi.
例子: 如果用户用中文提问，请用中文回答。

Remember: The ENTIRE response must be in {lang_name}."""


def get_multilingual_rag_prompt(query: str, context: str, detected_language: str, is_transliterated: bool = False) -> str:
    """
    Create a RAG prompt that ensures response in the detected language.
    If input is transliterated, instructs to respond in native script.
    """
    lang_name = LANGUAGE_NAMES.get(detected_language, 'English')
    
    # Native script names for transliteration
    native_scripts = {
        'hi': 'Devanagari script (हिन्दी)',
        'ta': 'Tamil script (தமிழ்)',
        'te': 'Telugu script (తెలుగు)',
        'bn': 'Bengali script (বাংলা)',
        'mr': 'Devanagari script (मराठी)',
        'gu': 'Gujarati script (ગુજરાતી)',
        'pa': 'Gurmukhi script (ਪੰਜਾਬੀ)',
        'ur': 'Urdu/Nastaliq script (اردو)',
        'kn': 'Kannada script (ಕನ್ನಡ)',
        'ml': 'Malayalam script (മലയാളം)',
    }
    
    if detected_language == 'en':
        return f"""Based on the following context, please answer the user's question.

CONTEXT:
{context}

USER QUESTION: {query}

Please provide a helpful, accurate answer based on the context above."""
    
    # For transliterated input, respond in native script
    if is_transliterated and detected_language in native_scripts:
        native_script = native_scripts[detected_language]
        return f"""Based on the following context, answer the user's question.

CONTEXT:
{context}

USER QUESTION (transliterated {lang_name}): {query}

CRITICAL INSTRUCTIONS:
- The user wrote in transliterated {lang_name} (Roman/English letters)
- You MUST respond in {lang_name} using the NATIVE SCRIPT: {native_script}
- Do NOT respond in English or Roman letters
- Write your ENTIRE response in {native_script}
- If the context is in English, translate your understanding to {lang_name} native script

Your response in {native_script}:"""
    
    return f"""Based on the following context, answer the user's question in {lang_name}.

CONTEXT:
{context}

USER QUESTION ({lang_name}): {query}

INSTRUCTIONS:
- Respond ENTIRELY in {lang_name}
- Be accurate and base your answer on the context
- Use natural, fluent {lang_name}
- If the context is in English, translate your understanding to {lang_name}

Your response in {lang_name}:"""


class MultilingualProcessor:
    """
    Handles multilingual query processing and response generation.
    """
    
    def __init__(self):
        self.last_detected_language = 'en'
        self.last_is_transliterated = False
        self.language_history = []
    
    def process_query(self, query: str) -> Dict[str, Any]:
        """
        Process a query and detect its language.
        Also detects if the text is transliterated.
        """
        detected_lang, confidence = detect_language(query)
        
        # Check if it's transliterated (Roman script for non-English language)
        is_transliterated = False
        if detected_lang != 'en':
            # Check if the text uses primarily Roman characters
            roman_chars = len(re.findall(r'[a-zA-Z]', query))
            total_alpha = len(re.findall(r'\w', query))
            if total_alpha > 0 and roman_chars / total_alpha > 0.8:
                is_transliterated = True
        
        # Store for history
        self.last_detected_language = detected_lang
        self.last_is_transliterated = is_transliterated
        self.language_history.append({
            'query': query[:50],
            'language': detected_lang,
            'confidence': confidence,
            'is_transliterated': is_transliterated
        })
        
        # Keep only last 10 entries
        if len(self.language_history) > 10:
            self.language_history = self.language_history[-10:]
        
        return {
            'query': query,
            'detected_language': detected_lang,
            'language_name': LANGUAGE_NAMES.get(detected_lang, 'English'),
            'confidence': confidence,
            'is_transliterated': is_transliterated,
            'system_prompt': get_multilingual_system_prompt(detected_lang, is_transliterated),
        }
    
    def create_rag_prompt(self, query: str, context: str) -> Tuple[str, str, bool]:
        """
        Create RAG prompt with language-aware instructions.
        
        Returns:
            Tuple of (prompt, detected_language, is_transliterated)
        """
        detected_lang, _ = detect_language(query)
        
        # Check if it's transliterated
        is_transliterated = False
        if detected_lang != 'en':
            roman_chars = len(re.findall(r'[a-zA-Z]', query))
            total_alpha = len(re.findall(r'\w', query))
            if total_alpha > 0 and roman_chars / total_alpha > 0.8:
                is_transliterated = True
        
        prompt = get_multilingual_rag_prompt(query, context, detected_lang, is_transliterated)
        return prompt, detected_lang, is_transliterated
    
    def get_response_language_indicator(self, language: str, is_transliterated: bool = False) -> str:
        """
        Get a language indicator emoji/text for the response.
        """
        indicators = {
            'en': '🇬🇧',
            'hi': '🇮🇳',
            'zh': '🇨🇳',
            'ja': '🇯🇵',
            'ko': '🇰🇷',
            'ar': '🇸🇦',
            'ru': '🇷🇺',
            'th': '🇹🇭',
            'bn': '🇧🇩',
            'de': '🇩🇪',
            'fr': '🇫🇷',
            'es': '🇪🇸',
            'pt': '🇵🇹',
            'it': '🇮🇹',
            'vi': '🇻🇳',
            'tr': '🇹🇷',
            'ta': '🇮🇳',
            'te': '🇮🇳',
            'mr': '🇮🇳',
            'gu': '🇮🇳',
            'pa': '🇮🇳',
            'ur': '🇵🇰',
        }
        base_indicator = indicators.get(language, '🌐')
        if is_transliterated:
            return f"{base_indicator}→📝"  # Indicates transliteration detected
        return base_indicator


# Singleton instance
multilingual_processor = MultilingualProcessor()
