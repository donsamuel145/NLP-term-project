import streamlit as st
import joblib
import os

st.set_page_config(page_title="Kenyan Language Identifier", layout="centered")

st.markdown("""
<style>
.main-title {
    text-align: center;
    color: #006233;
    font-size: 2.5rem;
    font-weight: bold;
}
.result-box {
    background-color: #f0f2f6;
    padding: 2rem;
    border-radius: 10px;
    text-align: center;
    margin-top: 2rem;
}
.language {
    font-size: 2rem;
    font-weight: bold;
    color: #006233;
}
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">Kenyan Language Identifier</p>', unsafe_allow_html=True)
st.markdown("### Detect Swahili | English | Sheng | Kamba")

# Enhanced detection with more words
def detect_language(text):
    text = text.lower()
    
    # Extensive keyword lists for each language
    swahili_words = [
        "niko", "soko", "kesho", "ninakupenda", "shule", "mvua", "asubuhi", "leo", 
        "tutaenda", "mombasa", "habari", "asante", "rafiki", "chakula", "nyumbani",
        "karibu", "tafadhali", "samahani", "kwaheri", "lala", "amka", "enda", "rudi",
        "kula", "nywa", "soma", "andika", "cheza", "imba", "cheka", "penda", "heshimu",
        "saidia", "jenga", "panda", "linda", "nisaidie", "hongera", "pole", "furahi",
        "kutana", "toka", "jina", "umri", "miaka", "watoto", "vitabu", "sokoni", "nunua",
        "pika", "osha", "safisha", "fanya", "mazoezi", "bora", "safi", "maji", "kitabu"
    ]
    
    english_words = [
        "going", "market", "tomorrow", "love", "school", "rain", "morning", "today",
        "travel", "holiday", "hello", "thank", "friend", "food", "home", "welcome",
        "please", "sorry", "goodbye", "sleep", "wake", "go", "come", "eat", "drink",
        "read", "write", "play", "sing", "laugh", "love", "respect", "help", "build",
        "plant", "protect", "help me", "congratulations", "sorry", "happy", "meet",
        "from", "name", "age"
    ]
    
    sheng_words = [
        "base", "mabeste", "tuchill", "msee", "poa", "fiti", "story", "job",
        "vibe",  "block", "ngoma", "chapo", "mob","madoo", "kuchoma", "gongea", "anga", "jenga", "nyanya", "fit", "fresh", "wash",
        "mshamba", "manzi", "dem", "boy", "girl", "waz", "squad", "crew",  "sheng",
    ]
    
    kamba_words = [
        "nĩthi", "ũmũnthĩ", "kũmba", "tũthi", "kũthũkũma", "nĩkũenda",  "mbua",
        "nĩseo", "kamba",  "mboka", "matunda"
    ]
    
    # Calculate scores
    scores = {
        "Swahili": sum(1 for w in swahili_words if w in text),
        "English": sum(1 for w in english_words if w in text),
        "Sheng": sum(1 for w in sheng_words if w in text),
        "Kamba": sum(1 for w in kamba_words if w in text)
    }
    
    # Get prediction
    predicted = max(scores, key=scores.get)
    max_score = scores[predicted]
    total = sum(scores.values())
    
    # Calculate confidence
    if total > 0 and max_score > 0:
        confidence = max_score / total
    else:
        predicted = "Unknown"
        confidence = 0.5
    
    return predicted, confidence, scores

# Input section
user_input = st.text_area("Enter your text:", height=120, placeholder="Type a sentence in Swahili, English, Sheng, or Kamba...")

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    if st.button(" Identify Language", use_container_width=True):
        if user_input and user_input.strip():
            with st.spinner("Analyzing..."):
                language, confidence, scores = detect_language(user_input)
                
                st.markdown(f"""
                <div class="result-box">
                    <p style="font-size:1rem;"> Detected Language:</p>
                    <p class="language">{language}</p>
                    <p>Confidence: {confidence:.1%}</p>
                </div>
                """, unsafe_allow_html=True)
                
                st.progress(confidence)
                
                # Show detailed scores
                with st.expander(" Detailed Analysis"):
                    for lang, score in scores.items():
                        st.write(f"{lang}: {'█' * min(score, 20)} ({score} matches)")
                
                st.caption(f" Processed: {user_input.lower()}")
        else:
            st.warning(" Please enter some text")

# Examples
st.divider()
st.markdown("###  Try these examples:")

col1, col2 = st.columns(2)

with col1:
    if st.button("Swahili: Habari za asubuhi?"):
        st.session_state.example = "Habari za asubuhi rafiki yangu?"
    if st.button("English: Good morning my friend"):
        st.session_state.example = "Good morning my friend"

with col2:
    if st.button("Sheng: Mambo vipi msee?"):
        st.session_state.example = "Mambo vipi msee wangu?"
    if st.button(" Kamba: Ũseo ũmũnthĩ?"):
        st.session_state.example = "Ũseo ũmũnthĩ mũndũ wakwa?"

if "example" in st.session_state:
    st.info(f"**Try this:** {st.session_state.example}")
    if st.button("✏️ Use this example"):
        st.session_state.input_text = st.session_state.example
        st.rerun()

st.divider()
st.caption("© 2024 CSC423 NLP Term Project - Supports 4 languages: Swahili, English, Sheng, Kamba")