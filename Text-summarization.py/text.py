#from transformers import pipeline
from transformers import PegasusTokenizer, PegasusForConditionalGeneration
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

# For Text summarization 

model_name = "google/pegasus-cnn_dailymail" #google/flan-t5-base

tokenizer = PegasusTokenizer.from_pretrained(model_name)
model = PegasusForConditionalGeneration.from_pretrained(model_name)


def summarizer_py(text):
    inputs = tokenizer(text, truncation=True, padding='max_length', max_length=512, return_tensors="pt")
    
    summary_ids = model.generate(**inputs, max_length=100, min_length=20, length_penalty=10.5, num_beams=4, early_stopping=True)
    summary = tokenizer.decode(summary_ids[0],skip_special_tokens=True)
    
    return summary #skip_special_tokens=True

# For Text to speech audio
from gtts import gTTS
import io

def speak(text):
    tts = gTTS(text, lang='en')
    mp3_fp = io.BytesIO()
    tts.write_to_fp(mp3_fp)
    mp3_fp.seek(0)
    
    return mp3_fp

# For web app GUI
import streamlit as st


st.title(":grey[AI Text Summarization]")

st.write("Paste your notes and get a student-friendly summary")

text = st.text_area("Enter your text here: ", height=300)

if st.button("Summarize"): 
    if text.strip():
        summary = summarizer_py(text)
        st.subheader("Student-Friendly Summary")
        st.text(summary)
    else:
        st.warning("Please enter some text before summarizing.")

st.title(":gray[AI Audio Translator]")
st.write("Paste your notes and get a student-friendly AI audio translation")
text = st.text_area("Enter your text here: ", height=400)
if st.button("Audio"):
    if text.strip():
        speech = speak(text)
        st.audio(speech, format="audio/mp3")
        st.subheader("AI Audio Recognizition")
        st.text("Listen your text")
    else:
        st.warning("Error.")
