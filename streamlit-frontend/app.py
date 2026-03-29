import streamlit as st
import requests

# Set the layout of the page
st.set_page_config(page_title="AI Audio Dubbing Platform", layout="wide")

st.title("🎙️ AI Multi-Speaker Dubbing Platform")
st.markdown("A Zero-Click S2ST pipeline: Extract ➔ Transcribe ➔ Auto-Diarize ➔ Translate ➔ Synthesize.")

# Language mapping for UI to ISO codes
lang_map = {
    "English": "en",
    "Hindi": "hi",
    "Telugu": "te",
    "Tamil": "ta"
}

# Neural Voice mapping for distinct Male/Female voices via edge-tts
voice_map = {
    "te": {"Male": "te-IN-MohanNeural", "Female": "te-IN-ShrutiNeural"},
    "hi": {"Male": "hi-IN-MadhurNeural", "Female": "hi-IN-SwaraNeural"},
    "en": {"Male": "en-US-GuyNeural", "Female": "en-US-AriaNeural"},
    "ta": {"Male": "ta-IN-ValluvarNeural", "Female": "ta-IN-PallaviNeural"}
}

col1, col2 = st.columns(2)

with col1:
    st.header("1. Configuration & Upload")
    
    # Language Selection UI
    c1, c2 = st.columns(2)
    with c1:
        src_lang_name = st.selectbox("Source Language", options=list(lang_map.keys()), index=0)
    with c2:
        tgt_lang_name = st.selectbox("Target Language", options=list(lang_map.keys()), index=2)

    uploaded_file = st.file_uploader("Choose an audio or video file", type=["wav", "mp3", "mp4"])
    
    if uploaded_file is not None:
        st.success(f"File '{uploaded_file.name}' uploaded!")
        st.audio(uploaded_file, format="audio/wav")
        
        if st.button("Start Processing 🚀"):
            try:
                # --- STEP 1: EXTRACTION ---
                with st.spinner("Step 1: Extracting Audio..."):
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    extraction_res = requests.post("http://localhost:8000/process-audio", files=files).json()
                    
                    if extraction_res["status"] == "success":
                        processed_path = extraction_res['processed_file']
                        
                        # --- STEP 2: TRANSCRIPTION & AUTO-DIARIZATION ---
                        with st.spinner(f"Step 2: Transcribing & Auto-Detecting Voices..."):
                            transcribe_res = requests.post(
                                "http://localhost:8000/transcribe", 
                                json={"filepath": processed_path}
                            ).json()
                            
                        # --- STEP 3: CONTEXT-AWARE TRANSLATION ---
                        with st.spinner(f"Step 3: Translating to {tgt_lang_name}..."):
                            translate_payload = {
                                "segments": transcribe_res['segments'], 
                                "source_lang": lang_map[src_lang_name],
                                "target_lang": lang_map[tgt_lang_name]
                            }
                            translate_res = requests.post("http://localhost:8000/translate", json=translate_payload).json()
                            
                            # --- STEP 4 & 5: AUTO-DIARIZATION DISPLAY & SYNTHESIS ---
                            with st.spinner(f"Step 4: Synthesizing Multi-Speaker Audio..."):
                                assigned_segments = []
                                target_code = lang_map[tgt_lang_name]
                                
                                st.subheader("🗣️ Auto-Detected Speakers & Script")
                                
                                # Process the auto-detected gender for each segment
                                for seg in translate_res['segments']:
                                    # Fallback to Male if the acoustic extraction missed it
                                    auto_gender = seg.get('gender', 'Male') 
                                    
                                    with st.container(border=True):
                                        st.write(f"**[{seg['start']:.2f}s - {seg['end']:.2f}s]**")
                                        st.write(f"**{src_lang_name[:3].upper()}:** {seg['original_text']}")
                                        st.write(f"**{tgt_lang_name[:3].upper()}:** {seg['translated_text']}")
                                        st.caption(f"🤖 AI Detected Voice: **{auto_gender}**")
                                        
                                    assigned_segments.append({
                                        "id": seg['id'],
                                        "text": seg['translated_text'],
                                        "voice": voice_map[target_code][auto_gender]
                                    })
                                
                                # Immediately trigger the generation payload!
                                dub_payload = {"segments": assigned_segments}
                                dub_res = requests.post("http://localhost:8000/generate-dub", json=dub_payload).json()
                                
                                if dub_res.get("status") == "success":
                                    with col2:
                                        st.header("2. Dubbed Output")
                                        st.subheader("🔊 Final Multi-Speaker Track")
                                        st.audio(f"http://localhost:8000/{dub_res['final_dub_path']}", format="audio/mp3")
                                        
                                        # Download Button
                                        st.download_button(
                                            label="Download Full Track",
                                            data=requests.get(f"http://localhost:8000/{dub_res['final_dub_path']}").content,
                                            file_name=f"multi_speaker_dub_{tgt_lang_name}.mp3",
                                            mime="audio/mp3",
                                            type="primary"
                                        )
                                        
                                        st.divider()
                                        with st.expander("Listen to Individual Segments"):
                                            for i, seg in enumerate(dub_res["segments"]):
                                                st.write(f"Segment {i+1} ({assigned_segments[i]['voice']})")
                                                st.audio(f"http://localhost:8000/{seg['path']}", format="audio/mp3")
                                                
                                        st.success("Zero-Click Pipeline Complete! 🎧")
                                        st.balloons()
                                else:
                                    st.error(f"Generation Error: {dub_res.get('message')}")
                    else:
                        st.error(f"Error: {extraction_res['message']}")
            except Exception as e:
                st.error(f"Pipeline Error: {str(e)}")

# Placeholder for Column 2 if nothing is processing
with col2:
    if 'dub_res' not in locals():
        st.header("2. Dubbed Output")
        st.info("Upload an audio file and click Start Processing. Your fully automated, multi-speaker dubbed audio will appear here.")