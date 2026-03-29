import torch
import numpy as np
from pyannote.audio import Pipeline

# --- CONFIGURATION ---
# Your Hugging Face Read Token

HF_TOKEN = "YOUR_HUGGINGFACE_TOKEN_HERE"

# Initialize pipeline globally so it loads into the GPU once at startup
print("Loading Pyannote Diarization Model...")
try:
    diarization_pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=HF_TOKEN
    )
    # Push it to the Legion's GPU for blazing fast clustering
 #   if torch.cuda.is_available():
 #       diarization_pipeline.to(torch.device("cuda"))
    print("Pyannote Loaded Successfully!")
except Exception as e:
    print(f"Error loading Pyannote: {e}. Did you accept BOTH Hugging Face terms?")
    diarization_pipeline = None


def cluster_speakers(audio_path, whisper_segments):
    """
    Uses Pyannote to perform state-of-the-art global speaker diarization,
    then aligns the global speakers with the transcribed Whisper segments.
    """
    if not whisper_segments or diarization_pipeline is None:
        print("Skipping Pyannote: No segments or pipeline failed to load.")
        return whisper_segments

    print("Running Pyannote Diarization on the full audio track...")
    
    # 1. Run Pyannote on the ENTIRE audio file
    diarization = diarization_pipeline(audio_path)
    
    # Extract pyannote segments into a list of tuples
    speaker_turns = []
    for turn, _, speaker in diarization.itertracks(yield_label=True):
        speaker_turns.append((turn.start, turn.end, speaker))
        
    # 2. Map the discovered speakers to TTS profiles
    # 2. Map the discovered speakers to TTS profiles IN CHRONOLOGICAL ORDER
    unique_speakers = []
    for _, _, spk in speaker_turns:
        if spk not in unique_speakers:
            unique_speakers.append(spk)
            
    print(f"Pyannote mapped {len(unique_speakers)} unique speakers globally!")
    
    # Set it back so Male is first, Female is second
    voice_pool = [
        ("Male", "+0Hz"), ("Female", "+0Hz"),
        ("Male", "-15Hz"), ("Female", "+15Hz"),
        ("Male", "+10Hz"), ("Female", "-10Hz"),
        ("Male", "-25Hz"), ("Female", "+25Hz")
    ]
    
    speaker_profile_map = {}
    for i, spk_label in enumerate(unique_speakers):
        gender, shift = voice_pool[i % len(voice_pool)]
        speaker_profile_map[spk_label] = {"gender": gender, "pitch_shift": shift, "tag": spk_label}

    # 3. ALIGNMENT: Match Whisper text with Pyannote speakers
    print("Aligning Whisper text blocks with Pyannote speaker timestamps...")
    for seg in whisper_segments:
        midpoint = (seg["start"] + seg["end"]) / 2.0
        assigned_speaker = None
        
        for p_start, p_end, spk_label in speaker_turns:
            if p_start <= midpoint <= p_end:
                assigned_speaker = spk_label
                break
                
        if assigned_speaker is None:
            assigned_speaker = unique_speakers[0] if unique_speakers else "SPEAKER_00"
            if assigned_speaker not in speaker_profile_map:
                speaker_profile_map[assigned_speaker] = {"gender": "Male", "pitch_shift": "+0Hz", "tag": "Unknown"}
                
        # 4. Inject the profile into the segment
        seg["gender"] = speaker_profile_map[assigned_speaker]["gender"]
        seg["pitch_shift"] = speaker_profile_map[assigned_speaker]["pitch_shift"]
        seg["tag"] = speaker_profile_map[assigned_speaker]["tag"]
        
    return whisper_segments
