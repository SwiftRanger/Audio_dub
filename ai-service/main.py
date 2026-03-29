import torch
from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
import shutil
import os
import ffmpeg
import whisper
import asyncio
from pydub import AudioSegment
from g4f.client import Client
from deep_translator import GoogleTranslator
import edge_tts
import traceback  # Added for deep debugging!

# --- IMPORT OUR CUSTOM MODULES ---
from models import TranscribeRequest, TranslateRequest, DubRequest, SegmentDub
from diarize import cluster_speakers

# --- INITIALIZATION ---
app = FastAPI()

UPLOAD_DIR = "temp_audio"
os.makedirs(UPLOAD_DIR, exist_ok=True)
app.mount("/temp_audio", StaticFiles(directory=UPLOAD_DIR), name="temp_audio")

print("Loading Whisper Model...")
device = "cpu"  # FORCE CPU OVERRIDE
model = whisper.load_model("base", device=device) 
print(f"Whisper Model Loaded on {device.upper()}!")
# --- PARALLEL WORKER SETUP ---
CONCURRENCY_LIMIT = 1 # Safe limit for GPU VRAM
sem = asyncio.Semaphore(CONCURRENCY_LIMIT)

async def process_chunk(chunk_path, start_offset_sec):
    """Worker function to transcribe a 30s audio chunk in a parallel thread."""
    async with sem:
        result = await asyncio.to_thread(model.transcribe, chunk_path, word_timestamps=True)
        chunk_segments = []
        for s in result["segments"]:
            chunk_segments.append({
                "start": start_offset_sec + s["start"],
                "end": start_offset_sec + s["end"],
                "text": s["text"].strip()
            })
        return chunk_segments

# --- ENDPOINTS ---
@app.get("/")
def read_root():
    return {"status": "AI Dubbing Service is running", "gpu_enabled": torch.cuda.is_available()}

@app.post("/process-audio")
async def process_audio(file: UploadFile = File(...)):
    """Step 1: Extract and Standardize Audio."""
    try:
        input_filepath = os.path.join(UPLOAD_DIR, file.filename)
        with open(input_filepath, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        output_filename = f"processed_{file.filename.split('.')[0]}.wav"
        output_filepath = os.path.join(UPLOAD_DIR, output_filename)
        
        stream = ffmpeg.input(input_filepath)
        stream = ffmpeg.output(stream, output_filepath, acodec='pcm_s16le', ac=1, ar='16k')
        ffmpeg.run(stream, overwrite_output=True, quiet=True)
        return {"status": "success", "message": "Audio extracted.", "processed_file": output_filepath}
    except Exception as e:
        print("\n" + "="*50)
        print("🚨 HIDDEN BACKEND ERROR IN /process-audio 🚨")
        traceback.print_exc()
        print("="*50 + "\n")
        return {"status": "error", "message": str(e)}

@app.post("/transcribe")
async def transcribe_audio(request: TranscribeRequest):
    """
    Step 2: Parallel Whisper Transcription + Pyannote Global Diarization
    """
    try:
        audio = AudioSegment.from_wav(request.filepath)
        total_length_ms = len(audio)
        chunk_length_ms = 30 * 1000 
        
        chunks_info = []
        for i in range(0, total_length_ms, chunk_length_ms):
            chunk = audio[i:i + chunk_length_ms]
            chunk_name = os.path.join(UPLOAD_DIR, f"chunk_{i//1000}.wav")
            chunk.export(chunk_name, format="wav")
            chunks_info.append((chunk_name, i / 1000.0)) 
            
        print(f"File segmented into {len(chunks_info)} chunks. Processing in parallel...")
        
        # Run Whisper on all chunks concurrently
        tasks = [process_chunk(path, offset) for path, offset in chunks_info]
        results = await asyncio.gather(*tasks)
        
        raw_segments = []
        current_id = 0
        for chunk_result in results:
            for seg in chunk_result:
                seg["id"] = current_id
                raw_segments.append(seg)
                current_id += 1
                
        # Cleanup temporary chunks
        for path, _ in chunks_info:
            if os.path.exists(path):
                os.remove(path)
                
        # --- CALL OUR MODULAR DIARIZATION ---
        # This will inject "gender", "pitch_shift", and "tag" into the segments
        final_segments = cluster_speakers(request.filepath, raw_segments)
                
        return {"status": "success", "language": "auto", "segments": final_segments}
        
    except Exception as e:
        print("\n" + "="*50)
        print("🚨 HIDDEN BACKEND ERROR IN /transcribe 🚨")
        traceback.print_exc()
        print("="*50 + "\n")
        return {"status": "error", "message": str(e)}

@app.post("/translate")
async def translate_text(request: TranslateRequest):
    """Step 3: Context-Aware LLM Translation with Strict 7s Timeout."""
    try:
        dialogue_text = ""
        for seg in request.segments:
            dialogue_text += f"{seg['id']}|||{seg['text']}\n"
            
        prompt = f"""You are an expert movie dubbing translator. Translate the following dialogue into modern, conversational {request.target_lang}. 
        Make it sound like a natural back-and-forth conversation between real people, NOT a formal textbook. 
        You MUST return ONLY the translated lines in this exact format: ID|||Translated Text
        
        Dialogue:
        {dialogue_text}
        """
        
        translated_segments = []
        try:
            print("Attempting Context-Aware LLM Translation (7-second timeout)...")
            
            def fetch_llm():
                client = Client()
                return client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": prompt}]
                )
                
            response = await asyncio.wait_for(asyncio.to_thread(fetch_llm), timeout=7.0)
            
            llm_output = response.choices[0].message.content.strip().split('\n')
            trans_dict = {}
            for line in llm_output:
                if "|||" in line:
                    parts = line.split("|||")
                    trans_dict[int(parts[0].strip())] = parts[1].strip()
            
            for seg in request.segments:
                translated_segments.append({
                    "id": seg['id'], "start": seg['start'], "end": seg['end'],
                    "original_text": seg['text'], 
                    "translated_text": trans_dict.get(seg['id'], seg['text']),
                    "gender": seg.get('gender', 'Male'),
                    "pitch_shift": seg.get('pitch_shift', '+0Hz'),
                    "tag": seg.get('tag', 'Unknown')
                })
            print("LLM Translation Successful!")
            return {"status": "success", "segments": translated_segments, "engine": "LLM Context-Aware"}
            
        except Exception as llm_e:
            print(f"LLM Provider busy or timed out. Using Fast Batch Translation... Error: {llm_e}")
            translator = GoogleTranslator(source=request.source_lang, target=request.target_lang)
            
            texts_to_translate = [seg['text'] for seg in request.segments]
            batch_translated = translator.translate_batch(texts_to_translate)
            
            for i, seg in enumerate(request.segments):
                translated_segments.append({
                    "id": seg['id'], "start": seg['start'], "end": seg['end'],
                    "original_text": seg['text'], 
                    "translated_text": batch_translated[i],
                    "gender": seg.get('gender', 'Male'),
                    "pitch_shift": seg.get('pitch_shift', '+0Hz'),
                    "tag": seg.get('tag', 'Unknown')
                })
            return {"status": "success", "segments": translated_segments, "engine": "Fast Batch Fallback"}
            
    except Exception as e:
        print("\n" + "="*50)
        print("🚨 HIDDEN BACKEND ERROR IN /translate 🚨")
        traceback.print_exc()
        print("="*50 + "\n")
        return {"status": "error", "message": str(e)}

@app.post("/generate-dub")
async def generate_dub(request: DubRequest):
    """Step 4: Safe Sequential Voice Generation with Dynamic Pitch Shifting."""
    try:
        dubbed_files = []
        
        print(f"Generating {len(request.segments)} audio segments. Processing sequentially to avoid API bans...")
        
        for i, seg in enumerate(request.segments):
            filename = f"dub_seg_{i}.mp3"
            filepath = os.path.join(UPLOAD_DIR, filename)
            
            # Apply the Pyannote-assigned pitch shift!
            communicate = edge_tts.Communicate(seg.text, seg.voice, pitch=seg.pitch_shift)
            
            # AWAIT each generation one by one instead of firing all 143 at once
            await communicate.save(filepath)
            dubbed_files.append(filepath)
            
            # Print a progress update to the terminal so we know it hasn't frozen!
            if (i + 1) % 10 == 0 or (i + 1) == len(request.segments):
                print(f"✅ Generated {i + 1}/{len(request.segments)} audio segments...")
                
        print("Sequential generation complete! Stitching final audio...")
            
        final_output = os.path.join(UPLOAD_DIR, "final_dubbed_audio.mp3")
        
        concat_file = os.path.join(UPLOAD_DIR, "concat_list.txt")
        with open(concat_file, "w") as f:
            for f_path in dubbed_files:
                f.write(f"file '{os.path.basename(f_path)}'\n")
        
        (
            ffmpeg
            .input(concat_file, format='concat', safe=0)
            .output(final_output, c='copy')
            .run(overwrite_output=True, quiet=True)
        )
            
        return {
            "status": "success",
            "final_dub_path": f"temp_audio/final_dubbed_audio.mp3",
            "segments": [{"id": request.segments[i].id, "path": f"temp_audio/dub_seg_{i}.mp3"} for i in range(len(dubbed_files))]
        }
    except Exception as e:
        import traceback
        print("\n" + "="*50)
        print("🚨 HIDDEN BACKEND ERROR IN /generate-dub 🚨")
        traceback.print_exc()
        print("="*50 + "\n")
        return {"status": "error", "message": str(e)}