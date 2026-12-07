# Speech-to-Text, Text-to-Speech and Audio Processing

## Speech-to-text (STT)

Speech recognition converts spoken audio into text. OpenAI Whisper is a popular open-source encoder-decoder transformer trained on 680,000 hours of multilingual audio. It is available as the hosted `whisper-1` API (about $0.006 per minute) or can be run locally; `faster-whisper` uses CTranslate2 with int8 quantization to run Whisper efficiently on a CPU.

## Audio processing basics

- Audio is usually resampled to **16 kHz mono** before recognition.
- **RMS energy** in decibels measures loudness; frames below about -40 dB are treated as silence.
- **Voice activity detection (VAD)** removes silence so the model only processes speech.
- The **zero-crossing rate** helps distinguish noisy/unvoiced sounds from voiced speech.
- Spectrograms and log-mel features are the input representation for most speech models.

## Text-to-speech (TTS)

TTS converts text into natural sounding audio. OpenAI offers `tts-1` and `tts-1-hd` with voices like alloy, echo and nova (about $15 per million characters). Open-source options include Meta's MMS-TTS (a VITS model available on Hugging Face), Coqui XTTS, Bark and Piper.

## Voice agents

A voice agent chains STT -> LLM -> TTS. Platforms like Vapi, Retell and LiveKit Agents specialize in real-time voice AI. The key engineering challenge is latency: production voice agents aim for under one second from the end of the user's speech to the first audio byte, using streaming transcription, streaming generation and streaming synthesis.
