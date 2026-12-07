"""Bake the default local models into the image so the first request does not wait on downloads."""
from huggingface_hub import snapshot_download

MODELS = [
    "Qwen/Qwen2.5-0.5B-Instruct",
    "sentence-transformers/all-MiniLM-L6-v2",
    "Systran/faster-whisper-tiny.en",
    "facebook/mms-tts-eng",
]

for repo in MODELS:
    try:
        snapshot_download(repo, ignore_patterns=["*.onnx", "*.msgpack", "*.h5", "*.tflite", "*.ot", "onnx/*", "openvino/*"])
        print("cached", repo)
    except Exception as e:  # noqa: BLE001  a missing model is downloaded lazily at runtime instead
        print("skipped", repo, e)
