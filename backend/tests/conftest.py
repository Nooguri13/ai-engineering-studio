import os
import tempfile

os.environ["DATA_DIR"] = tempfile.mkdtemp(prefix="ai-studio-test-")
os.environ["ENABLE_LOCAL_LLM"] = "false"
os.environ["OPENAI_API_KEY"] = ""
os.environ["MONGODB_URI"] = ""
