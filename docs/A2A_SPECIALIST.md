# Running the A2A Verification Specialist Server

The Verification Specialist runs as an **independent OS process** using FastAPI and the official `a2a-sdk` (`/.well-known/agent-card.json` + JSON-RPC over HTTP).

## 1. Local / Terminal Execution

Start the A2A Specialist server in its own terminal:

```bash
python scripts/run_a2a_server.py --host 127.0.0.1 --port 8001 --mode auto
```

Verify the Agent Card and health endpoint from another terminal:

```bash
curl http://127.0.0.1:8001/health
curl http://127.0.0.1:8001/.well-known/agent-card.json
```

Modes:
- `auto` (default): Uses Groq (`openai/gpt-oss-120b`) when a valid `GROQ_API_KEY` is configured, falling back to deterministic RAG evidence verification if unavailable.
- `groq`: Enforces Groq (`openai/gpt-oss-120b`) verification.
- `heuristic`: Uses offline deterministic evidence-grounding verification (ideal for zero-cost CI/unit testing).

## 2. Google Colab Execution (Background Process)

In a Google Colab cell, launch the specialist as a background process before starting Streamlit or LangGraph:

```python
import subprocess, sys, time, httpx

a2a_proc = subprocess.Popen(
    [sys.executable, "scripts/run_a2a_server.py", "--host", "127.0.0.1", "--port", "8001", "--mode", "auto"]
)

for _ in range(30):
    try:
        if httpx.get("http://127.0.0.1:8001/health", timeout=1.0).status_code == 200:
            print("A2A Specialist Server is ready!")
            break
    except Exception:
        time.sleep(0.5)
```
