"""Phase 6 readiness tests: Colab notebook, Streamlit syntax/import, README, and secret hygiene."""

from __future__ import annotations

import json
from pathlib import Path
import py_compile
import re
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_colab_notebook_is_valid_nbformat_and_complete() -> None:
    nb_path = PROJECT_ROOT / "colab" / "run_in_colab.ipynb"
    assert nb_path.exists()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 8

    joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    for expected in (
        "git clone",
        "requirements.txt",
        "google.colab",
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "generate_samples.py",
        "scripts/run_a2a_server.py",
        "/.well-known/agent-card.json",
        "app/streamlit_app.py",
        "cloudflared",
        "study_material_workflow.json",
    ):
        assert expected in joined, f"Missing expected content in Colab notebook: {expected}"


def test_streamlit_app_compiles_and_imports_cleanly() -> None:
    app_path = PROJECT_ROOT / "app" / "streamlit_app.py"
    assert app_path.exists()
    py_compile.compile(str(app_path), doraise=True)

    import app.streamlit_app as st_app

    assert callable(st_app.main)
    assert callable(st_app._check_a2a_health)


def test_streamlit_server_starts_and_serves_health() -> None:
    import socket
    import subprocess
    import time
    import httpx

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(PROJECT_ROOT / "app" / "streamlit_app.py"),
            "--server.address",
            "127.0.0.1",
            "--server.port",
            str(port),
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        base_url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + 25.0
        healthy = False
        while time.monotonic() < deadline:
            try:
                resp = httpx.get(f"{base_url}/_stcore/health", timeout=1.5)
                if resp.status_code == 200:
                    healthy = True
                    break
            except Exception:
                pass
            time.sleep(0.4)
        assert healthy, "Streamlit server did not respond 200 OK on /_stcore/health"
        root_resp = httpx.get(f"{base_url}/", timeout=5.0)
        assert root_resp.status_code == 200
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def test_readme_architecture_and_github_readiness() -> None:
    readme_path = PROJECT_ROOT / "README.md"
    assert readme_path.exists()
    readme = readme_path.read_text(encoding="utf-8")
    assert "```mermaid" in readme
    for section in (
        "Problem Statement",
        "Technology Stack",
        "Agent Roles",
        "Google Colab Execution",
        "Testing",
        "Project Limitations",
    ):
        assert section in readme

    gitignore = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore
    assert ".venv/" in gitignore

    env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "GROQ_API_KEY=your_groq_api_key_here" in env_example
    assert "GROQ_MODEL=openai/gpt-oss-120b" in env_example
    assert "GEMINI_API_KEY=your_gemini_api_key_here" in env_example
    assert "AIza" not in env_example
    assert "gsk_" not in env_example

    assert (PROJECT_ROOT / "data" / "sample_docs" / "retrieval_augmented_generation.pdf").exists()
    assert (PROJECT_ROOT / "data" / "sample_docs" / "operating_systems_scheduling.pdf").exists()
    assert (PROJECT_ROOT / "n8n" / "study_material_workflow.json").exists()


def test_no_hardcoded_api_keys_in_source() -> None:
    secret_patterns = [
        re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
        re.compile(r"gsk_[0-9A-Za-z]{20,}"),
        re.compile(r"sk-[0-9A-Za-z]{20,}"),
    ]
    scan_dirs = ("app", "config", "src", "scripts", "colab", "n8n")
    for folder in scan_dirs:
        for file_path in (PROJECT_ROOT / folder).rglob("*"):
            if file_path.is_file() and file_path.suffix in {".py", ".ipynb", ".json"}:
                content = file_path.read_text(encoding="utf-8")
                for pattern in secret_patterns:
                    assert not pattern.search(content), f"Potential hardcoded secret in {file_path}"
