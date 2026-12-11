"""Generate sample academic PDF course documents for testing and demonstrations."""

from __future__ import annotations

from pathlib import Path
from fpdf import FPDF

SAMPLE_DIR = Path(__file__).resolve().parent


def _create_pdf(filename: str, title: str, pages: list[tuple[str, str]]) -> Path:
    """Create a clean multi-page academic PDF using fpdf2."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    for idx, (heading, body) in enumerate(pages, start=1):
        pdf.add_page()
        pdf.set_font("Helvetica", "B", 15)
        pdf.cell(0, 10, title, new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "I", 10)
        pdf.cell(0, 6, f"Course Handout - Page {idx}", new_x="LMARGIN", new_y="NEXT")
        pdf.ln(4)

        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, heading, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2)

        pdf.set_font("Helvetica", "", 11)
        pdf.multi_cell(0, 6.5, body.strip())

    out_path = SAMPLE_DIR / filename
    pdf.output(str(out_path))
    return out_path


def generate_all_samples() -> list[Path]:
    """Generate the sample course PDFs in data/sample_docs/."""
    rag_pages = [
        (
            "1. Introduction to Retrieval-Augmented Generation (RAG)",
            """
Retrieval-Augmented Generation (RAG) is a hybrid architecture that combines parametric knowledge stored inside a Large Language Model (LLM) with non-parametric external knowledge retrieved at inference time. Introduced to mitigate hallucinations and stale cutoff knowledge in closed-book LLMs, RAG grounds model responses in verifiable source documents.

A standard RAG pipeline consists of two major phases:
1. Offline Indexing Phase: Source documents such as PDF lecture notes, textbooks, and research papers are parsed page by page, split into overlapping text chunks, converted into dense vector embeddings, and stored in a vector index such as FAISS (Facebook AI Similarity Search).
2. Online Query Phase: When a learner or agent submits a query, the query is embedded into the same vector space. Nearest-neighbor similarity search retrieves the top-K most relevant passages, which are injected into the LLM prompt as grounded context.

Unlike fine-tuning, RAG allows instant knowledge updates without retraining model weights and makes source-and-page citation possible for academic integrity.
            """,
        ),
        (
            "2. Chunking Strategies, Embeddings, and FAISS Indexing",
            """
Document chunking directly determines retrieval precision and recall. If chunks are too large, irrelevant sentences dilute the embedding vector and waste context window tokens. If chunks are too small, critical definitions or causal explanations get severed across boundaries.

Recursive character text splitting attempts to split on paragraph breaks first, then newlines, then sentence boundaries, preserving semantic coherence. Overlapping windows (for example, a chunk size of 800 characters with 150 characters of overlap) ensure that key phrases near page or paragraph borders remain searchable.

Dense embedding models map each text chunk into a fixed-dimensional continuous vector space where semantic similarity corresponds to geometric proximity (cosine similarity or L2 Euclidean distance). FAISS IndexFlatL2 performs exact nearest-neighbor search over dense vectors and runs efficiently on CPU for course-scale document collections, making it ideal for cloud notebooks like Google Colab without requiring a dedicated GPU.
            """,
        ),
        (
            "3. Citation Grounding and Hallucination Mitigation",
            """
In educational assessment generation, factual accuracy is mandatory. Every generated study note claim and quiz question must be traceable back to a specific source file and page number. Retaining metadata fields such as 'source' (document filename) and 'page' (1-indexed page number) on every chunk enables downstream agents to emit explicit citations such as [retrieval_augmented_generation.pdf, p. 2].

Hallucinations in RAG workflows generally fall into two categories:
- Intrinsic contradictions: The generated statement or answer contradicts the retrieved passage.
- Extrinsic unsupported claims: The generated question introduces facts not present in the retrieved course material.

Automated evidence reviewers and external verification specialists cross-check each question against retrieved chunks. Any question lacking supporting evidence is flagged as UNSUPPORTED and must either be revised using grounded evidence or rejected prior to teacher approval.
            """,
        ),
    ]

    os_pages = [
        (
            "1. CPU Scheduling Fundamentals and Performance Criteria",
            """
In multiprogramming operating systems, CPU scheduling determines which ready process in the ready queue is allocated the CPU next. The short-term scheduler (or CPU scheduler) selects a process whenever the running process switches from running to waiting, terminates, or is preempted by an interrupt.

Five core metrics are used to evaluate CPU scheduling algorithms:
- CPU Utilization: Keeping the CPU as busy as possible (typically 40% to 90% in real systems).
- Throughput: Number of processes completed per unit time.
- Turnaround Time: Total time from process submission to process completion (waiting time + execution time).
- Waiting Time: Total time a process spends waiting in the ready queue.
- Response Time: Time from request submission until the first response is produced, critical for interactive systems.
            """,
        ),
        (
            "2. Classical Scheduling Algorithms: FCFS, SJF, and Round Robin",
            """
First-Come, First-Served (FCFS) scheduling is non-preemptive and executes processes strictly in arrival order using a FIFO queue. Although simple to implement, FCFS suffers from the convoy effect, where short CPU-bound processes wait behind one long CPU-bound process, inflating average waiting time.

Shortest-Job-First (SJF) scheduling assigns the CPU to the process with the smallest next CPU burst. SJF is provably optimal for minimizing average waiting time among non-preemptive algorithms, but true burst lengths are difficult to know in advance and must be predicted via exponential averaging. Preemptive SJF is known as Shortest-Remaining-Time-First (SRTF).

Round Robin (RR) scheduling is designed for time-sharing systems. Each ready process receives a fixed time quantum q (commonly 10 to 100 milliseconds). If the process does not finish within q, a timer interrupt preempts it and moves it to the tail of the ready queue. Choosing q too large degrades RR into FCFS; choosing q too small increases context-switch overhead.
            """,
        ),
        (
            "3. Deadlocks and the Four Coffman Conditions",
            """
A deadlock occurs when a set of processes are permanently blocked because each process holds a resource and waits for another resource held by another process in the set.

According to Coffman et al., a deadlock can arise only if all four of the following conditions hold simultaneously:
1. Mutual Exclusion: At least one resource must be held in a non-sharable mode.
2. Hold and Wait: A process is currently holding at least one resource and waiting to acquire additional resources held by other processes.
3. No Preemption: Resources cannot be forcibly taken away from a process; they are released only voluntarily.
4. Circular Wait: A closed chain of processes exists such that each process waits for a resource held by the next process in the chain.

Deadlock prevention breaks at least one of the four Coffman conditions (for example, imposing a strict global ordering on resource types to eliminate Circular Wait), whereas deadlock avoidance uses algorithms such as the Banker's Algorithm to ensure the system never enters an unsafe state.
            """,
        ),
    ]

    p1 = _create_pdf(
        "retrieval_augmented_generation.pdf",
        "CS401: Retrieval-Augmented Generation & Grounded AI",
        rag_pages,
    )
    p2 = _create_pdf(
        "operating_systems_scheduling.pdf",
        "CS302: Operating Systems - CPU Scheduling & Deadlocks",
        os_pages,
    )
    return [p1, p2]


if __name__ == "__main__":
    paths = generate_all_samples()
    for p in paths:
        print(f"Generated sample PDF: {p}")
