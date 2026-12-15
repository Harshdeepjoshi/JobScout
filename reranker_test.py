
import torch
import time
from sentence_transformers import CrossEncoder

MODEL_PATH = "models/Qwen3-Reranker-0.6B"

print("GPU:", torch.cuda.get_device_name(0))
print("Loading reranker...")

load_start = time.perf_counter()

model = CrossEncoder(
    MODEL_PATH,
    device="cuda",
    max_length=4096,
    trust_remote_code=True
)

print(f"Model loaded in {time.perf_counter() - load_start:.2f}s")
print("Model device:", model.model.device)

resume = """
B.Tech Computer Science.
1 year professional experience.
Python, FastAPI, React, JavaScript.
PostgreSQL, SQL, REST APIs, Docker.
Experience building production applications.
"""

jobs = [
    {
        "title": "Python Backend Developer",
        "description": """
        Requires 1-2 years experience.
        Python, FastAPI, PostgreSQL and REST APIs.
        """
    },
    {
        "title": "Frontend Developer",
        "description": """
        Requires 3 years experience.
        Angular, TypeScript and React.
        """
    },
    {
        "title": "Full Stack Developer",
        "description": """
        Requires 1 year experience.
        React, Python, SQL and REST APIs.
        """
    }
]

pairs = [
    (resume, job["description"])
    for job in jobs
]

print("\nRanking jobs...")

torch.cuda.synchronize()
start = time.perf_counter()

scores = model.predict(
    pairs,
    batch_size=1,
    show_progress_bar=True
)

torch.cuda.synchronize()
elapsed = time.perf_counter() - start

ranked = sorted(
    zip(scores, jobs),
    key=lambda x: float(x[0]),
    reverse=True
)

print(f"\nTotal ranking time: {elapsed:.3f}s")
print(f"Average time/job: {elapsed/len(jobs):.3f}s")

print("\n========== RANKINGS ==========")

for rank, (score, job) in enumerate(ranked, 1):
    print(
        f"{rank}. {job['title']} "
        f"| Raw score: {float(score):.5f}"
    )

print("\nGPU memory used:",
      round(torch.cuda.max_memory_allocated() / 1024**3, 2),
      "GB")
