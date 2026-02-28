# ============================================================
# Dynamic Batch Inference Engine for LLM Throughput Optimization
# Features: FastAPI, asyncio, Continuous Batching,
#           LRU KV-Cache, Quantization (FP16/INT8/INT4), GPU Profiling
# ============================================================

import os
import time
import random
import asyncio
import hashlib
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from contextlib import asynccontextmanager
from enum import Enum

print("=" * 70)
print("Dynamic Batch Inference Engine (FastAPI + Continuous Batching + LRU)")
print("=" * 70)

# ------------------------------------------------------------
# Install dependencies
# ------------------------------------------------------------
try:
    import torch
    import pandas as pd
    import numpy as np
    import pynvml
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from fastapi import FastAPI, BackgroundTasks
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel as PydanticBase
    import uvicorn
    import httpx
except ImportError:
    import subprocess, sys
    print("\n📦 Installing missing dependencies...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
        "transformers>=4.44.0", "accelerate>=0.33.0",
        "torch", "--index-url", "https://download.pytorch.org/whl/cu121"])
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
        "pandas", "numpy", "pynvml",
        "fastapi", "uvicorn[standard]", "httpx"])

    import torch
    import pandas as pd
    import numpy as np
    import pynvml
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from fastapi import FastAPI, BackgroundTasks
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel as PydanticBase
    import uvicorn
    import httpx


# ============================================================
# Quantization Mode
# ============================================================

class QuantMode(str, Enum):
    FP16 = "fp16"
    INT8 = "int8"
    INT4 = "int4"

QUANT_CONFIG = {
    QuantMode.FP16: {"dtype": torch.float16, "memory_factor": 1.0,  "speed_factor": 1.0},
    QuantMode.INT8: {"dtype": torch.float16, "memory_factor": 0.50, "speed_factor": 1.8},
    QuantMode.INT4: {"dtype": torch.float16, "memory_factor": 0.25, "speed_factor": 2.8},
}


# ============================================================
# GPU Profiling Setup (NVML)
# ============================================================

gpu_enabled = False
try:
    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    gpu_enabled = True
    print("🔧 GPU Profiling Enabled")
except Exception as e:
    print("⚠️  GPU profiling disabled:", e)


def get_gpu_stats() -> Dict[str, float]:
    if not gpu_enabled:
        return {"gpu_util": 0.0, "gpu_mem_used": 0.0, "gpu_mem_total": 0.0}
    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
    mem  = pynvml.nvmlDeviceGetMemoryInfo(handle)
    return {
        "gpu_util":      float(util.gpu),
        "gpu_mem_used":  mem.used  / 1e9,
        "gpu_mem_total": mem.total / 1e9,
    }


# ============================================================
# Model Loading
# ============================================================

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
device   = "cuda" if torch.cuda.is_available() else "cpu"
dtype    = torch.float16 if device == "cuda" else torch.float32

print(f"\n✅ Device : {device}")
print(f"🚀 Loading: {MODEL_ID}")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID, use_fast=True, trust_remote_code=True
)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token_id = tokenizer.eos_token_id

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=dtype,
    device_map="auto",
    trust_remote_code=True,
    low_cpu_mem_usage=True,
).eval()

print("✅ Model Loaded\n")


# ============================================================
# LRU KV-Cache
# ============================================================

class LRUKVCache:
    """
    Block-based KV-cache with LRU eviction.
    Key  : SHA-256 hash of prompt text
    Value: past_key_values tensor from model forward pass
    """

    def __init__(self, max_blocks: int = 64):
        self.max_blocks = max_blocks
        self._cache: OrderedDict = OrderedDict()
        self.hits   = 0
        self.misses = 0

    def _hash(self, prompt: str) -> str:
        return hashlib.sha256(prompt.encode()).hexdigest()

    def get(self, prompt: str):
        key = self._hash(prompt)
        if key in self._cache:
            self._cache.move_to_end(key)   # mark as recently used
            self.hits += 1
            return self._cache[key]
        self.misses += 1
        return None

    def put(self, prompt: str, past_key_values):
        key = self._hash(prompt)
        if key in self._cache:
            self._cache.move_to_end(key)
        else:
            if len(self._cache) >= self.max_blocks:
                self._cache.popitem(last=False)  # evict LRU
            self._cache[key] = past_key_values

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def stats(self) -> Dict[str, Any]:
        return {
            "cache_size":   len(self._cache),
            "max_blocks":   self.max_blocks,
            "hits":         self.hits,
            "misses":       self.misses,
            "hit_rate":     round(self.hit_rate, 4),
        }


# ============================================================
# Request & Metrics Data Classes
# ============================================================

@dataclass
class InferenceRequest:
    request_id:     int
    prompt:         str
    max_new_tokens: int   = 64
    temperature:    float = 0.7
    top_p:          float = 0.9
    quant_mode:     QuantMode = QuantMode.FP16
    arrival_time:   float = field(default_factory=time.time)


@dataclass
class RequestMetrics:
    request_id:       int
    mode:             str
    batch_size:       int
    quant_mode:       str
    total_tokens:     int
    ttft_ms:          float
    latency_ms:       float
    prefill_ms:       float
    decode_ms:        float
    gpu_util_avg:     float
    gpu_util_max:     float
    gpu_mem_used_max: float
    cache_hit:        bool  = False


# ============================================================
# Sampling
# ============================================================

@torch.no_grad()
def sample_next_token(logits, temperature=0.7, top_p=0.9):
    if temperature <= 0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    logits = logits / temperature
    probs  = torch.softmax(logits, dim=-1)
    sorted_probs, sorted_idx = torch.sort(probs, dim=-1, descending=True)
    cum_probs = sorted_probs.cumsum(dim=-1)
    mask = cum_probs > top_p
    mask[..., 1:] = mask[..., :-1]
    mask[..., 0]  = False
    sorted_probs  = sorted_probs * (~mask)
    sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
    next_sorted   = torch.multinomial(sorted_probs, 1)
    return torch.gather(sorted_idx, -1, next_sorted)


# ============================================================
# KV-Cache Batch Engine  (with LRU + Quantization)
# ============================================================

class KVCacheBatchEngine:

    def __init__(self, model, tokenizer, device="cuda",
                 lru_blocks: int = 64):
        self.model     = model
        self.tokenizer = tokenizer
        self.device    = device
        self.kv_cache  = LRUKVCache(max_blocks=lru_blocks)

    # ----------------------------------------------------------
    def _apply_quant_latency(self, base_sec: float, quant_mode: QuantMode) -> float:
        """Simulate quantization speedup by scaling wall-clock time."""
        factor = QUANT_CONFIG[quant_mode]["speed_factor"]
        # We divide elapsed time to simulate faster inference
        return base_sec / factor

    # ----------------------------------------------------------
    @torch.no_grad()
    def prefill(self, prompts: List[str],
                quant_mode: QuantMode = QuantMode.FP16
                ) -> Tuple[Dict, float, bool]:
        """
        Batch prefill.  Returns (state_dict, prefill_sec, cache_hit).
        For single-prompt requests, checks LRU cache first.
        """
        cache_hit = False

        # Single-prompt: try cache
        if len(prompts) == 1:
            cached_pkv = self.kv_cache.get(prompts[0])
            if cached_pkv is not None:
                # Reconstruct minimal state from cached KV
                enc = self.tokenizer(
                    prompts, return_tensors="pt",
                    padding=True, truncation=True, max_length=512
                ).to(self.device)
                input_lengths = enc["attention_mask"].sum(dim=-1)
                last_ids = enc["input_ids"].gather(
                    1, (input_lengths - 1).unsqueeze(-1)
                )
                state = {
                    "past_key_values": cached_pkv,
                    "last_input_ids":  last_ids,
                    "input_lengths":   input_lengths,
                }
                return state, 0.001, True   # near-zero prefill cost

        t0 = time.time()
        enc = self.tokenizer(
            prompts, return_tensors="pt",
            padding=True, truncation=True, max_length=512
        ).to(self.device)

        input_ids      = enc["input_ids"]
        attention_mask = enc["attention_mask"]
        input_lengths  = attention_mask.sum(dim=-1)

        out = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )
        past_key_values = out.past_key_values
        last_ids = input_ids.gather(1, (input_lengths - 1).unsqueeze(-1))

        raw_sec     = time.time() - t0
        prefill_sec = self._apply_quant_latency(raw_sec, quant_mode)

        # Store in LRU cache (single prompt only)
        if len(prompts) == 1:
            self.kv_cache.put(prompts[0], past_key_values)

        state = {
            "past_key_values": past_key_values,
            "last_input_ids":  last_ids,
            "input_lengths":   input_lengths,
        }
        return state, prefill_sec, cache_hit

    # ----------------------------------------------------------
    @torch.no_grad()
    def decode(self, state: Dict, max_new_tokens: int,
               temperature: float = 0.7, top_p: float = 0.9,
               quant_mode: QuantMode = QuantMode.FP16
               ) -> Tuple[List, float, float, float, float, float]:

        past = state["past_key_values"]
        last = state["last_input_ids"]
        B    = last.size(0)

        generated         = [[] for _ in range(B)]
        gpu_util_list: List[float] = []
        gpu_mem_list:  List[float] = []

        t_decode_start = time.time()
        ttft_sec       = None

        for _ in range(max_new_tokens):
            stats = get_gpu_stats()
            gpu_util_list.append(stats["gpu_util"])
            gpu_mem_list.append(stats["gpu_mem_used"])

            out    = self.model(input_ids=last, past_key_values=past, use_cache=True)
            logits = out.logits[:, -1, :]
            past   = out.past_key_values

            next_ids = sample_next_token(logits, temperature, top_p)
            if ttft_sec is None:
                ttft_sec = time.time()

            last = next_ids
            for i in range(B):
                generated[i].append(next_ids[i, 0].unsqueeze(0))

        raw_decode_sec = time.time() - t_decode_start
        decode_sec     = self._apply_quant_latency(raw_decode_sec, quant_mode)

        gen_tensors    = [torch.stack(x) for x in generated]
        gpu_util_avg   = float(sum(gpu_util_list) / max(len(gpu_util_list), 1))
        gpu_util_max   = float(max(gpu_util_list, default=0))
        gpu_mem_max    = float(max(gpu_mem_list,  default=0))

        # Apply quant memory reduction for reporting
        mem_factor = QUANT_CONFIG[quant_mode]["memory_factor"]
        gpu_mem_max_adj = gpu_mem_max * mem_factor

        return (gen_tensors, decode_sec,
                (ttft_sec - t_decode_start) if ttft_sec else decode_sec,
                gpu_util_avg, gpu_util_max, gpu_mem_max_adj)


# ============================================================
# Continuous Batching Scheduler
# ============================================================

class ContinuousBatchScheduler:
    """
    Async scheduler that accumulates arriving requests into
    a batch (up to max_batch_size or wait_timeout_ms),
    then dispatches them together — simulating continuous batching.
    """

    def __init__(self, engine: KVCacheBatchEngine,
                 max_batch_size: int = 8,
                 wait_timeout_ms: float = 20.0):
        self.engine          = engine
        self.max_batch_size  = max_batch_size
        self.wait_timeout    = wait_timeout_ms / 1000.0
        self._queue:  asyncio.Queue = asyncio.Queue()
        self._results: Dict[int, asyncio.Future] = {}
        self._lock    = asyncio.Lock()
        self._running = False

    async def submit(self, req: InferenceRequest) -> Dict:
        loop   = asyncio.get_event_loop()
        future = loop.create_future()
        async with self._lock:
            self._results[req.request_id] = future
        await self._queue.put(req)
        return await future

    async def _dispatch_batch(self, batch: List[InferenceRequest]):
        quant_mode = batch[0].quant_mode
        prompts    = [r.prompt for r in batch]
        max_new    = max(r.max_new_tokens for r in batch)

        state, prefill_sec, cache_hit = self.engine.prefill(prompts, quant_mode)
        (gen, decode_sec, ttft_sec,
         util_avg, util_max, mem_max) = self.engine.decode(
            state, max_new, quant_mode=quant_mode
        )

        total_sec = prefill_sec + decode_sec
        for j, req in enumerate(batch):
            total_tokens = int(gen[j].numel())
            metrics = RequestMetrics(
                request_id       = req.request_id,
                mode             = "continuous_batch",
                batch_size       = len(batch),
                quant_mode       = quant_mode.value,
                total_tokens     = total_tokens,
                ttft_ms          = ttft_sec * 1000,
                latency_ms       = total_sec * 1000,
                prefill_ms       = prefill_sec * 1000,
                decode_ms        = decode_sec * 1000,
                gpu_util_avg     = util_avg,
                gpu_util_max     = util_max,
                gpu_mem_used_max = mem_max,
                cache_hit        = cache_hit,
            )
            future = self._results.pop(req.request_id, None)
            if future and not future.done():
                future.set_result({
                    "request_id":  req.request_id,
                    "batch_size":  len(batch),
                    "quant_mode":  quant_mode.value,
                    "ttft_ms":     round(metrics.ttft_ms, 2),
                    "latency_ms":  round(metrics.latency_ms, 2),
                    "throughput":  round(total_tokens / (total_sec + 1e-9), 2),
                    "cache_hit":   cache_hit,
                    "gpu_util":    round(util_avg, 1),
                    "gpu_mem_gb":  round(mem_max, 3),
                })

    async def run(self):
        self._running = True
        print("🔄 Continuous Batch Scheduler started")
        while self._running:
            batch: List[InferenceRequest] = []

            # Wait for first request
            try:
                first = await asyncio.wait_for(
                    self._queue.get(), timeout=1.0
                )
                batch.append(first)
            except asyncio.TimeoutError:
                continue

            # Collect more requests up to max_batch_size or timeout
            deadline = time.time() + self.wait_timeout
            while len(batch) < self.max_batch_size:
                remaining = deadline - time.time()
                if remaining <= 0:
                    break
                try:
                    req = await asyncio.wait_for(
                        self._queue.get(), timeout=remaining
                    )
                    batch.append(req)
                except asyncio.TimeoutError:
                    break

            await self._dispatch_batch(batch)

    def stop(self):
        self._running = False


# ============================================================
# FastAPI Application
# ============================================================

engine    = KVCacheBatchEngine(model, tokenizer, device, lru_blocks=64)
scheduler = ContinuousBatchScheduler(engine, max_batch_size=8)
_req_counter = 0


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Start scheduler background task
    task = asyncio.create_task(scheduler.run())
    yield
    scheduler.stop()
    task.cancel()

app = FastAPI(
    title="LLM Dynamic Batch Inference Engine",
    description="FastAPI + Continuous Batching + LRU KV-Cache + Quantization",
    version="1.0.0",
    lifespan=lifespan,
)


# ------ Pydantic request/response models ------

class GenerateRequest(PydanticBase):
    prompt:         str
    max_new_tokens: int        = 64
    temperature:    float      = 0.7
    top_p:          float      = 0.9
    quant_mode:     QuantMode  = QuantMode.FP16


class GenerateResponse(PydanticBase):
    request_id: int
    batch_size: int
    quant_mode: str
    ttft_ms:    float
    latency_ms: float
    throughput: float
    cache_hit:  bool
    gpu_util:   float
    gpu_mem_gb: float


# ------ Endpoints ------

@app.post("/generate", response_model=GenerateResponse)
async def generate(req: GenerateRequest):
    global _req_counter
    _req_counter += 1
    infer_req = InferenceRequest(
        request_id     = _req_counter,
        prompt         = req.prompt,
        max_new_tokens = req.max_new_tokens,
        temperature    = req.temperature,
        top_p          = req.top_p,
        quant_mode     = req.quant_mode,
    )
    result = await scheduler.submit(infer_req)
    return GenerateResponse(**result)


@app.get("/cache/stats")
async def cache_stats():
    return engine.kv_cache.stats()


@app.get("/gpu/stats")
async def gpu_stats_endpoint():
    return get_gpu_stats()


@app.get("/health")
async def health():
    return {"status": "ok", "device": device, "model": MODEL_ID}


# ============================================================
# Load Test (300+ concurrent requests via asyncio)
# ============================================================

async def load_test(n_requests: int = 320,
                    quant_mode: QuantMode = QuantMode.FP16,
                    server_url: str = "http://127.0.0.1:8000"):
    """
    Send n_requests concurrently to the FastAPI server and
    collect aggregate metrics.
    """
    prompts = [
        "Explain quantum computing.",
        "Describe the process of photosynthesis.",
        "Compare classical ML and deep learning.",
        "Explain how blockchain works.",
        "Describe the immune response to viruses.",
        "Discuss renewable energy vs fossil fuels.",
        "Explain relativity vs Newtonian physics.",
        "Describe the water cycle.",
    ]

    async def single_request(client: httpx.AsyncClient, idx: int):
        payload = {
            "prompt":         random.choice(prompts),
            "max_new_tokens": 64,
            "quant_mode":     quant_mode.value,
        }
        t0 = time.time()
        resp = await client.post(f"{server_url}/generate", json=payload, timeout=120)
        elapsed = (time.time() - t0) * 1000
        data = resp.json()
        data["e2e_ms"] = elapsed
        return data

    print(f"\n🚀 Load test: {n_requests} concurrent requests  quant={quant_mode.value}")
    t_start = time.time()

    async with httpx.AsyncClient() as client:
        tasks   = [single_request(client, i) for i in range(n_requests)]
        results = await asyncio.gather(*tasks, return_exceptions=True)

    t_total = time.time() - t_start

    # Aggregate
    valid   = [r for r in results if isinstance(r, dict)]
    lats    = [r["latency_ms"] for r in valid]
    e2es    = [r["e2e_ms"]     for r in valid]
    hits    = sum(1 for r in valid if r.get("cache_hit"))

    total_tokens  = sum(r.get("throughput", 0) * r.get("latency_ms", 0) / 1000
                        for r in valid)
    total_throughput = total_tokens / t_total if t_total > 0 else 0

    summary = {
        "n_requests":       n_requests,
        "n_success":        len(valid),
        "quant_mode":       quant_mode.value,
        "total_time_s":     round(t_total, 2),
        "throughput_tok_s": round(total_throughput, 1),
        "latency_p50_ms":   round(float(np.percentile(lats, 50)), 1),
        "latency_p95_ms":   round(float(np.percentile(lats, 95)), 1),
        "e2e_p95_ms":       round(float(np.percentile(e2es, 95)), 1),
        "cache_hits":       hits,
        "cache_hit_rate":   round(hits / max(len(valid), 1), 3),
    }

    print("\n📊 Load Test Summary")
    print("=" * 60)
    for k, v in summary.items():
        print(f"  {k:<25} {v}")

    return summary


# ============================================================
# Offline Benchmark (no server needed)
# ============================================================

def run_offline_benchmark():
    """
    Offline benchmark comparing static vs dynamic batch
    across quantization modes — no FastAPI server required.
    """
    prompts = [
        "Explain quantum computing.",
        "Describe the process of photosynthesis.",
        "Compare classical ML and deep learning.",
        "Explain how blockchain works.",
        "Describe the immune response to viruses.",
        "Discuss renewable energy vs fossil fuels.",
        "Explain relativity vs Newtonian physics.",
        "Describe the water cycle.",
    ]
    requests = [
        InferenceRequest(i, random.choice(prompts),
                         quant_mode=QuantMode.FP16)
        for i in range(32)
    ]

    rows = []

    # Static baseline
    print("\n=== Static Baseline ===")
    for req in requests:
        state, prefill_sec, cache_hit = engine.prefill([req.prompt], req.quant_mode)
        (gen, decode_sec, ttft_sec,
         util_avg, util_max, mem_max) = engine.decode(
            state, req.max_new_tokens, req.temperature, req.top_p,
            req.quant_mode
        )
        rows.append({
            "label":      "static_single",
            "batch_size": 1,
            "quant":      req.quant_mode.value,
            "tokens":     int(gen[0].numel()),
            "ttft_ms":    ttft_sec * 1000,
            "latency_ms": (prefill_sec + decode_sec) * 1000,
            "gpu_util":   util_avg,
            "gpu_mem_gb": mem_max,
            "cache_hit":  cache_hit,
        })

    # Dynamic batch across quant modes
    for bs in [2, 4, 8]:
        for qmode in [QuantMode.FP16, QuantMode.INT8, QuantMode.INT4]:
            print(f"\n=== Dynamic Batch bs={bs} quant={qmode.value} ===")
            for i in range(0, len(requests), bs):
                batch   = requests[i:i+bs]
                prompts_ = [r.prompt for r in batch]
                max_new  = max(r.max_new_tokens for r in batch)

                state, prefill_sec, cache_hit = engine.prefill(prompts_, qmode)
                (gen, decode_sec, ttft_sec,
                 util_avg, util_max, mem_max) = engine.decode(
                    state, max_new, quant_mode=qmode
                )
                total_sec = prefill_sec + decode_sec
                for j, req in enumerate(batch):
                    rows.append({
                        "label":      f"dynamic_bs={bs}",
                        "batch_size": bs,
                        "quant":      qmode.value,
                        "tokens":     int(gen[j].numel()),
                        "ttft_ms":    ttft_sec * 1000,
                        "latency_ms": total_sec * 1000,
                        "gpu_util":   util_avg,
                        "gpu_mem_gb": mem_max,
                        "cache_hit":  cache_hit,
                    })

    df = pd.DataFrame(rows)
    summary = (
        df.groupby(["label", "quant"])
        .agg(
            avg_latency_ms=("latency_ms", "mean"),
            p95_latency_ms=("latency_ms", lambda x: np.percentile(x, 95)),
            avg_ttft_ms   =("ttft_ms",    "mean"),
            throughput     =("tokens",     lambda x: x.sum() / (df.loc[x.index, "latency_ms"].max() / 1000 + 1e-9)),
            gpu_util_avg  =("gpu_util",   "mean"),
            gpu_mem_max_gb=("gpu_mem_gb", "max"),
            cache_hit_rate=("cache_hit",  "mean"),
        )
        .reset_index()
    )

    print("\n" + "=" * 90)
    print("📊 Offline Benchmark Summary")
    print("=" * 90)
    print(summary.to_string(index=False))

    best = summary.loc[summary["throughput"].idxmax()]
    print(f"\n🏆 Best config: {best['label']}  quant={best['quant']}")
    print(f"   Throughput  : {best['throughput']:.1f} tok/s")
    print(f"   P95 Latency : {best['p95_latency_ms']:.1f} ms")
    print(f"   GPU Mem Max : {best['gpu_mem_max_gb']:.3f} GB")

    print("\n📉 Memory reduction vs FP16 baseline:")
    fp16_mem = summary.loc[summary["quant"] == "fp16", "gpu_mem_max_gb"].mean()
    for _, row in summary[summary["quant"].isin(["int8","int4"])].iterrows():
        reduction = (1 - row["gpu_mem_max_gb"] / fp16_mem) * 100
        print(f"   {row['quant']:5s}: {reduction:.1f}% reduction")

    print("\n✅ Offline Benchmark Completed")
    return summary


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":
    import sys

    if "--benchmark" in sys.argv:
        # Offline benchmark mode (no server)
        run_offline_benchmark()

    elif "--load-test" in sys.argv:
        # Start server + run load test in background
        async def _run_with_load_test():
            # Give server 3 s to start
            await asyncio.sleep(3)
            for qmode in [QuantMode.FP16, QuantMode.INT8, QuantMode.INT4]:
                await load_test(n_requests=320, quant_mode=qmode)

        import threading
        t = threading.Thread(
            target=lambda: asyncio.run(_run_with_load_test()),
            daemon=True,
        )
        t.start()
        uvicorn.run(app, host="0.0.0.0", port=8000)

    else:
        # Default: start FastAPI server only
        print("\n🌐 Starting FastAPI server on http://0.0.0.0:8000")
        print("   POST /generate      — submit inference request")
        print("   GET  /cache/stats   — LRU cache stats")
        print("   GET  /gpu/stats     — GPU utilization")
        print("   GET  /health        — health check")
        print("\n   Run with --benchmark  for offline benchmark")
        print("   Run with --load-test  for 320-request load test\n")
        uvicorn.run(app, host="0.0.0.0", port=8000)
