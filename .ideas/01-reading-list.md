# Memory-First Agent SDK: Comprehensive Reading List

A curated roadmap to understand everything needed to build a **memory-first agent framework** with optional **vLLM decoder-level optimization**.

---

## 1. Foundations: Transformers & Memory-Augmented Models

### 1.1 Core Transformer Architecture

| Resource | Type | Why It Matters |
|----------|------|----------------|
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., 2017) | Paper | Canonical intro to transformers. Understand decoder blocks, self-attention, residual streams before adding memory heads. |
| [Transformer (Wikipedia)](https://en.wikipedia.org/wiki/Transformer_(deep_learning)) | Reference | High-level refresher on encoder-only, decoder-only, encoder-decoder variants. |

**Focus Areas:**
- Decoder stack structure (masked self-attention)
- How positional encodings and attention masks work
- Multi-head attention composition with feed-forward layers

### 1.2 Classical Memory-Augmented Neural Nets

These predate LLMs but provide the conceptual language for "external memory."

| Resource | Type | Why It Matters |
|----------|------|----------------|
| [Neural Turing Machines](https://arxiv.org/abs/1410.5401) (Graves et al., 2014) | Paper | Explicit read/write external memory controlled by neural network—the basic idea behind learned memory controllers. |
| [Memory Networks](https://arxiv.org/abs/1410.3916) (Weston et al., 2014) | Paper | Differentiable memory for QA, directly relevant to "memorized facts" and "episodic memory." |
| [LSTM](https://www.bioinf.jku.at/publications/older/2604.pdf) (Hochreiter & Schmidhuber, 1997) | Classic | Intuition for gated memory cells—similar gating ideas appear in modern GMU architectures. |

---

## 2. vLLM & High-Throughput Inference

### 2.1 PagedAttention & Core vLLM

| Resource | Type | Why It Matters |
|----------|------|----------------|
| [vLLM PagedAttention Paper](https://arxiv.org/abs/2309.06180) | Paper | The backbone of vLLM's KV cache management. Understanding paging tells you where memory-related changes can plug in. |
| [vLLM V1 Architecture (DeepWiki)](https://deepwiki.com/vllm-project/vllm/2.2-worker-and-model-execution) | Docs | Explains decoupled engine, scheduler, worker processes—where to integrate memory-aware backends. |
| [vLLM V1 Overview (Red Hat)](https://developers.redhat.com/articles/2025/01/28/vllm-v1-a-major-upgrade-vllms-core-architecture) | Blog | High-level V1 improvements before diving into code. |
| [Inside vLLM: Anatomy of High-Throughput Inference](https://blog.vllm.ai/2025/09/05/anatomy-of-vllm.html) | Blog | Walks through scheduler, model executor, structured output manager. |

**Key vLLM Files to Study:**
```
vllm/attention/layer.py              # Attention layer definitions
vllm/attention/backends/             # FlashAttention, xFormers, etc.
vllm/v1/worker/gpu_model_runner.py   # Decode loop
vllm/v1/spec_decode/                 # Speculative decoding reference
```

### 2.2 Speculative Decoding in vLLM

| Resource | Type | Why It Matters |
|----------|------|----------------|
| [Speculative Decoding in vLLM](https://blog.vllm.ai/2024/10/17/spec-decode.html) | Blog | How vLLM does Medusa/Eagle/SuffixDecoding. Shows how proposals & verification flow through decode path. |
| [vLLM Speculative Decoding Docs](https://docs.vllm.ai/en/stable/features/spec_decode.html) | Docs | Configuration options for draft models, EAGLE support. |
| [EAGLE](https://sites.google.com/view/eagle-llm) | Paper | Top-performing speculative approach per Spec-Bench. Uses last hidden states + sampled embeddings. |
| [Fly Eagle(3) Fly (Red Hat)](https://developers.redhat.com/articles/2025/07/01/fly-eagle3-fly-faster-inference-vllm-speculative-decoding) | Blog | EAGLE-3 integration in vLLM 0.9.1, up to 2.5x speedup. |

---

## 3. KV Cache / Prefix / Semantic Caching

### 3.1 Prefix Caching

| Resource | Type | Why It Matters |
|----------|------|----------------|
| vLLM Prefix Caching Docs | Docs | "Don't recompute the same prefix KV." For per-user memory prefix, this is exactly what you want. |
| [NVIDIA TensorRT-LLM KV Reuse](https://developer.nvidia.com/blog/introducing-new-kv-cache-reuse-optimizations-in-nvidia-tensorrt-llm/) | Blog | Priority-based KV cache eviction, 20% cache hit improvement. |

### 3.2 LMCache & PD Disaggregation

| Resource | Type | Why It Matters |
|----------|------|----------------|
| [LMCache + vLLM V1](https://blog.lmcache.ai/en/2025/04/29/bringing-state-of-the-art-pd-speed-to-vllm-v1-with-lmcache/) | Blog | Prefill–Decode disaggregation and KV cache sharing—very close to what a Memory Engine might do. |
| [DistServe (OSDI '24)](https://arxiv.org/abs/2401.09670) | Paper | 7.4x more requests by disaggregating prefill/decode onto separate GPUs. |
| [DistServe Blog](https://hao-ai-lab.github.io/blogs/distserve/) | Blog | Explains goodput optimization, TTFT vs TPOT tradeoffs. |

### 3.3 Semantic Caching

| Resource | Type | Why It Matters |
|----------|------|----------------|
| [GPTCache](https://github.com/zilliztech/GPTCache) | GitHub | Open-source semantic cache with embedding-based similarity. Integrates with LangChain, LlamaIndex. |
| [GPTCache Tutorial (DataCamp)](https://www.datacamp.com/tutorial/gptcache-tutorial-enhancing-efficiency-in-llm-applications) | Tutorial | Hands-on guide to semantic caching. |
| [MeanCache](https://arxiv.org/html/2403.02694v3) | Paper | User-centric semantic cache, 83% storage reduction, federated learning for privacy. |
| [SCALM](https://arxiv.org/html/2406.00025v1) | Paper | 63% higher cache hit ratio than GPTCache, 77% token savings. |
| [Semantic Caching Survey (JSAER)](https://jsaer.com/download/vol-11-iss-9-2024/JSAER2024-11-9-155-164.pdf) | Paper | ~31% of ChatGPT queries have semantic similarity to prior requests. |

### 3.4 KV Cache Compression & Eviction

| Resource | Type | Why It Matters |
|----------|------|----------------|
| [KV Cache Compression Survey](https://arxiv.org/html/2407.18003v4) | Survey | Eviction, merging, quantization methods. |
| [ChunkKV](https://arxiv.org/html/2502.00299v1) | Paper | Semantic chunk-based compression, retains informative semantic chunks. |
| [ClusterKV](https://arxiv.org/abs/2412.03213) | Paper | Recallable compression via semantic clusters, 2x speedup with 1-2k KV budget. |
| [Awesome KV Cache Compression](https://github.com/October2001/Awesome-KV-Cache-Compression) | GitHub | Curated paper list (H2O, SnapKV, FastGen, NACL, etc.). |

---

## 4. Long-Term Memory for LLM Agents

### 4.1 Canonical Agent Memory Papers

| Resource | Type | Why It Matters |
|----------|------|----------------|
| [Generative Agents (Stanford)](https://arxiv.org/abs/2304.03442) (Park et al., 2023) | Paper | Most cited work on agent memory. Memory streams + reflection + summarization. Basically the high-level design for Memory Engine semantics. |
| [Voyager](https://arxiv.org/abs/2305.16291) (Wang et al., 2023) | Paper | Skills library for lifelong learning in Minecraft. Memory becomes skills/tools, not just text. 3.3x more unique items, 15.3x faster milestones. |
| [Project Page](https://voyager.minedojo.org/) | Website | Interactive demos of skill accumulation. |

### 4.2 MemGPT / Letta

| Resource | Type | Why It Matters |
|----------|------|----------------|
| [MemGPT Paper](https://arxiv.org/abs/2310.08560) | Paper | OS-inspired memory hierarchy for LLMs. Treats context window like RAM, external storage like disk. |
| [Letta GitHub](https://github.com/letta-ai/letta) | GitHub | Production version of MemGPT. Self-editing memory, perpetual agents. |
| [Letta Research Background](https://docs.letta.com/concepts/letta) | Docs | Memory blocks, agentic context engineering, memory hierarchy. |
| [LLMs as Operating Systems (DeepLearning.AI)](https://www.deeplearning.ai/short-courses/llms-as-operating-systems-agent-memory/) | Course | Free course by MemGPT founders on agent memory. |
| [Agent Memory Benchmark](https://www.letta.com/blog/benchmarking-ai-agent-memory) | Blog | "Is a filesystem all you need?" Comparison of memory approaches. |

### 4.3 Zep: Temporal Knowledge Graphs

| Resource | Type | Why It Matters |
|----------|------|----------------|
| [Zep Paper](https://arxiv.org/abs/2501.13956) | Paper | Temporal knowledge graph for agent memory. 94.8% on DMR benchmark (beats MemGPT 93.4%). |
| [Zep Platform](https://www.getzep.com/) | Product | Production memory layer with Graphiti KG engine. |
| [Zep State of the Art](https://blog.getzep.com/state-of-the-art-agent-memory/) | Blog | 18.5% accuracy improvement, 90% latency reduction vs baselines. |
| [Zep + LangChain](https://python.langchain.com/docs/integrations/memory/zep_memory/) | Docs | Integration guide. |

---

## 5. Memory-Augmented Transformer Architectures

### 5.1 Recent 2024 Advances

| Resource | Type | Key Innovation |
|----------|------|----------------|
| [Memory-Augmented Transformers Survey](https://arxiv.org/html/2508.10824v1) | Survey | Comprehensive review from neuroscience principles to technical solutions. |
| [Memformer](https://arxiv.org/abs/2010.06891) | Paper | Cross-attention between layer activations and external memory banks. Linear time, constant space complexity. |
| [TransformerFAM](https://arxiv.org/abs/2404.09173) | Paper | Feedback attention loops within each layer, creating internal working memory for indefinite contexts. |
| [ARMT](https://arxiv.org/abs/2407.04841) | Paper | Associative memory blocks for 50M token reasoning, hippocampal-inspired. |
| [Titans](https://arxiv.org/abs/2501.00663) | Paper | Write-triggers based on prediction-error surprise (dopamine-gated consolidation). |
| [Memory Layers at Scale](https://arxiv.org/abs/2412.09764) | Paper | Product-key lookup across billions of entries, sub-linear top-k search. |

### 5.2 Decoder-Level Memory Integration

| Resource | Type | Why It Matters |
|----------|------|----------------|
| [Decoder-Hybrid-Decoder (GMU)](https://arxiv.org/abs/2507.06607) | Paper | Gated Memory Units sharing memory readout across layers. Direct relevance to adding memory module into decoder path. |
| [Compressive Transformers](https://arxiv.org/abs/1911.05507) (Rae et al., 2019) | Paper | Compressing older activations into smaller memory—similar to summarization + memory prefix. |
| [Memorizing Transformers](https://arxiv.org/abs/2203.08913) (Wu et al., 2022) | Paper | External key-value memory to extend context length. |
| [Tmema (2025)](https://www.nature.com/articles/s41598-025-98850-y) | Paper | External token memory updated via backprop for persona chat. |

---

## 6. Agent Frameworks & Context Management

### 6.1 LangGraph

| Resource | Type | Why It Matters |
|----------|------|----------------|
| [LangGraph Docs](https://langchain-ai.github.io/langgraph/) | Docs | Graph-based agent workflows, state management. |
| [LangGraph Long-Term Memory](https://blog.langchain.com/launching-long-term-memory-support-in-langgraph/) | Blog | New memory support (Python + JS). Store/recall across conversations. |
| [Long-Term Agentic Memory (DeepLearning.AI)](https://www.deeplearning.ai/short-courses/long-term-agentic-memory-with-langgraph/) | Course | Free course by Harrison Chase on LangGraph memory. |
| [LangGraph + MongoDB](https://www.mongodb.com/company/blog/product-release-announcements/powering-long-term-memory-for-agents-langgraph) | Blog | MongoDB as persistent memory backend. |
| [LangGraph + Redis](https://redis.io/blog/langgraph-redis-build-smarter-ai-agents-with-memory-persistence/) | Blog | Redis for ultra-fast read/write (<1ms), vector capabilities. |

### 6.2 Claude Agent SDK

| Resource | Type | Why It Matters |
|----------|------|----------------|
| [Claude Agent SDK Overview](https://docs.claude.com/en/api/agent-sdk/overview) | Docs | Production agent SDK with automatic context compaction. |
| [Context Management on Claude Platform](https://anthropic.com/news/context-management) | Blog | Context editing + memory tool: 39% improvement, 84% token reduction. |
| [Building Agents with Claude SDK](https://www.anthropic.com/engineering/building-agents-with-the-claude-agent-sdk) | Engineering | Subagents for context isolation, memory file system. |
| [Claude Agent SDK Tutorial (DataCamp)](https://www.datacamp.com/tutorial/how-to-use-claude-agent-sdk) | Tutorial | Hands-on guide with Sonnet 4.5. |
| [Claude Code Context Guide](https://blog.sshh.io/p/how-i-use-every-claude-code-feature) | Blog | Practical handbook for managing context in Claude Code. |

---

## 7. Specialized Inference: Morph & Fast Apply

### 7.1 Morph LLM

| Resource | Type | Why It Matters |
|----------|------|----------------|
| [Morph Fast Apply](https://www.morphllm.com/fast-apply-model) | Product | 10,500+ tok/s for code editing, 98% accuracy. The model to emulate for "memory apply." |
| [Morph 10K Barrier](https://www.morphllm.com/blog/morph-breaks-10k-barrier) | Blog | Technical details on B200 performance. |
| [Morph: Faster Agents](https://www.morphllm.com/blog/faster-agents) | Blog | How Morph enables faster coding agents. |
| [What is Morph For?](https://www.morphllm.com/blog/what-is-morph-for) | Blog | Product positioning, use cases. |
| [How Cursor Apply Works](https://morphllm.com/cursor-fast-apply) | Analysis | Deep technical analysis of Cursor's approach (1000 tok/s) vs Morph (10,500 tok/s). |

**Key Morph Insights:**
- Uses original code as speculation for decoder
- 3x speedup on speculation hits, only 5% penalty on misses
- V2 speculates on semantic patterns (function signatures often unchanged)
- 17-40x improvement for 15k+ token files

---

## 8. RAG & Retrieval as Memory Backend

| Resource | Type | Why It Matters |
|----------|------|----------------|
| [RAG Original Paper](https://arxiv.org/abs/2005.11401) (Lewis et al., 2020) | Paper | Baseline RAG design. Your memory engine is specialized RAG where corpus = user memories. |
| [RAG Survey 2024](https://arxiv.org/abs/2312.10997) | Survey | Maps RAG variants (late vs early fusion, iterative retrieval). |
| [Self-RAG](https://arxiv.org/abs/2310.11511) | Paper | LLM decides when to retrieve, what to retrieve, how to use it. |
| [CRAG (Corrective RAG)](https://arxiv.org/abs/2401.15884) | Paper | Self-correcting retrieval augmentation. |

---

## 9. Suggested Learning Path

### Week 1: Core Architecture
- Read: "Attention Is All You Need", Transformer wiki
- Study: vLLM V1 architecture docs, `vllm/attention/layer.py`

### Week 2: Caching & PD Disaggregation
- Read: vLLM PagedAttention paper, LMCache blog, DistServe paper
- Experiment: Run vLLM with prefix caching enabled

### Week 3: Agent Memory Concepts
- Read: Generative Agents, Voyager, MemGPT/Letta docs
- Design: Sketch Memory Engine semantics (what to store, when to recall)

### Week 4: Agent Frameworks
- Study: LangGraph docs, Claude Agent SDK docs
- Design: Public API for `MemoryAgent`, `memory_read/write`

### Week 5-6: Architectural Extensions
- Read: GMU paper, Compressive Transformers, Memorizing Transformers
- Decide: V1 orchestration-only vs V2 decoder-level memory head

---

## 10. Quick Reference: Key GitHub Repos

| Repo | Description |
|------|-------------|
| [vllm-project/vllm](https://github.com/vllm-project/vllm) | High-throughput LLM serving |
| [letta-ai/letta](https://github.com/letta-ai/letta) | Stateful agents with memory |
| [getzep/zep](https://github.com/getzep/zep) | Temporal knowledge graph memory |
| [zilliztech/GPTCache](https://github.com/zilliztech/GPTCache) | Semantic cache for LLMs |
| [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph) | Agent framework with state management |
| [MineDojo/Voyager](https://github.com/MineDojo/Voyager) | Lifelong learning agent |
| [LLMServe/DistServe](https://github.com/LLMServe/DistServe) | PD disaggregation serving |
| [October2001/Awesome-KV-Cache-Compression](https://github.com/October2001/Awesome-KV-Cache-Compression) | Curated compression papers |
