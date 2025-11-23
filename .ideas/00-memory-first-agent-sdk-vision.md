# Memory-First Agent SDK: Vision & Architecture

## Executive Summary

Build a **LangGraph/Claude-Agent-SDK–style framework** where **long-term user/project memory is a built-in primitive**, not "just another vector DB." The backend can optionally use vLLM decoder-level tricks (like Morph's specialized decoder for code editing) to make memory retrieval and injection a first-class citizen at the inference layer.

---

## 1. The Problem with Current Agent Frameworks

### Status Quo

| Framework | Memory Approach | Limitation |
|-----------|-----------------|------------|
| LangChain | `ConversationBufferMemory`, `VectorStoreRetrieverMemory` | Memory is an afterthought—just context stuffing |
| LangGraph | State in graph nodes, checkpointers for persistence | Memory requires manual wiring, not automatic |
| Claude Agent SDK | `CLAUDE.md` files, context compaction | File-based, not structured API |
| AutoGPT/CrewAI | Plugin-based vector stores | No deep integration with inference |

### The Gap

- **Memory is bolted on**, not built in
- **No decoder-level optimization** for memory retrieval
- **Each user/project requires manual setup** for persistence
- **No standard memory semantics** (episodic, semantic, procedural)

---

## 2. Product Vision: Memory-First Agent SDK

### One-Sentence Pitch

> "Like Claude Agent SDK's context management, but memory is the primitive—with optional vLLM decoder-level optimization for lightning-fast, always-on memory."

### Three Layers

```
┌─────────────────────────────────────────────────────────────────┐
│  Layer A: Agent Runtime (Python SDK)                            │
│  ├── MemoryAgent, MemoryGraph, Tool abstractions               │
│  ├── Built-in memory_read/memory_write tools                   │
│  └── Memory profiles (short_term, long_term, scopes)           │
├─────────────────────────────────────────────────────────────────┤
│  Layer B: Memory Engine (Service)                               │
│  ├── apply_memory(user_id, events, state) → new_state          │
│  ├── retrieve_memory(user_id, query) → snippets                │
│  ├── Summarization, relevance scoring, consolidation           │
│  └── Semantic index per user/project                           │
├─────────────────────────────────────────────────────────────────┤
│  Layer C: vLLM Integration (Optional "Pro" Backend)            │
│  ├── Per-user memory prefix + prefix caching                   │
│  ├── Memory-aware attention head (MemoryDecoderLayer)          │
│  └── Multi-turn KV reuse (ChatCache-style)                     │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. What Makes This Different

### vs. LangGraph
- **LangGraph**: "Add memory to your graph"
- **Us**: "Memory IS the graph backbone"

### vs. Claude Agent SDK
- **Claude**: Context management for coding assistants
- **Us**: General-purpose memory for any agent domain

### vs. Zep/MemGPT
- **Zep**: Memory layer service (external)
- **MemGPT**: OS-inspired memory (orchestration only)
- **Us**: Memory engine + optional **decoder-level integration** (like Morph for code)

---

## 4. The "Morph for Memory" Angle

Morph achieved 10,500+ tok/s for code editing by:
1. Using original code as speculation for the decoder
2. Recognizing most edits preserve significant portions
3. Building a specialized decoder that understands code structure

**Our equivalent for memory:**
1. Use per-user memory prefix as "speculation" (their facts, preferences, history)
2. Recognize most agent interactions reference similar memory patterns
3. Build a specialized memory attention head that efficiently injects retrieved memory

---

## 5. Target Users

### Primary: AI Application Developers
- Building customer support bots that remember each user
- Personal AI assistants that learn over time
- Enterprise agents with organizational memory

### Secondary: Agent Framework Builders
- LangChain/LangGraph power users who want deeper memory
- Teams building custom agent architectures

### Tertiary: Inference Optimization Researchers
- Those exploring decoder modifications for RAG/memory
- vLLM contributors interested in memory-aware attention

---

## 6. Success Metrics

| Metric | Target |
|--------|--------|
| Memory retrieval latency | < 50ms p99 |
| Memory-augmented generation quality | +15% vs baseline RAG |
| Developer onboarding time | < 30 min to first memory-enabled agent |
| Throughput with memory | < 10% overhead vs vanilla vLLM |

---

## 7. Development Phases

### Phase 1: Orchestration-Only SDK (MVP)
- Python library: `MemoryAgent`, `MemoryGraph`
- Memory Engine as standalone service (Postgres/pgvector)
- No vLLM modifications

### Phase 2: Observability & Controls
- Memory dashboards: hit rate, size, usefulness
- Retention policies, scope management
- Memory debugging tools

### Phase 3: vLLM "Pro" Backend
- Per-user memory prefix with prefix caching
- Experiment with `MemoryDecoderLayer`
- ChatCache-style multi-turn optimization

### Phase 4: Production Hardening
- Multi-tenant memory isolation
- Memory encryption at rest
- Enterprise compliance features

---

## 8. Key Research to Build On

See companion documents:
- `01-reading-list.md` - Comprehensive literature
- `02-vllm-architecture.md` - vLLM internals analysis
- `03-memory-engine-design.md` - Memory Engine spec
- `04-agent-sdk-api.md` - SDK API design
