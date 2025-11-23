# Memory-First Agent SDK: Ideas & Research

This directory contains comprehensive research, design documents, and implementation plans for building a **memory-first agent framework** with optional vLLM decoder-level optimization.

## Documents

| Document | Description |
|----------|-------------|
| [00-memory-first-agent-sdk-vision.md](./00-memory-first-agent-sdk-vision.md) | Executive summary and product vision |
| [01-reading-list.md](./01-reading-list.md) | Comprehensive literature review (papers, docs, tutorials) |
| [02-vllm-architecture-analysis.md](./02-vllm-architecture-analysis.md) | vLLM internals analysis for memory integration |
| [03-memory-engine-design.md](./03-memory-engine-design.md) | Memory Engine specification and API |
| [04-agent-sdk-api-design.md](./04-agent-sdk-api-design.md) | MemoryAgent and MemoryGraph SDK design |
| [05-competitive-landscape.md](./05-competitive-landscape.md) | Competitive analysis and differentiation |
| [06-implementation-roadmap.md](./06-implementation-roadmap.md) | Phased implementation plan |

## The Big Idea

Build **"LangGraph + Zep + Morph"** combined:

```
┌─────────────────────────────────────────────────────────────────┐
│  Layer A: Agent SDK (like LangGraph)                            │
│  → MemoryAgent, MemoryGraph, built-in memory tools              │
├─────────────────────────────────────────────────────────────────┤
│  Layer B: Memory Engine (like Zep)                              │
│  → Retrieval, consolidation, reflection, temporal facts         │
├─────────────────────────────────────────────────────────────────┤
│  Layer C: vLLM Integration (like Morph, but for memory)         │
│  → Per-user memory prefix caching, memory-aware attention       │
└─────────────────────────────────────────────────────────────────┘
```

## Key Differentiators

1. **Memory-Native** - Memory is the foundation, not a plugin
2. **Decoder-Level Optimization** - Morph-style tricks for memory
3. **Model-Agnostic** - Works with Claude, GPT, Llama, etc.
4. **Production-Ready** - Multi-tenant, observable, secure

## Research Sources

Based on analysis of:

- **Agent Frameworks**: LangGraph, Claude Agent SDK, CrewAI
- **Memory Systems**: Letta/MemGPT, Zep, Generative Agents, Voyager
- **Inference Optimization**: vLLM, Morph, DistServe
- **Caching**: GPTCache, MeanCache, SCALM, LMCache
- **Memory-Augmented Transformers**: Memformer, TransformerFAM, GMU

## Quick Start (Proposed API)

```python
from memory_agents import MemoryAgent, MemoryProfile

agent = MemoryAgent(
    name="assistant",
    model="claude-sonnet-4-5-20250929",
    memory_profile=MemoryProfile(
        track_preferences=True,
        track_decisions=True,
    ),
)

# Memory is automatic - no wiring needed
response = await agent.run(
    user_id="user_123",
    input="What did we discuss last time?",
)
```

## Status

- [x] Research complete
- [x] Design documents drafted
- [ ] Phase 0: Foundation
- [ ] Phase 1: Memory Engine MVP
- [ ] Phase 2: Agent SDK
- [ ] Phase 3: Observability
- [ ] Phase 4: vLLM Integration
- [ ] Phase 5: Production Hardening
