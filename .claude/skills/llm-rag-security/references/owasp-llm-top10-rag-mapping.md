<!-- Adapted by Agent-Skills-VN, 2026-11-28. The one-line principles marked (AO) adapt the "AI / LLM features" section of addyosmani agent-skills `security-and-hardening` (MIT, Copyright (c) 2025 Addy Osmani); see ../NOTICE.md. The RAG-specific columns are Agent-Skills-VN's own work. -->

# OWASP Top 10 for LLM Applications (2025) Mapped to RAG Pipelines

Use the official list at <https://genai.owasp.org/llm-top-10/> as the source of truth. Entry names and numbers below were checked in November 2026; confirm them before citing in a report.

## Table of Contents

1. [Where Each Risk Lives in a RAG Pipeline](#1-where-each-risk-lives-in-a-rag-pipeline)
2. [Risk-by-Risk Controls](#2-risk-by-risk-controls)
3. [Review Questions per Pipeline Stage](#3-review-questions-per-pipeline-stage)

---

## 1. Where Each Risk Lives in a RAG Pipeline

```text
source docs ─► parser ─► chunker ─► embedder ─► vector store ─► retriever ─► prompt ─► model ─► output ─► tools / UI
   LLM04        (see secure-coding-python)        LLM03,04      LLM08         LLM08     LLM01,07  LLM10    LLM05,09  LLM06
```

---

## 2. Risk-by-Risk Controls

| ID | Risk | In a RAG pipeline it looks like | Controls |
|---|---|---|---|
| **LLM01** | Prompt Injection | A retrieved chunk tells the model to change its task, reveal data or call a tool (indirect injection). | (AO) The system prompt is not a security boundary; enforce permissions in code. Mark retrieved text as untrusted data; grant no tool or permission because a document asked for it. |
| **LLM02** | Sensitive Information Disclosure | Answers quote another user's documents, secrets embedded in docs, or personal data. | (AO) Keep secrets and other tenants' data out of the context window. Filter retrieval by access rights; scrub secrets before indexing. |
| **LLM03** | Supply Chain | A model, adapter, embedding model or dataset from a hub runs code on load or was tampered with. | Load weights only (`safetensors`), pin revisions by commit hash, no `trust_remote_code`, verify hashes. |
| **LLM04** | Data and Model Poisoning | Planted documents bias answers or carry injected instructions into the index. | Track document provenance; only index from approved sources; review new sources; allow removal by source. |
| **LLM05** | Improper Output Handling | Model output reaches `eval`, SQL, a shell, a file path or HTML. | (AO) Model output is untrusted input: parse defensively, validate against a schema, then encode for the sink. |
| **LLM06** | Excessive Agency | The agent can delete, send or write with broad permissions and acts on injected text. | (AO) Scope tool permissions, validate every tool argument, confirm destructive actions. |
| **LLM07** | System Prompt Leakage | Users extract the system prompt, which holds secrets or internal rules. | (AO) Keep the full system prompt free of secrets; assume it will be read. |
| **LLM08** | Vector and Embedding Weaknesses | Cross-tenant retrieval, unfiltered similarity search, embedding inversion, poisoned vectors. | (AO) Partition embeddings per tenant and validate documents before indexing. Apply access filters inside the vector query, not after. |
| **LLM09** | Misinformation | Confident answers not supported by retrieved sources. | Require citations to chunk IDs; show sources; refuse when retrieval returns nothing relevant. |
| **LLM10** | Unbounded Consumption | Huge documents, prompt floods or agent loops exhaust CPU, GPU, memory or API budget. | (AO) Cap tokens, request rate and recursion depth. Cap ingestion size, chunk count and query rate. |

---

## 3. Review Questions per Pipeline Stage

| Stage | Questions |
|---|---|
| **Ingestion** | Who may add documents? Are file, size and page limits enforced (`secure-coding-python`)? Is each chunk tagged with source, owner and access level? |
| **Embedding & storage** | Are model files loaded weights-only from pinned revisions? Does the vector store require authentication and listen only where it must? |
| **Retrieval** | Is the access filter part of the vector query? Can a query parameter widen the filter? Is `top_k` capped? |
| **Prompt assembly** | Is retrieved text clearly delimited as data? Are secrets, other users' data and internal-only rules excluded? |
| **Generation & output** | Is output validated before any tool call, file write, SQL or HTML render? Are citations required and checked? |
| **Tools / agents** | Is each tool least-privilege? Are arguments validated against an allowlist? Are destructive actions confirmed by a human? |
| **Operations** | Are prompts and outputs logged without secrets or personal data? Are rate, token and cost limits enforced? |
