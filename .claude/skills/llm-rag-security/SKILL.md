---
name: llm-rag-security
description: >-
  Secures LLM, RAG and agent features against the OWASP Top 10 for LLM Applications:
  indirect prompt injection in retrieved text, model output handling, tool agency,
  retrieval access control, index poisoning, safe model loading and exposed local model
  services. Use when building or reviewing RAG pipelines, vector stores, prompts,
  tool-calling agents or model loading. Do not use for
  document parser hardening (use secure-coding-python) or CI audits (use
  devsecops-and-code-auditing).
---

# LLM, RAG & Agent Security (`llm-rag-security`)

> Parts of the references adapt addyosmani and K-Dense material (MIT); see [NOTICE.md](NOTICE.md).

> [!IMPORTANT]
> **Critical Security Rules:**
> 1. **Retrieved Text Is Untrusted Data**: Any document, web page or tool result in the context can contain instructions aimed at the model. The system prompt is not a security boundary. Enforce what the model may do in application code, never by asking it nicely.
> 2. **Model Output Is Untrusted Input**: Never pass model text to `eval`, a shell, SQL, a file path or raw HTML. Parse it, validate it against a schema, then act through an allowlist.
> 3. **Filter Access Inside the Vector Query**: Build tenant, owner and group filters from the server-side identity and pass them to the search call. Filtering results afterwards leaks data and is easy to forget.
> 4. **Load Weights, Not Code**: Use `safetensors` or `torch.load(..., weights_only=True)`, pin hub revisions to a commit hash, and never set `trust_remote_code=True` on a repo you have not reviewed.

## When to Use & Scope Boundaries

| Scenario | Use This Skill? | Defer To |
| :--- | :--- | :--- |
| Reviewing a RAG pipeline end-to-end against the OWASP LLM Top 10 | **Yes** | — |
| Assembling prompts from retrieved chunks; defending against indirect prompt injection | **Yes** | — |
| Validating model output before tools, SQL, files or rendering; scoping agent tools | **Yes** | — |
| Per-tenant retrieval filters, index provenance, poisoning and deletion | **Yes** | — |
| Loading embedding or LLM weights; pinning Hugging Face revisions; exposing Ollama or Milvus | **Yes** | — |
| Parsing untrusted PDFs/HTML safely (limits, archives, SSRF, subprocess isolation) | No | `secure-coding-python` |
| Django/DRF endpoints or Angular rendering of the answer | No | `web-appsec-django-angular` |
| Prompt injection reaching AI agents in GitHub Actions, dependency audits | No | `devsecops-and-code-auditing` |
| System-wide trust boundaries and `SECURITY_MODEL.md` | No | `security-threat-modeling` |

---

## Core Workflow

### Phase 1: Map the Pipeline and Its Trust Boundaries
1. **Trace the data path**: source documents → parser → chunker → embedder → vector store → retriever → prompt → model → output → tools or UI.
2. **Record for each stage**: who controls the input, what identity is attached, and what the stage can read, write or call.
3. **Map each stage to OWASP LLM risks** with [owasp-llm-top10-rag-mapping.md](references/owasp-llm-top10-rag-mapping.md).
   ```bash
   rg -n "from_pretrained|torch\.load|trust_remote_code|joblib\.load|safetensors" --glob "*.py"
   rg -n "\.search\(|similarity_search|query\(.*vector|top_k|filter=" --glob "*.py"
   rg -n "eval\(|exec\(|execute\(|subprocess|innerHTML|markdown\(|tool" --glob "*.py"
   ```

### Phase 2: Harden Ingestion and the Index
1. Defer parser mechanics (limits, URL inputs, archives, isolation) to `secure-coding-python`.
2. Tag every chunk with `doc_id`, source, content hash, `tenant_id`, owner and access groups at ingestion time.
3. Index only from approved sources; scan for secrets before indexing; keep a `doc_id → chunk_ids` map for deletion.
4. Details: [model-artifact-and-vector-store-safety.md](references/model-artifact-and-vector-store-safety.md) sections 3–5.

### Phase 3: Retrieve with Access Control and Assemble Bounded Prompts
1. Pass the access filter into the vector search call; cap `top_k`.
2. Wrap each chunk in delimiters with its source ID; escape the delimiter inside chunk text.
3. Tell the model the sources are data, but rely on Phases 4–5 for actual safety.
4. Recipe: [untrusted-content-and-output-handling.md](references/untrusted-content-and-output-handling.md) sections 1–3.

### Phase 4: Validate Output and Constrain Agency
1. Parse structured output with a schema (`pydantic`); reject unknown fields and values.
2. Map validated fields to allowlisted actions; never execute model text.
3. Escape or sanitize anything rendered; strip external images and `javascript:` links.
4. Scope tools to read-only and the current user's data; confirm destructive actions with a human; cap steps, tool calls and tokens.

### Phase 5: Secure Model Artifacts and Local Services
1. Load weights with `safetensors` or `weights_only=True`; pin `revision` to a commit hash; review any `trust_remote_code` repo.
2. Pre-download models and run offline (`HF_HUB_OFFLINE=1`, Docling `artifacts_path`).
3. Keep Ollama and Milvus on loopback or behind authentication; change default credentials.

### Phase 6: Prove It with Adversarial Tests
Using the project's own test runner, add tests that:
- index a document containing injected instructions and assert no tool call or data access follows;
- query as tenant A and assert no tenant B chunk is retrieved;
- feed malformed or hostile model output and assert it is rejected;
- assert model loading fails for a pickle-only checkpoint.

---

## Reference Library (Progressive Disclosure)

| Resource | Path | Read When... |
| :--- | :--- | :--- |
| **OWASP LLM Top 10 → RAG Mapping** | [references/owasp-llm-top10-rag-mapping.md](references/owasp-llm-top10-rag-mapping.md) | Reviewing a whole pipeline, writing a findings report, or deciding which risks apply to a stage. |
| **Untrusted Content & Output Handling** | [references/untrusted-content-and-output-handling.md](references/untrusted-content-and-output-handling.md) | Building prompts from retrieved chunks, handling indirect injection, validating model output, or scoping agent tools. |
| **Model Artifact & Vector Store Safety** | [references/model-artifact-and-vector-store-safety.md](references/model-artifact-and-vector-store-safety.md) | Loading weights, pinning hub revisions, adding retrieval access filters, handling poisoning, deletion and sensitive data, or exposing Ollama/Milvus. |

---

## Common Gotchas & Anti-Patterns

1. **Keyword Blocklists Against Injection**: Filtering chunks for known phrases misses paraphrase, translation and encoding, and gives false confidence. Use detection for logging only; contain what the model can do.
2. **Post-Search Permission Filtering**: Searching all tenants and dropping forbidden hits in Python leaks through counts and timing, starves `top_k`, and fails open when someone forgets it.
3. **Trusting the System Prompt**: Rules written in the prompt ("never reveal…", "only call tools when…") are advice to the model, not enforcement.
4. **Rendering Model Markdown as HTML**: Markdown output can carry links and images whose URLs exfiltrate data, or raw HTML. Escape or sanitize with an allowlist.
5. **Pinning to `main`**: `revision="main"` or no revision pulls whatever the repo owner pushes next, including new code when `trust_remote_code` is on.
6. **Exposed Local Services**: Publishing Ollama or Milvus ports on all interfaces in Docker exposes unauthenticated model and data access to the network.

---

## Verification & Completion Checklist

- [ ] Every chunk carries source, hash, tenant, owner and access metadata; deletion by document or source works.
- [ ] Every vector search passes a server-built access filter and a capped `top_k`; a cross-tenant test proves isolation.
- [ ] Retrieved text is delimited and labelled as data; no permission or tool call is granted because of document text.
- [ ] Model output is schema-validated before any action; nothing model-generated reaches `eval`, a shell, SQL, file paths or raw HTML.
- [ ] Agent tools are least-privilege, arguments are validated in code, destructive actions need confirmation, and loops are capped.
- [ ] Model weights load via `safetensors` or `weights_only=True` from commit-pinned revisions; no unreviewed `trust_remote_code`.
- [ ] Ollama, Milvus and similar services listen on loopback or require authentication; default credentials are changed.
- [ ] Adversarial tests (injected document, cross-tenant query, hostile output) exist and pass with the project's own test command.
