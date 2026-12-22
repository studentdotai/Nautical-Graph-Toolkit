<!-- Agent-Skills-VN original work, 2026-11-28. Library behaviour checked against torch 2.9.1, transformers 4.57.3 and huggingface_hub 0.36.0. -->

# Model Artifact & Vector Store Safety

## Table of Contents

1. [Loading Model Weights Safely](#1-loading-model-weights-safely)
2. [Pinning and Verifying Hub Artifacts](#2-pinning-and-verifying-hub-artifacts)
3. [Access Control at Retrieval Time](#3-access-control-at-retrieval-time)
4. [Index Poisoning and Provenance](#4-index-poisoning-and-provenance)
5. [Sensitive Data in Embeddings, Indexes and Logs](#5-sensitive-data-in-embeddings-indexes-and-logs)
6. [Local Model and Vector Services](#6-local-model-and-vector-services)

---

## 1. Loading Model Weights Safely

Pickle-based checkpoint formats (`.bin`, `.pt`, `.pth`, `.ckpt`, `.pkl`, `joblib`) execute code when loaded.

| Library | Safe call | Unsafe call |
|---|---|---|
| `safetensors` | `safetensors.torch.load_file(path)` | — |
| PyTorch | `torch.load(path, weights_only=True)` | `torch.load(path, weights_only=False)`, or passing a custom `pickle_module` |
| `transformers` | `from_pretrained(repo, revision=SHA, use_safetensors=True)` | `trust_remote_code=True` on a repo you have not reviewed |
| `sentence-transformers`, other wrappers | Same rules: pinned `revision`, no `trust_remote_code`; check the installed signature | Loading unreviewed custom modules |
| scikit-learn / `joblib` | Retrain, or convert to ONNX / `skops` with an explicit trusted-types list | `joblib.load` on downloaded files |

- `torch.load` defaults to `weights_only=True` since PyTorch 2.6 (verified on 2.9.1), unless a custom `pickle_module` is passed. Pass it explicitly anyway, so the code stays safe on older versions and reviewers can see it.
- `trust_remote_code=True` runs Python from the model repository on your machine. Treat it like `pip install` from that repo: review the code at a pinned commit, or vendor it.

---

## 2. Pinning and Verifying Hub Artifacts

```python
from transformers import AutoModel, AutoTokenizer

REVISION = "<40-character commit sha>"      # not "main": a branch name can move under you
tok = AutoTokenizer.from_pretrained("org/embedding-model", revision=REVISION)
model = AutoModel.from_pretrained("org/embedding-model", revision=REVISION, use_safetensors=True)
```

- Pin to a commit hash, record it in config, and update it deliberately (like a lockfile).
- Pre-download models in a controlled step, then run ingestion and queries offline (`HF_HUB_OFFLINE=1`, or Docling's `artifacts_path`), so production never pulls new weights.
- Check the publisher and licence of each model, and prefer repos that publish `safetensors`.
- Record the SHA-256 of model files you vendor, and verify it at startup for high-assurance deployments.

---

## 3. Access Control at Retrieval Time

Similarity search ignores permissions. If the filter is not part of the query, any user can retrieve any chunk.

```python
# BAD: search everything, then filter in Python (top_k slots fill with forbidden chunks; easy to forget)
hits = store.search(query_vec, top_k=10)
hits = [h for h in hits if user.can_read(h.doc_id)]

# GOOD: the access filter is part of the vector query, built from server-side identity
hits = store.search(
    query_vec, top_k=min(requested_k, 20),
    filter={"tenant_id": user.tenant_id, "acl_group": {"$in": user.groups}},
)
```

- Store `tenant_id`, owner and access groups as metadata on every chunk at ingestion time.
- Build filters from the authenticated identity on the server. Never from request parameters the user controls.
- For strict isolation, use a separate collection, partition or database per tenant.
- When a document's permissions change or it is deleted, update or remove its chunks too. Keep a `doc_id → chunk_ids` map so this is possible.

---

## 4. Index Poisoning and Provenance

- Record for each chunk: source URI or path, content hash, who added it, when, and the parser version.
- Index only from approved sources. Review new source domains or folders before adding them.
- Make removal by source easy (`delete where source_id = ...`), so one bad source can be purged without re-indexing everything.
- Watch for anomalies: one document producing thousands of chunks, near-duplicate floods, or chunks that match many unrelated queries.

---

## 5. Sensitive Data in Embeddings, Indexes and Logs

- Embeddings can be partially inverted to recover text. Protect the vector store like the documents themselves.
- Scan documents for secrets (API keys, passwords, private keys) before indexing, and exclude or redact them.
- Do not log full prompts, retrieved chunks or model outputs by default. Log IDs, hashes and sizes; enable content logging only in debug runs and never in shared logs.
- Sending documents or chunks to a hosted LLM or embedding API means sharing them with that provider. Confirm that is allowed for the data, or use local models.

---

## 6. Local Model and Vector Services

| Service | Default exposure | Hardening |
|---|---|---|
| Ollama | `127.0.0.1:11434`, no authentication | Keep loopback. In Docker publish `127.0.0.1:11434:11434`, not `11434:11434`. Put an authenticating proxy in front for remote use. |
| Milvus standalone | Authorization off by default; default `root` account | Enable `common.security.authorizationEnabled`, change the root password, publish `19530` on loopback only. |
| Milvus Lite / file-based indexes | No network listener | Protect the index file with `0600` permissions. |

Defaults change between releases. Check what is actually listening with `ss -ltnp` (Linux) or `lsof -iTCP -sTCP:LISTEN` (macOS).
