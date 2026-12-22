# NOTICE: llm-rag-security

This skill is Agent-Skills-VN work (2026-11-28) that adapts short passages from two MIT-licensed sources. Each reference file has a header naming which of its sections are adapted.

## addyosmani agent-skills (MIT)

- **Source**: `agent-skills-addyosmani`, `skills/security-and-hardening/SKILL.md` ("AI / LLM features") and `skills/security-and-hardening/references/hardening-patterns.md` ("LLM Output Handling"). Local copy dated 2026-11-02.
- **Used in**: `references/owasp-llm-top10-rag-mapping.md` (principles marked "(AO)") and `references/untrusted-content-and-output-handling.md` section 4 (output-handling pattern, translated from TypeScript to Python).

```text
MIT License

Copyright (c) 2025 Addy Osmani

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## K-Dense MarkItDown security reference (MIT)

- **Source**: K-Dense scientific agent skills, `skills/markitdown/references/security.md` ("Prompt Injection in Converted Content"). Local copy dated 2026-11-02.
- **Used in**: `references/untrusted-content-and-output-handling.md` section 1 (handling list).

```text
MIT License

Copyright (c) 2025 K-Dense Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Not used

Sentry's `security-review/references/modern-threats.md` LLM section was reviewed but not copied: its keyword-blocklist approach to prompt injection is listed in `SKILL.md` as an anti-pattern.

## Original work

`SKILL.md`, `references/model-artifact-and-vector-store-safety.md`, sections 2, 3 and 5 of `references/untrusted-content-and-output-handling.md`, and the RAG-specific columns and tables of `references/owasp-llm-top10-rag-mapping.md` are Agent-Skills-VN's own work. OWASP risk names follow the OWASP Top 10 for LLM Applications 2025 (genai.owasp.org).
