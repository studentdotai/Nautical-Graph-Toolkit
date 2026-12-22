# NOTICE: secure-coding-python

This skill is Agent-Skills-VN work (2026-11-28) that adapts sections of two third-party sources. Each reference file has a header naming which of its sections are adapted.

## Sentry security-review (Apache-2.0)

- **Source**: [getsentry/skills](https://github.com/getsentry/skills), `skills/security-review/references/deserialization.md`, `references/file-security.md` and `languages/python.md`. Local copy dated 2026-11-02.
- **Copyright**: Copyright 2025 Functional Software, Inc. dba Sentry.
- **Licence**: Apache License 2.0; full text in [LICENSE](LICENSE).
- **Used in**: `references/dangerous-apis-and-deserialization.md` (sections 1, 2, 6) and `references/files-archives-xml-and-paths.md` (sections 1, 3, 5, 6, 7).
- **Changes made**:
  1. Kept only the Python material; dropped Java, .NET, PHP, Ruby and Node.js sections, and the Django, Flask and SQLAlchemy sections.
  2. Rewrote the path-containment helper. The original compared `str(target).startswith(str(base))`, which accepts sibling directories such as `/data/uploads2` for base `/data/uploads`. It now uses `Path.is_relative_to` after `resolve()`.
  3. Dropped the original's path-pattern blocklist (`..`, `%2e%2e`, …) in favour of containment after resolution.
  4. Rewrote ZIP extraction and bomb detection. The original trusted `ZipInfo.file_size` from the archive headers and read each member with an uncapped `read()`. The new version streams members, counts real bytes against per-member and total caps, caps member count, and refuses to overwrite files.
  5. Added `joblib`, `dill`, `yaml.unsafe_load`, `-- ` option termination, `timeout=` and `defusedxml` notes for standard-library XML parsers. Reworded and restructured throughout.

## K-Dense MarkItDown security reference (MIT)

- **Source**: K-Dense scientific agent skills, `skills/markitdown/references/security.md`.
- **Used in**: `references/parser-isolation-and-resource-limits.md` (section 1 and the checklists in sections 3 and 4), rewritten for converters in general. The Docling material in section 2 is our own and was checked against the docling 2.64.1 source.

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

## Original work

`SKILL.md`, `references/secrets-config-and-fail-open.md`, sections 3–5 of `references/dangerous-apis-and-deserialization.md`, sections 2 and 4 of `references/files-archives-xml-and-paths.md`, and sections 2, 5 and 6 of `references/parser-isolation-and-resource-limits.md` are Agent-Skills-VN's own work. Trail of Bits `sharp-edges` and `insecure-defaults` (CC BY-SA 4.0) were used only as review checklists; no text was copied.
