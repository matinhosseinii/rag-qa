# Lightweight Persian MIRACL subset

100 unchanged queries and exactly 1,000 unchanged passages derived from the
preserved `miracl_fa_100_5000` subset. All original positive passages and their
judgments are retained. Judged negatives fill the remaining budget after reserving
100 lexical hard candidates and 100 article-diverse background passages.

Seed: `20261215`. Parent identity, retained-file checksums, selection counts and
omitted negative judgment count are in `manifest.json`. Unjudged pairs remain
unjudged; lexical hard candidates may actually be relevant.

**Reduced-corpus experimental scores, not official MIRACL scores.** Scores are
not directly comparable to the 5,000-passage subset or full-corpus MIRACL.

See [exact validation and isolated execution commands](../../miracl_fa/README.md#lightweight-100-query--1000-passage-benchmark).
