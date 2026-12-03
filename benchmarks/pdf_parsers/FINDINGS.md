# Findings from the five Persian PDF fixtures

This review covers the five existing one-page digital PDF fixtures and the saved
outputs from Docling 2.156.0 and PyMuPDF 1.28.2. The PDFs were also rendered for
human comparison. Counts below are diagnostic evidence, not automatic quality
scores.

## Docling structure and export

| Fixture | Docling internal blocks | Exported paragraphs | PyMuPDF blocks | Export dropped an internal boundary? |
|---|---:|---:|---:|---:|
| `071e5ab1…` | 4 | 4 | 4 | No |
| `ab0f3c52…` | 1 | 1 | 4 | No |
| `c565b7fd…` | 4 | 4 | 4 | No |
| `d9ebb836…` | 1 | 1 | 4 | No |
| `f66d4c1b…` | 1 | 1 | 4 | No |

For every fixture, joining the saved Docling blocks with blank lines exactly
reproduces Docling's exported Markdown. Paragraph boundaries are therefore not
being discarded by `export_to_markdown()`. They are already absent from
Docling's internal document for three of five PDFs. In the other two PDFs,
export preserves the four internal boundaries.

All Docling blocks and all PyMuPDF blocks have page 1 provenance. These fixtures
cannot test multi-page citation provenance.

## Combining characters and identifiers

Four fixtures contain words whose PDF text layer exposes U+0654 COMBINING
ARABIC HAMZA ABOVE. Docling emits seven suspicious instances across those four
files. They are detached at the start of text or after whitespace/punctuation,
and nearby word fragments are moved. Examples include `ٔه آلفا ... پروژ` and
`... سپهر-۱۷. ٔه بست شناس`. This is not a display-only issue: the code-point
sequence and word-fragment order are changed.

PyMuPDF retains the same seven marks in the glyph stream, normally after a
letter that is not a normal carrier for U+0654, such as `شناسٔه`. It also emits
Arabic presentation-form code points. Its output is imperfect, but it retains
the four separate text regions in all five documents and does not exhibit
Docling's cross-fragment relocation.

Human comparison of the rendered identifier lines found:

| Fixture | Rendered identifier | Docling observation | PyMuPDF observation after diagnostic NFKC |
|---|---|---|---|
| `ab0f3c52…` | `سپهر-۱۷` | Suffix order is readable, but surrounding word fragments move | Appears as `۷۱-… سپهر` |
| `c565b7fd…` | `نارنج-۵۵` | Suffix order is readable, but the phrase and combining mark move | Appears as `۵۵-… نارنج` |
| `d9ebb836…` | `همکار-۶۳` | Suffix order is readable, but `شناسه` is split and moved | Appears as `۳۶-… همکار` |
| `f66d4c1b…` | `آبی-۸۸` | Suffix order is readable, but `شناسه` is split and moved | Appears as `۸۸-… آبی` |

Neither parser emits a ZWNJ in these five outputs. A rendered PDF is not enough
to establish every semantic ZWNJ location, so this is recorded as an absence,
not silently repaired or scored as a known error. Canonical source text is
needed for a definitive ZWNJ comparison.

## NFKC and PyMuPDF API comparison

Applying Unicode NFKC to a separate copy of PyMuPDF output removes the Arabic
presentation forms. It does not perform Unicode bidirectional reordering. The
leading sentence punctuation and reversed numeric suffixes remain, for example
`.۷۱-… سپهر` rather than `سپهر-۱۷.`. NFKC is therefore useful as a diagnostic
compatibility-normalized view, not a solution to RTL/LTR order.

The following PyMuPDF APIs were compared with both sorting modes where
available: `text`, `blocks`, `dict`, `rawdict`, and `words`.

- `dict(sort=False)`, the current benchmark implementation, preserves the four
  visual regions for all five fixtures.
- `blocks(sort=False)` and `blocks(sort=True)` have the same text sequence as
  the current implementation for these single-line blocks.
- `rawdict(sort=False)` exposes character coordinates but the same code-point
  sequence; it does not provide a better logical-order string.
- `text(sort=False)` keeps the same line-level glyph order but drops the blank
  block separators.
- `words` introduces spacing around separately encoded glyphs and does not fix
  the identifier order.
- `sort=True` text/word output reorders Persian words by coordinates and is
  materially worse in these fixtures. Reported span bidi levels are all zero,
  so they do not supply a usable logical-order reconstruction here.

The diagnostic command saves every variant and NFKC output separately. It never
overwrites `extracted.txt`:

```bash
python -m benchmarks.pdf_parsers.diagnostics \
  --results-dir benchmarks/results \
  --fixtures-dir benchmarks/fixtures \
  --output-dir benchmarks/results/diagnostics
```

## Recommendation

Use PyMuPDF `dict(sort=False)` as the primary candidate from these two parsers.
It preserves region boundaries and the underlying glyph evidence more
consistently across all five files; Docling materially relocates word fragments
in four files and collapses structure in three. Keep raw PyMuPDF extraction as
the evidence-bearing output. If NFKC is later adopted, store it as an explicit
derived representation and do not claim that it fixes reading order.

This recommendation is limited, not a claim that the parser is production-ready.
The current fixture set has no tables, no mixed Persian/English example, no
multi-column page, and no multi-page citation case. PyMuPDF still needs an
evidence-preserving, tested answer for punctuation and mixed Persian/numeric
logical order before its text can safely drive RAG indexing. No heuristic RTL
rewrite is recommended from these results.
