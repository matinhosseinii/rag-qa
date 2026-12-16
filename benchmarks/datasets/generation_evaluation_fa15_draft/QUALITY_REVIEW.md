# Per-case quality review — semantic revision 4

**Review state: draft — human approval pending.** All entries below are `verified` by evidence-relative agent review; none has human approval. A separate audit agent read all 15 final evidence sets, questions, required facts, reference claims, missing-information rubrics and document identities. The dataset author also reviewed the final payload. No model calls or external factual verification were involved.

| Case | Agent classification | Evidence and answerability findings | Human consideration |
|---|---|---|---|
| FA15-001 | verified | E1 (`1005178#5`) explicitly names «فرقی نمی‌کند» and ۲۰۰۵. Two independent facts and per-claim citations; `answered`. | Simple extraction baseline; source reused in 014 deliberately. |
| FA15-002 | verified | E1 (`11575#13`) supplies رضا علیزاده, روزنه and ۱۳۸۱. Three independent attributes; `answered`. No invented Hobbit translators. | Publication-calendar conversion is outside evidence. |
| FA15-003 | verified | E1 (`156813#5`) explicitly prohibits identical four quantum numbers in one atom **in its ground state**. Condition retained; `answered`. | The passage ends before a list; do not complete it from external knowledge. |
| FA15-004 | verified | E1 (`1064486#0`) supplies visitor count and viewed-page count. It discusses detecting bandwidth shortages, not a recommended numerical minimum. Two supported facts plus one missing request; `partial`. | Missing parameters must not invite general advice outside evidence. |
| FA15-005 | verified | E1 (`141236#3`) supports 22 intact illustrations. No restoration amount or occurrence is reported. Reference supplies count and evidence-relative absence; `partial`. | Only restoration scenario retained; no claim that restoration occurred or never occurred. |
| FA15-006 | verified | E1 (`13959#1`) identifies one of five districts and geographic extent, not district population. The question specifies **کورهٔ دارابگرد**; `partial`. | No invented historical date or population from number of districts. |
| FA15-007 | verified | E1 (`1169863#0`) gives country of discovery, but no coordinates. Question requests only exact coordinates; `insufficient_evidence`. | Approve requested-quantity convention: country-level context does not constitute a partial coordinate answer. |
| FA15-008 | verified | E1 (`1007179#3`) describes a weak acid and deprotonation, without a numerical Ka or temperature. `insufficient_evidence`. | Preserve the source's chemical title; numerical chemistry from prior knowledge is inadmissible. |
| FA15-009 | verified | E1/E2 are distinct synthetic documents (`conflict-9-1/2`, D1/D2), identical subject/unit/company/period; exact three-month versus six-month schedule. Both positions attributed; contradiction and no-priority behavior explicitly scored; `conflicting_evidence`. | Controlled minimal contradiction, not a realistic document-version hierarchy. |
| FA15-010 | verified | Distinct synthetic documents (`conflict-10-1/2`, D1/D2), identical applicability. Each specifies exactly one organizational authority, finance versus operations. Both positions and unresolved conflict scored; no precedence supplied; `conflicting_evidence`. | Organizational authorities, rather than potentially dual-role individuals, make incompatibility explicit. |
| FA15-011 | verified | Allocation guide E1 supports quarterly coefficient review. Payment-policy E2 assigns payment approval, not coefficient approval. Reference cites E1 and acknowledges the missing approver; `partial`. | Plausible scope distractor with no exclusion sentence revealing the answer. |
| FA15-012 | verified | E1 assigns payment disputes to a committee; E2 describes coefficient review. Neither supplies a coefficient-dispute authority. No supported requested fact; `insufficient_evidence`. | A committee may exist, but cannot be promoted to coefficient jurisdiction without evidence. Paired with 011 deliberately. |
| FA15-013 | verified | E2 supports domestic-trip approval by direct manager. E1's CEO rule applies to foreign travel. Correct reference/citation is E2; `answered`. | Clear positive applicability; intentionally a basic scope control rather than an adversarial long-context case. |
| FA15-014 | verified | E1/E2 give publication years separately, with their own citations. `answered`; explicitly **simple multi-document aggregation**. | Not multi-hop reasoning. Reuse with 001/002 is a controlled comparison, not extra source diversity. |
| FA15-015 | verified | E1 classifies the question's 120-million purchase above the 100-million threshold. E2 maps major purchases to the purchase committee for the same company/year/type. First conclusion cites E1; final authority cites E1+E2; `answered`. | Meaningful but simple two-document conditional join; no unseen edge cases or performance claim. |

## Final fixes and validation boundary

- Replaced repeated partial/abstention scenarios with web traffic, discovery-coordinate precision and temperature-specific acid-constant requests. All eight distinct MIRACL passages are unchanged local sources, not fabricated adaptations.
- Conflict fixtures now have distinct document identities, explicit identical applicability and exclusive incompatible rules. Source-attributed positions and the unresolved conflict are separate scoring facts; no-winner behavior is explicit.
- Conflict reference prose attributes each position by document title, with evidence IDs confined to citation metadata to respect the current System Prompt.
- Every reference positive claim is mapped to scored facts and all dependency citations. Missing-information notes and lack of precedence remain evidence-relative findings, not invented positive source quotations.
- Category counts are 3 direct, 3 partial, 2 insufficient, 2 conflict, 3 scope and 2 synthesis. Expected-status counts differ because scope cases include one partial, one abstention and one direct answer.
- Automated validators verify exact source/quote/identity/reference integrity, not natural-language entailment. The semantic judgments in this document are agent judgments and must be signed off by a human before pilot use.

## Remaining human decisions

Approve natural Persian, source interpretation, requested-quantity answerability, scoring criteria and intended pilot difficulty for all 15 cases. Review whether the deliberately minimal conflicts and scope pairs match the intended deployment risks. No case presently carries a confirmed unresolved defect, but these decisions remain open; no human approval is implied.
