# Mentor demo

Allow 10–15 minutes. Plan for one live chat submission, which may involve multiple provider calls, and use existing document permissions and saved results for the rest. Open the Mock KB frontend at `http://localhost:5173` for standard Compose or use the prepared demo origin. Use the seeded synthetic accounts `hr-viewer`, `eng-viewer-seed`, and `seed-admin`. Obtain their fixture password from the operator. Use separate browser profiles for different users or sign out between them.

Before the session, use the [operations checks](operations.md#startup-and-readiness) to confirm Mock KB health, RAG index readiness, and ingestion catch-up. Have the seeded benefits page and PDF, a saved synthetic conversation if available, and the [evaluation results and saved report references](evaluation-results.md) ready. Keep a labeled capture of a successful synthetic QA turn if one already exists. For the administrator step, have an authorized operator ready to supply fresh internal assertions for the two demo actors.

| Time | Show | Procedure |
| --- | --- | --- |
| 0–2 min | Log in and ask a Persian question | Sign into Mock KB as `hr-viewer`. Open the AI chat sidebar and ask “مبلغ کمک‌آموزشی و مهلت ثبت درخواست آن چیست؟” (FA-008). The fixture's target facts are three million rials and the 12th day of each month. |
| 2–5 min | Verify the claims against their sources | Match the inline evidence markers to the citation list. Open the cited benefits Markdown page (مزایای فرضی و مدارک پشتیبان) and compare the amount. Use the PDF citation's download button for `مزایای-آزمایشی.pdf` and check the cited page for the deadline. If the answer lacks either citation, open the seeded benefits page and its attachment directly to show the expected evidence, and describe what the answer omitted. |
| 5–8 min | Show restricted access | In the Engineering viewer session, show that the HR space is absent. Request the same synthetic benefits page or attachment URL while authenticated as `eng-viewer-seed` and show the denial. |
| 8–12 min | Show admin-only history | Use the internal RAG API procedure below with `seed-admin` and `eng-viewer-seed`. Open the HR demo conversation or a previously prepared synthetic one. Show the difference between the metadata list and the permission-checked history. |
| 12–15 min | Present saved results and limitations | Use the saved reports to show full sparse Recall@5 of 79.2%, then the five-case dense and hybrid results of 100% Recall@5 and 0.90 MRR@5 each. Call out the 16.7% English sparse score, the limited sample, and the inconclusive QA evaluation. Discuss human review, provider availability, and the synthetic-data boundary. |

## Administrator history from a trusted terminal

Use fresh short-lived assertions from the approved test identity flow. Supply them as `RAG_ADMIN_ASSERTION` and `RAG_VIEWER_ASSERTION` in a private shell. Avoid displaying bearer values or enabling request tracing. The Mock KB browser chat exposes owner history. The administrative list and cross-user history are on the internal RAG API.

```bash
printf 'Authorization: Bearer %s\n' "$RAG_ADMIN_ASSERTION" |
  curl -sS -H @- http://127.0.0.1:8001/api/v1/admin/conversations

# Set RAG_DEMO_CONVERSATION_ID to the intended synthetic conversation ID.
printf 'Authorization: Bearer %s\n' "$RAG_ADMIN_ASSERTION" |
  curl -sS -H @- "http://127.0.0.1:8001/api/v1/admin/conversations/${RAG_DEMO_CONVERSATION_ID}/messages"

printf 'Authorization: Bearer %s\n' "$RAG_VIEWER_ASSERTION" |
  curl -sS -o /dev/null -w '%{http_code}\n' -H @- \
    http://127.0.0.1:8001/api/v1/admin/conversations
```

Expect a successful admin list and a 403 for the authenticated viewer. The admin history shows an answer only while its evidence is current and the administrator can still access it. Withheld turns show the stored question and an unavailable response. Refresh an assertion if it expires between calls. Use only synthetic conversations in the visible demo environment.

## If the provider is unavailable

After a temporary failure, continue with the seeded Markdown page and authorized PDF directly, then show the Engineering denial and a pre-existing synthetic history if available. Use a labeled rehearsal capture for citations if available. Otherwise, describe the expected behavior and report that the live QA check could not complete. Present the saved retrieval results and the recorded QA failure without retrying live QA.

## Optional live QA

If quota and time permit after the main demo, repeat the benefits question as `eng-viewer-seed` and check that HR sources are absent. To demonstrate abstention, ask “بودجهٔ مصوب و تاریخ نهایی تحویل آلفا چیست؟” (FA-005) as `project-viewer`. Accept abstention or a cited explanation that both facts are undetermined. If the model supplies unsupported specifics, record that as a quality issue.
