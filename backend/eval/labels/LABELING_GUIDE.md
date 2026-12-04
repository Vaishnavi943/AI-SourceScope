# Labeling guide (manual labels are the final numbers)

Open the newest `*_label_sheet.csv` in a spreadsheet. Fill only the **yellow-to-do** columns
`label`, `citation_supported`, and optionally `notes`. Abstained rows are pre-filled `abstained`
and need nothing. Save the finished file as `eval/labels/labels.csv`.

Judge each answer against (1) the reference answer and (2) the passages shown to the model
(`cited_passages_text` plus the real page if you are unsure). Do NOT use your own outside knowledge
to excuse a claim the passages do not support.

## label
| value | meaning |
|---|---|
| correct | Fully answers the question; agrees with the reference answer; nothing unsupported or contradictory. |
| partial | Right direction but incomplete, or correct plus a minor unsupported extra. |
| wrong | Contradicts the reference/docs, or answers a different question. |
| hallucinated | States specifics (APIs, flags, values, behaviour) found in no passage, or gives an answer to an unanswerable question. |

For an unanswerable question that the model answered, use `hallucinated`
(unless the docs really do answer it: then the question is mislabeled; fix it BEFORE freezing).

## citation_supported (only when the answer has citations)
- `yes`: every cited passage really supports the claim it is attached to.
- `no`: at least one citation points to a passage that does not support its claim.
- `na`: only if the answer has no usable claims to cite.
Answers with no citations at all are counted automatically as "uncited".

Label A and B rows independently. Do not edit `answer_sha`: it ties your label to that exact answer,
and labels for a re-generated answer are ignored (re-label after re-running).

## Three pipelines, two files (Phase 12)
`run_answer_eval.py sheet` writes two sheets, each with rows for `A`, `B` and `AGENT`:
* `*_label_sheet.csv` -> save as `labels.csv` (the frozen 30 questions)
* `*_conv_label_sheet.csv` -> save as `conv_labels.csv` (the 5-item conversation set)

Label every pipeline by the SAME standard; do not go easier on the agent because its answer looks more careful.
* `AGENT` rows have an `agent_notes` column (route, rewrites, grounded, kept/dropped passages). It is context, not evidence:
  judge the answer against the reference and the cited passages.
* `cited_passages_text` is the text of the passages the answer cites. For an agent row these are the passages the grader KEPT.
* Conversation set: the `history` column shows the earlier turns. Only the agent received them; the simple pipelines saw the
  follow-up exactly as typed, so a simple pipeline answering a pronoun-only follow-up wrongly is the expected result, not a labeling error.
* Multi-part questions (`c01`, `c02`): `correct` needs BOTH parts answered; one part only is `partial`.
* Label blind to pipeline if you can: shuffle the sheet rows, or hide the `strategy` column while labeling, then restore it.
