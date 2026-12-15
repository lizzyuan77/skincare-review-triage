# Latest final-version files

**Current presentation script:** `Group 9 presentation script.docx` is the separate Word script supplied by Liz. The Markdown transcript and embedded PPTX notes match this Word script. Ben presents slide 1 and hands over to Liz, who presents slides 2–5.

- `Sephora Review Triage - Group 9 (final version).pptx`: latest user-supplied slides, including the embedded speech.
- `Sephora Review Triage - Group 9 (final version).pdf`: matching PDF.
- `Sephora Review Triage - Group 9 - Speech.md`: verbatim extracted speaker notes.

These final-version files are uploaded unchanged. Pending checks: the PPTX has four content-type entries for missing slide-master files; slide 4's dictionary value is $418 / break-even $32, whereas its speech uses about $360. Resolve these before presenting. Earlier repaired and component decks remain below for reference.

---

# Presentation files

## Current presentation

**Group 9 Skincare Review Triage - Slides 1-5.pptx** is the complete deck. Its actual presentation order is research design (1), EDA (2), modelling (3), validation (4), decision analysis (5). Internal ZIP slide filenames are not the presentation order. The complete deck has been rebuilt to repair malformed chart XML and reconnect embedded workbooks. Original files remain in the local archive. Use the complete repaired deck for presenting; older component files may still trigger chart-import warnings in Keynote.

Current components: **Slide 1 Academic Research Design v5.pptx**, **Slide 2 Characteristics of Negative Reviews v3.0.pptx**, and **Slides 3-5 Modelling and Further Analysis.pptx**. Older teammate versions and speaking notes are retained for history.

## Reading the numbers

- Slide 2 uses development reviews only (19,773), hence 11.21% negative rather than the full-sample 10.7%.
- Slide 3 uses the group dictionary implementation: 25.6% recall on the holdout, rounded to 26%.
- Slides 4 and 5 include selected findings from Liz's personal analysis, shared in this deck. The personal scripts, report, and detailed outputs remain local and are not part of the group pipeline.
- The personal dictionary uses a different tie-breaking implementation and reaches 26.8% recall / 23.4% precision. Its value ($418) and bootstrap interval (21–33%) refer to that implementation. Do not combine it with the group dictionary's 25.6% as if identical.
- Slide 4 product signal and learning curve are exploratory extensions on an already-examined holdout. Product calibration improves about 45%; recall does not improve.
- Slide 5 value is a scenario calculation using assumed effective benefit V, not observed profit. The 15.4% threshold follows the stated payoff formula and depends on usable probabilities. It does not guarantee realized profits or establish a causal retention effect.
- Reaction associations are descriptive. A non-significant difference does not establish equivalence between categories.

See `docs/alignment_review.md` for the full alignment check.
