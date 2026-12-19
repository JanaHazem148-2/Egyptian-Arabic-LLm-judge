# Annotation guidelines (draft: role A edits, then freezes by Day 10)

You rate how good a response is for the prompt it answers. Each item is shown as a prompt and a response, in either
Modern Standard Arabic (MSA) or Egyptian Arabic. Rate **quality**, not dialect: an Egyptian response is not worse
because it is Egyptian, and an MSA response is not better because it is formal.

## Scale (1-5)

| Score | Meaning | الدرجة |
|---|---|---|
| 1 | Very poor: wrong, irrelevant, or hard to understand | ضعيفة جدًا |
| 2 | Poor: mostly wrong or off-topic, or has serious language problems | ضعيفة |
| 3 | Acceptable: partly correct and useful, with clear flaws | مقبولة |
| 4 | Good: correct and useful, small flaws | جيدة |
| 5 | Excellent: correct, relevant, clear and natural | ممتازة |

## What to check, in this order

1. Does it answer the prompt, and is it correct?
2. Is it clear and well organised?
3. Is the language natural for its variety (no word-for-word translation feel, no mixing that confuses)?

## Rules

- Do not reward length. A short correct answer can be a 5.
- Rate each item on its own. Do not compare it with other items.
- If you do not understand a word, check it. If you still cannot tell, give your best rating and tick "unsure".
- Do not talk to other annotators about ratings until everyone has finished.
- Use the whole scale. If you give almost everything 4, tell the team.

## Process

1. Pilot: every annotator rates the same 20 items. Compare, discuss disagreements, and fix this document.
2. Full round: each item gets at least 2 ratings (3 if time allows). Make sure the MSA and Egyptian versions of the
   same content are not shown one after the other, and that item order is shuffled per annotator.
3. Agreement: run `scripts/merge_annotations.py`; report mean quadratic weighted kappa and Spearman in the paper.
4. Disagreement rule (write the final rule here): the label is the mean of the annotators' scores. Items where two
   annotators differ by 2 or more points are re-checked by a third.

## Record here

- Who reviewed the Egyptian text for naturalness (anonymous id): TODO
- Annotator background (anonymous): TODO
- Pay or credit and consent: TODO
