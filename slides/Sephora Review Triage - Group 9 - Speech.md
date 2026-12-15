# Group 9 presentation script

Ben presents slide 1. Liz presents slides 2-5. This transcript matches the current Word script and embedded notes.

## Slide 1

Ben: Hi everyone, we're Group 9. Here's our question. Sephora's care team can only reply to about one review in ten, so which ones should they answer first?

About 11% of reviews are one or two stars, and research suggests bad reviews can hurt sales more than good ones help. So we want those replies going to the unhappy customers.

We used Sephora reviews of Clinique products: about 24,000 reviews across 64 products. The model only sees the text, never the stars. And to keep it honest, we held out 13 whole products for the final test. Over to Liz.

## Slide 2

Liz: So what do unhappy customers complain about? It depends on the product. Skincare complaints are mostly about skin reactions and dryness. Makeup complaints are about shade and how long it lasts.

On the right, our logit shows what goes along with a bad review. Mentioning a return adds about 17 points. Free-sample reviews and longer reviews lean more positive.

These are associations, not causes, and on their own they don't predict very well. The actual words do much better.

## Slide 3

Liz: The model's pretty simple. We turn each review into word counts, weighted by how rare each word is, and a logistic regression turns that into a risk score. So "I wanted to love this, but it did nothing for my dry skin" scores about 0.95.

On the left: if the team answers 10% of reviews, a negative-word list finds 28% of unhappy customers. Our text model finds 63%.

On the right is the real test, 13 products the model never saw. It finds 68%, versus 26% for the word list. The AUC is 0.94, and the scores are well calibrated: in the riskiest tenth, it predicts 55% negative, and 59% actually are.

## Slide 4

Liz: So is a reply worth it? If the customer really was unhappy, a reply keeps about $50 of value and costs $6 of staff time, so we gain $44. If they weren't unhappy, we lose $8: the $6 plus $2 of follow-up.

Put that together, and replying pays whenever the risk score is above about 15%.

For example, answer the riskiest 100 out of 1,000 reviews. About 59 of them are unhappy customers, so we come out about $2,300 ahead. The word list gets about $360, and random replies lose money.

The $50 is a guess, so the number we really trust is the break-even. Our model's replies pay off as long as each one is worth about $11 or more.

## Slide 5

Liz: So what should Sephora do? If the team can only answer 10%, take the top 10%. That catches 68% of unhappy customers. If they have more room, reply to anything above 15% risk. That's about 13% of reviews, and it catches 76%. The brand team can watch skin reactions and shade, and merchandising can flag products whose risk keeps climbing.

How sure are we? More training products keep helping: we go from 47% to 68%. Predictions match reality, 7.9% predicted versus 8.7% actual. And we always test on products the model hasn't seen, so we're not fooling ourselves.

The big limits: one brand, one site, only 13 test products, and a guessed reply value, which a real reply experiment could measure.

Thanks! We're happy to take questions.
