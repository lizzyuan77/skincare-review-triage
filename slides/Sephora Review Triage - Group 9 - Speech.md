# Sephora Review Triage - Group 9: speech

Verbatim speaker notes extracted from the final-version PPTX.


## Slide 1

Ben: We are Group 9. Sephora’s customer-care team can personally answer only about one review in ten; about 11% of reviews are negative, and prior research suggests negative reviews can have disproportionate sales effects. So which reviews should it answer first? The decision owner is the care team; Clinique’s brand team and Sephora’s merchandising team can use the same signals. Our data are Sephora reviews of Clinique products: after cleaning, 24,340 reviews of 64 products. One observation is one review, the outcome is a 1- or 2-star rating, and the only input is the text. We hold out 13 whole products for the final test, so we measure performance on products the model has never seen.


## Slide 2

Ben: What do unhappy customers write about? For Clinique’s brand team, complaints differ by product type: skincare complaints are about skin reactions and dryness, makeup complaints about shade and how long it lasts. For merchandising, makeup has the highest negative share at 13%. On the right, a logistic regression with standard errors clustered by product: mentioning a return raises the chance of a negative review by about 17 points, SPF products by 4; free-sample and longer reviews are less likely to be negative. These variables explain why reviews turn negative, but they predict much less well than the words themselves.


## Slide 3

Liz: Here is the model. Each review becomes about 26,000 numbers, one per word or word pair, weighted by rarity; a logistic regression gives each word a weight and returns a risk score, the probability the review is negative. “Wanted to love this but it did nothing” scores 0.95 even though it contains “love”. On the left, on products each model never saw, a list of negative words finds 28% of negative reviews when the team answers 10%; the text model finds 63%. On the right is the final test on 13 held-out products: answering 10% finds 68% of negative reviews, against 26% for the dictionary. The risk scores are accurate: in the riskiest tenth it predicts 55% negative and 59% are.


## Slide 4

Liz: Here is how we value a reply. Replying to a customer who really was unhappy keeps an assumed $50 of customer value and costs $6 of staff time, a net $44. Replying to a customer who was not unhappy costs the $6 plus $2 of follow-up that the reply creates, minus $8. So for a review with risk score p, the expected value is 44p minus 8 times (1 minus p), which is 52p minus 8, and a reply pays when p is above 8 over 52, about 15.4%. Worked example: answering the riskiest 10% of 1,000 reviews means 100 replies; 59.33 reach unhappy customers and 40.67 do not, so the value is 59.33 times $44 minus 40.67 times $8, about $2,285. Our group dictionary earns about $361, and random replies lose money. Because $50 is an assumption, the key number is the break-even: replies to the model’s picks pay if each saves at least about $11.50 of customer value, against about $34 for the dictionary and $90 at random.


## Slide 5

Liz: For the care team there are two policies. If capacity is fixed at 10%, answer the riskiest 10% and you find 68% of unhappy customers. If capacity can flex, our payoff assumptions say reply whenever the risk score is above 15.4%; that is about 13% of reviews and finds 76%. Finally, what could be wrong. Across the top are four checks. Training on more products keeps helping: with 5 products the model finds 47% of negatives at 10%, with all 51 it finds 68%. On the held-out products it predicts 7.9% negative overall and 8.7% are. Scoring products the model has already seen inflates AUC, which is why we hold out whole products. And adding the average score of a product’s other reviews halves the calibration error for complaint-heavy products. The main remaining risks are one brand and one site, only 13 test products, and the assumed value of a reply.
