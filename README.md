# Customer Review Analytics: Willy and José’s Cantina

**Park University | Text Analytics Course Project | Units 2–7**

## 1. Business description

Willy and José’s Cantina is a Mexican restaurant at Ameristar Kansas City, Missouri. This project investigates what customers appreciate, what causes dissatisfaction, and how management can use online feedback to improve food quality, service consistency and operational performance.

## 2. Dataset description

Google Maps reviews were collected using SerpAPI and analyzed in Google Colab. The restaurant had a reported rating of 3.4 at selection; the collected sample had a mean rating of 3.86. These figures describe different populations and should not be treated as directly comparable measures of change.

| Dataset characteristic | Result |
|---|---:|
| Total reviews | 85 |
| Written reviews | 63 |
| Rating-only reviews | 22 |
| Mean star rating | 3.86 |
| Median rating | 5 |
| Standard deviation | 1.51 |
| Missing ratings | 0 |

All 85 records were used for rating statistics, while text analysis used the 63 written reviews. The dataset includes review identifiers, review text, ratings and dates. The sample is exploratory and does not represent every customer or every Google review.

## 3. Executive summary and analytical workflow

The main finding is that customers frequently appreciate individual employees, particularly Anaheet, while some reviews describe inconsistent food quality, long waits and incorrect orders. Combining several analytical techniques reveals both strengths to preserve and operational issues to investigate. The following sections explain each stage, its findings and business application.

### 3.1 Data collection and descriptive analysis (Unit 2)

Reviews were retrieved through SerpAPI, organized using pandas and examined for missing values, rating distribution and frequently occurring words.

| Rating | Reviews | Percentage |
|---|---:|---:|
| 1 star | 15 | 17.6% |
| 2 stars | 2 | 2.4% |
| 3 stars | 6 | 7.1% |
| 4 stars | 19 | 22.4% |
| 5 stars | 43 | 50.6% |

The distribution shows that many customers were highly satisfied, but a substantial minority gave very low ratings. Frequently occurring words included food (35), service (26), great (21), good (18), ordered (13), order (12) and server (11). These frequencies identify areas worth investigating but do not establish whether the mentions were positive or negative.

**Business application:** Monitor rating distributions alongside recurring food and service concerns rather than relying only on the average rating.

### 3.2 Named entity recognition (Unit 3)

spaCy and custom entity rules were used to identify people, organizations, locations and menu items. Manual review corrected misclassifications and standardized spelling variants and menu names.

| Cleaning measure | Result |
|---|---:|
| Initial entity mentions | 109 |
| Excluded mentions | 33 |
| Retained mentions | 76 |
| Unique normalized entities | 22 |

| Entity | Mentions |
|---|---:|
| Anaheet | 19 |
| Taco | 11 |
| Margarita | 11 |
| Salsa | 8 |
| Fajitas | 5 |

![Top named entities](images/top_entities.png)

Anaheet was the most frequently mentioned person, and tacos and margaritas were the most frequently mentioned menu items. Mention frequency alone does not measure satisfaction, but direct review evidence confirms repeated praise for Anaheet.

**Business application:** Recognize employees who deliver excellent service and investigate feedback about frequently mentioned menu items. Use employee coaching to make strong service practices more consistent.

### 3.3 Sentiment analysis (Unit 4)

NLTK VADER was used to calculate positive, negative, neutral and compound sentiment scores. Compound scores of at least 0.05 were classified as positive, scores at or below -0.05 as negative, and the remaining scores as neutral.

| Sentiment | Written reviews | Percentage |
|---|---:|---:|
| Positive | 50 | 79.37% |
| Neutral | 6 | 9.52% |
| Negative | 7 | 11.11% |

![Sentiment distribution](images/sentiment_distribution.png)

![Compound sentiment scores](images/compound_distribution.png)

Most written reviews were classified as positive, with an average compound score of approximately 0.516. However, positive language sometimes appeared in reviews containing serious complaints. This makes sentiment useful for screening feedback, but insufficient as a standalone measure of satisfaction.

**Business application:** Prioritize low-rated and negative reviews for investigation, including low-rated reviews that the sentiment model classifies as positive.

### 3.4 Topic modeling (Unit 5)

CountVectorizer, TF-IDF and Latent Dirichlet Allocation (LDA) were used to identify themes. English and project-specific stop words were removed, and models with two, three and four topics were tested. Four topics were selected for interpretability. Topic names were assigned manually after examining keywords and representative reviews. TF-IDF followed the assignment workflow, although count inputs are more conventional for LDA.

| Dominant theme: all written reviews | Reviews |
|---|---:|
| Ordering & Food Delivery | 20 |
| Menu Quality & Staff Interactions | 19 |
| Food Quality & Dining Experience | 14 |
| Staff Service & Customer Experience | 10 |

![All review topics](images/all_topics.png)

| Lowest 30% sentiment (19 reviews) | Reviews |
|---|---:|
| Food Value & Order Accuracy | 7 |
| Service Problems & Satisfaction | 6 |
| Food Preparation & Ordering Delays | 4 |
| Taco Quality & Authenticity | 2 |

![Lowest sentiment topics](images/lowest_topics.png)

| Highest 30% sentiment (19 reviews) | Reviews |
|---|---:|
| Friendly Staff & Enjoyable Experiences | 6 |
| Employee Professionalism & Food Quality | 5 |
| Hospitality & Ordering Experiences | 5 |
| Service Appreciation & Drinks | 3 |

![Highest sentiment topics](images/highest_topics.png)

Ordering and food delivery were prominent across the sample. Lower-scoring reviews highlighted value, accuracy and delays, while higher-scoring reviews frequently highlighted staff and hospitality. The lowest 30% includes some neutral and positive reviews; these are relative sentiment groups, not exclusively negative or positive classes. Counts represent dominant topic assignments, not verified complaint frequencies. Topics overlap and the small subsets limit generalization.

**Business application:** Review kitchen coordination, portion consistency, order confirmation and waiting times while preserving friendly service.

### 3.5 Extractive and abstractive summarization (Unit 6)

The ten longest five-star and ten longest one-star written reviews were selected. PyTextRank extracted important original sentences, while Pegasus (`google/pegasus-xsum`) generated new wording. Sentence and phrase limits and transformer maximum length were tested.

| Method | Average words |
|---|---:|
| Original review | 62.2 |
| TextRank | 27.2 |
| Pegasus | 12.8 |

![Summary length comparison](images/summary_lengths.png)

![Actual notebook summary examples](images/summary_examples.png)

Pegasus produced shorter summaries, but shorter does not necessarily mean better. In the displayed example for review 2, the original describes one employee serving customers and cleaning tables while others neglected them. TextRank preserves these details. Pegasus instead states, “This is a picture of a woman working at a Chinese restaurant.” The original does not describe a picture or a Chinese restaurant. TextRank therefore preserves the meaning better in this example. This is not a comprehensive accuracy evaluation of all 20 reviews.

A pandas dependency conflict during installation was addressed by restoring version 2.2.3 and restarting the Colab session.

**Business application:** Use extractive summaries to accelerate review screening and verify generated summaries against original text before acting on them.

### 3.6 Retrieval-Augmented Generation (Unit 7)

RAG combines semantic retrieval and language generation. MiniLM (`all-MiniLM-L6-v2`) converted the 63 written reviews and questions into embeddings. Relevant reviews were retrieved by cosine similarity, and Qwen (`Qwen/Qwen2.5-3B-Instruct`) generated answers with review citations.

| Experiment | Observed result |
|---|---|
| General question without RAG (Cell 60) | No specific customer feedback |
| General question with RAG (Cell 63) | “The reviews don't say.” |
| Employee service (Cell 65) | Identified repeated praise for Anaheet |
| Waiting and order accuracy (Cell 67) | Identified long waits and incorrect orders |
| Price complaints, top 5 reviews (Cell 68) | Reported two complaints |
| Price complaints, top 30 reviews (Cell 70) | “The reviews don't say.” |

![RAG employee question](images/rag_employee.png)

![RAG operational question](images/rag_operations.png)

The operational answer cited review 21 for long waits and reviews 20 and 48 for incorrect orders. These claims were supported by the displayed reviews. The employee answer captured praise but also misattributed some food-related praise to service. Citations therefore require manual verification. The counting experiment shows that increasing retrieval does not guarantee a better answer; two retrieved complaints cannot establish the total across the dataset.

**Business application:** Use RAG for specific qualitative questions and source-based investigation. Use Python and manual classification for reliable dataset-wide counts.

## 4. Combining text analytics and numerical analysis

Sentiment analysis was combined with numerical Google star ratings to investigate whether the language of reviews matched customer ratings.

| Star rating | Negative text | Neutral text | Positive text | Total |
|---|---:|---:|---:|---:|
| 1 | 6 | 3 | 4 | 13 |
| 2 | 0 | 0 | 2 | 2 |
| 3 | 0 | 1 | 3 | 4 |
| 4 | 1 | 0 | 12 | 13 |
| 5 | 0 | 2 | 29 | 31 |
| Total | 7 | 6 | 50 | 63 |

![Google ratings versus text sentiment](images/rating_sentiment.png)

Spearman correlation between star ratings and compound sentiment was approximately **0.461**, indicating a moderate positive relationship. Using 1–2 stars as negative, 3 as neutral and 4–5 as positive, 48 of 63 reviews (76.19%) aligned with their sentiment classification, while 15 (23.81%) did not. This is heuristic agreement, not independently validated model accuracy.

One one-star review received a compound score of +0.934 despite complaints about service and food. Positive comments about the cook and beer appeared alongside those complaints. Combining ratings with text reveals dissatisfaction that a sentiment-only dashboard might overlook. Ratings indicate the level of satisfaction, while text helps explain why customers feel that way.

A second example combines named entities with ratings: reviews mentioning people had an average rating of approximately 4.6, compared with approximately 2.9 for reviews mentioning menu items. These are review-level associations, not sentiment scores for individual entities or evidence of causation.

![Average rating by entity category](images/entity_ratings.png)

Together, these methods help management prioritize investigation, recognize service strengths and avoid misleading conclusions from either numerical or textual evidence alone.

## 5. Conclusion and recommended operational steps

The analysis suggests that the restaurant has valuable service strengths but opportunities to improve consistency in food preparation, order accuracy and waiting times. Management should validate these findings against operational records and a larger review sample before making major decisions.

| Priority | Recommended action | Proposed monitoring measure |
|---|---|---|
| 1. Service consistency | Recognize strong employees and use their practices in staff coaching. | Service-related feedback and customer ratings |
| 2. Order accuracy | Confirm orders before sending them to the kitchen and check meals before delivery. | Incorrect orders per 100 orders |
| 3. Waiting times | Review staffing and kitchen coordination during busy periods. | Median order-to-delivery time |
| 4. Food quality and value | Review portion sizes, preparation standards and feedback on tacos, salsa and other menu items. | Verified food and value complaints |
| 5. Continuous feedback | Maintain a monthly review dashboard and use RAG for targeted questions with source verification. | Rating distribution, complaint themes and follow-up actions |

The recommended measures are proposed operational indicators, not metrics already collected in this project. The restaurant should establish baselines, implement improvements and compare subsequent results. Overall, combining descriptive statistics, NLP and generative AI provides a practical way to turn unstructured customer feedback into actionable business intelligence.

## Data and reproducibility

- Source: Google Maps reviews collected through SerpAPI.
- Environment: Google Colab, Python, pandas, matplotlib, spaCy, NLTK, scikit-learn, PyTextRank, Hugging Face Transformers and Sentence Transformers.
- Unit 4 dataset: `willy_joses_reviews_sentiment.csv`.
- Notebook outputs: Units 2–7; charts and screenshots reproduced from the project presentation containing the original Colab outputs.
- Limitations: small exploratory sample, possible retrieval bias, English-oriented sentiment model, overlapping topics and imperfect generated summaries and RAG responses.

