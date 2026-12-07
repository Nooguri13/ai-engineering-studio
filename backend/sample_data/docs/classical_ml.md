# Classification, Recommendation Systems and Anomaly Detection

## Data classification

Classification assigns a label to an input. In NLP, common examples are sentiment analysis, spam detection, intent detection and support ticket routing.

- **Zero-shot classification** needs no training data: compare the text embedding with embeddings of label descriptions and choose the most similar label, or ask an LLM.
- **Supervised classification** trains a model on labeled examples. A strong and cheap baseline is to embed the texts with a pre-trained sentence transformer and train a logistic regression classifier. Evaluate with accuracy, precision, recall and F1-score on a held-out test split.

## Recommendation systems

Recommenders suggest items a user is likely to want.

- **Content-based filtering** recommends items similar to what the user liked, using item features or embeddings.
- **Collaborative filtering** uses the behaviour of similar users (matrix factorization, implicit feedback).
- **Hybrid systems** combine both, often with a popularity prior to solve the **cold-start** problem for new users.
- A user profile can be computed as the weighted average of the embeddings of items the user interacted with, where likes have positive weight and dislikes negative weight.

## Anomaly detection

Anomaly detection finds rare observations that differ from the majority, such as fraudulent credit card transactions, server failures or unusual API usage.

- **Z-score**: flag values more than about 3 standard deviations from the mean.
- **Isolation Forest**: randomly partitions the feature space; anomalies are isolated in fewer splits and get higher anomaly scores. The contamination parameter sets the expected fraction of outliers.
- **Embedding-based outliers**: texts whose embeddings are far from the centroid of a group are semantic outliers.
- **Monitoring LLM apps**: detecting latency or token-usage spikes helps catch prompt injection, loops in agents and runaway costs.
