# EXPLANATION.md

## 1. What percentage of customers have y = yes?

Approximately 11.7% of customers subscribed to the term deposit. This indicates a class imbalance, so metrics like precision, recall, and F1 score are more informative than accuracy alone.

## 2. Which job category had the highest subscription rate?

Based on the exploratory analysis, managerial and student-related categories showed relatively high subscription rates. This may be because these groups are more receptive to financial products or have different financial goals.

## 3. Which feature was most important in the tree-based model?

The model relied heavily on campaign-related information and customer interaction features such as duration and previous contact history. These features are strong indicators of customer engagement.

## 4. Why is F1 score better than accuracy?

Because the dataset is imbalanced, a model could achieve high accuracy by predicting the majority class most of the time. F1 score balances precision and recall, providing a better measure of performance on the minority class.

## 5. Do you agree with one sample prediction?

Yes. For one customer predicted to subscribe, the model assigned a relatively high probability and the customer's profile included favorable financial and interaction characteristics. Given those inputs, the prediction appears reasonable.