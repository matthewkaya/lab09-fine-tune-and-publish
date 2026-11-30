# Report to the Lakeshore Support Team Lead

Full DistilBERT improved accuracy over the strongest classical baseline on the locked synthetic test set, supporting a supervised routing pilot.

At 300 training examples, TF-IDF with logistic regression averaged 86.94% validation accuracy across three seeds, with a range of 84.58–88.75%. Full fine-tuning averaged 90.97%, with a range of 90.00–92.50%. On the 240-ticket test set, the prespecified seed-2026 TF-IDF model achieved 85.00% accuracy and 0.8496 macro F1. DistilBERT reached 88.75% and 0.8924. The majority baseline reached 28.75% and 0.1117. DistilBERT improved F1 for every queue, with the largest gains for account and billing. Station still received 20 of its 27 incorrect predictions.

Full fine-tuning performed poorly at 50 and 100 examples, averaging 40.28% and 51.81% validation accuracy. TF-IDF reached 64.58% and 74.58% at those sizes. Full fine-tuning improved to 90.97% at 300. One plausible explanation is that smaller samples produced fewer optimizer updates over three epochs. Across seeds, validation accuracy was still rising at the final epoch for both smaller sizes. At 300 examples, the locked run's loss fell from 1.3352 to 0.5853 while validation accuracy rose from 35.42% to 90.42%. These trends are consistent with undertraining at smaller sizes, although limited coverage of ticket language could also explain the gap.

Another possible explanation for optimistic scores is repeated text. The overlap analysis compared exact matches to the chosen training sample. DistilBERT scored 85.0% on matched validation rows and 90.9% on unmatched rows. On test those scores were 76.9% and 90.2%. These small slices showed lower accuracy on exact matches. Near-duplicate templates can still cross partitions, and 28 distinct texts have conflicting labels. Real, vague, or mixed-topic tickets may differ substantially from the synthetic examples.

I wrote 40 support messages and kept them out of training and model selection. The published model routed 38/40 correctly (95.00% accuracy, 0.9500 macro F1). It sent one bike fault to the station queue and one station ticket to the bike fault queue. [Evaluation results](reports/own_messages.json)

I recommend piloting suggested queues with human confirmation, particularly for station and mixed-topic tickets. I would reconsider automatic routing if a labeled sample of real incoming tickets demonstrated acceptable error rates in every queue.
