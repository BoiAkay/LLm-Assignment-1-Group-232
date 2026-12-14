## EDA Inference

1. **Observation:** the dataset has 249 pairs; median instruction 14 words, median response 56 words and 5 numbered steps. The corpus is 1,268,616 words in 7 guides, and `aws_04` alone is 63.6% of the words.
2. **Evidence:** chat examples have median 132, 95th percentile 271 and maximum 396 tokens; `aws_04` supplies 50.2% of the pairs. `aws_03` has the highest share of command or code lines (7.1%). The most common opening "how do" starts 44.2% of the instructions. Median grounding overlap is 0.88. Vocabulary overlap between guides ranges from 0.02 to 0.29 (Jaccard). Automatic rejection rate by document: highest `aws_01` (66.3%), lowest `aws_04` (51.7%).
3. **Mechanism:** square-root chunk weighting shrinks the dominant guide's share compared with proportional sampling, and the automatic checks and review then shift it again because rejection rates differ by document (see the rates above).
4. **Decision:** set max_seq_length = 320 (95th percentile rounded up to a multiple of 64); 3 of 249 examples (1.2%) would be truncated at that length.
