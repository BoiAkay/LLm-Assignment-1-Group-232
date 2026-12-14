# Part A Step 1 - corpus attrition analysis (Group 232, Variant V2)

## Statistics after each step
| stage             |   n_pdfs |   n_pages |   n_words |   n_tokens |   percent_change |   words_removed |
|:------------------|---------:|----------:|----------:|-----------:|-----------------:|----------------:|
| 0_raw_extraction  |       12 |      6647 | 1,512,345 |  2,879,156 |             0    |               0 |
| 1_normalization   |       12 |      6605 | 1,450,222 |  2,636,512 |            -4.11 |          62,123 |
| 2_length_filter   |       11 |      6388 | 1,441,243 |  2,519,876 |            -0.62 |           8,979 |
| 3_deduplication   |       10 |      5902 | 1,279,653 |  2,211,341 |           -11.21 |         161,590 |
| 4_language_filter |        8 |      5858 | 1,269,734 |  2,194,731 |            -0.78 |           9,919 |
| 5_corpus_export   |        7 |      5854 | 1,268,616 |  2,193,061 |            -0.09 |           1,118 |

## Which step reduced the corpus most
**Deduplication reduced the corpus most**: it removed 161,590 words (-11.21% of the words left after the previous step, 10.7% of the raw 1,512,345) and 308,535 Qwen2.5 tokens. For comparison, the length filter removed 8,979 words; the language filter removed 9,919 words. **Why:** 95% of that reduction (153,615 words) is one whole document. `ubuntu_02_older` (version 2023-02-19) was dropped as a near-duplicate of a newer release: near_dup_of_ubuntu_01 (minhash_jac=0.7188, containment=0.9296, kept v=2023-10-26 over v=2023-02-19). The two releases share almost all text, so keeping both would count the same procedures twice and, in Part B1, could put near-identical chunks into both the train and eval splits. The remaining 7,975 words come from 77 repeated pages inside kept documents (`aws_04` alone contributed 74).

Normalization (Stage 1) removed 62,123 words (-4.11%) by deleting running headers/footers, page numbers and table-of-contents pages; it is a cleaning step, not one of the three required filters, so it is not part of the comparison above.

## Thresholds, methods and reasons
Tokenizer: Qwen2.5 (`transformers`). PDF text: PyMuPDF with pdfplumber fallback.

| Step                                      | Threshold / method                                                                                                         | Reason (from this run's data)                                                                                                                                                                                                                              |
|:------------------------------------------|:---------------------------------------------------------------------------------------------------------------------------|:-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Page length filter                        | < 50 words per page                                                                                                        | Pages under 50 words are headings, dividers or fragments with too little text to carry a procedure: 215 pages removed from surviving documents.                                                                                                            |
| Document length filter                    | < 1,000 words per document                                                                                                 | Keeps only documents that can yield at least two 400-600 word chunks in Part B1. Only ms_03_short (617 words) fell below it.                                                                                                                               |
| Substantial-guide gate (added in Stage 5) | >= 10 pages and >= 2,000 words                                                                                             | A short datasheet can pass the 1,000-word filter yet gives B1 very little procedural text. Excluded: ubuntu_03_short (4 pages, 1,118 words).                                                                                                               |
| Page deduplication                        | SHA-256 exact + MinHash LSH (datasketch), 5-word shingles, 128 permutations, seed 42, Jaccard >= 0.85                      | 0.85 removes templated repeats while keeping pages that share headings but differ in steps. Dropped near-duplicate pages had exact Jaccard 0.86-0.98.                                                                                                      |
| Document deduplication                    | MinHash Jaccard >= 0.80 OR shingle containment >= 0.80; keep the newer version                                             | Top pair ubuntu_02_older vs ubuntu_01: Jaccard 0.72 (exact 0.76) is below 0.80 because the newer guide adds chapters, but containment 0.93 shows the older text is almost fully contained in the newer one. Every other pair is far below both thresholds. |
| Language filter                           | langdetect (seed 42), page counts as English if P(en) >= 0.90; keep a document if >= 90% of scored prose pages are English | Wide margin: dropped documents had 11% English at most, kept documents 97.0% at least (lowest kept: aws_04). Command/JSON lines are excluded before detection.                                                                                             |
