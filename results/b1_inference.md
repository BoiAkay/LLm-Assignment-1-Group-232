## B1 Inference

1. **Observation:** 191 of 334 selected chunks produced 584 parsed pairs; 249 (42.6%) passed the automatic checks and 249 remain after review: 198 train and 51 eval (20.5%, split by chunk with seed 42).
2. **Evidence:** rejections by reason: {'low_overlap': 157, 'ungrounded_command': 79, 'response_length': 54, 'ungrounded_number': 24, 'duplicate': 11, 'ungrounded_flag_or_path': 4, 'truncated': 3, 'instruction_length': 2, 'refers_to_source': 1}. Review: no pair has been reviewed by hand yet. Pairs per document: {'aws_04': 125, 'aws_01': 63, 'aws_03': 46, 'aws_02': 15}.
3. **Mechanism:** The largest rejection reason was `low_overlap` (157 of 335): answers drifted from the source wording toward general model knowledge. The grounding check is lexical, so it cannot detect wrong step order or a wrong claim built from correct words; unreviewed pairs carry that risk.
4. **Decision:** Do not freeze yet: 251 pairs short of the target; 143 selected chunks are not generated yet; only 0 review rows have a verdict (need 50).

### Size justification
249 pairs (target about 500) at a mean of 152 tokens per chat example (median 132) give 30,146 training tokens per epoch (198 x 152). That is enough to shift the style and terminology of a 1.5B to 3B model with a small LoRA adapter and short enough for one QLoRA epoch on a 16 GB GPU, while keeping manual review feasible (0 reviewed pairs = 0% of the accepted pairs). It is too small to add new knowledge, so B2 watches eval loss for overfitting.

### Generation settings
Generator: `Qwen/Qwen2.5-3B-Instruct` (local, open weights), temperature 0.0 (greedy, do_sample=False), max_new_tokens 1400, seed 42, prompt version v2, 4 pairs requested per chunk, chunks of 400 to 600 words with 50-word overlap. Library versions: transformers 5.27.1, torch 2.15.0+cu132. Length limits: instruction 8 to 60 words, response 30 to 250 words; grounding overlap threshold 0.6.

### Exact generation prompt
System message:

```
You write training data for an IT troubleshooting assistant (Ubuntu Server, AWS, Windows networking). Use ONLY facts, commands, paths and numbers that appear in the excerpt. Never invent anything.
```

User message template:

```
Write {n} different instruction-response pairs from the documentation excerpt below. Cover different procedures or problems in the excerpt; write fewer than {n} only if the excerpt does not support more.

Rules:
- instruction: a realistic user symptom or question (8 to 60 words). It must make sense on its own; never mention "the excerpt", "the document" or "above".
- response: 3 to 8 numbered steps that solve it, in your own words (30 to 250 words). Copy commands, flags, paths and numbers exactly.
- If the excerpt has no usable procedure or troubleshooting content, reply with only: NONE

Format every pair exactly like this:
### INSTRUCTION
<question>
### RESPONSE
1. <step>
2. <step>
### END

Product: {product}
<excerpt>
{chunk}
</excerpt>
```
