## B1 Inference

1. **Observation:** 334 of 334 selected chunks produced 928 parsed pairs; 378 (40.7%) passed the automatic checks and 351 remain after review: 280 train and 71 eval (20.2%, split by chunk with seed 42).
2. **Evidence:** rejections by reason: {'low_overlap': 222, 'ungrounded_command': 163, 'response_length': 89, 'ungrounded_number': 45, 'ungrounded_flag_or_path': 12, 'duplicate': 11, 'instruction_length': 3, 'truncated': 3, 'refers_to_source': 2}. Review: 50 sampled pairs checked by hand (Member 1, Member 2); 27 marked drop, error rate 54.0%. Pairs per document: {'aws_04': 177, 'aws_01': 56, 'aws_03': 42, 'ubuntu_01': 28, 'ms_02': 27, 'aws_02': 15, 'ms_01': 6}.
3. **Mechanism:** The largest rejection reason was `low_overlap` (222 of 550): answers drifted from the source wording toward general model knowledge. The grounding check is lexical, so it cannot detect wrong step order or a wrong claim built from correct words; unreviewed pairs carry that risk.
4. **Decision:** Do not freeze yet: 149 pairs short of the target; review error rate 54% is high: tighten the generation prompt and regenerate.

### Size justification
351 pairs (target about 500) at a mean of 148 tokens per chat example (median 131) give 41,485 training tokens per epoch (280 x 148). That is enough to shift the style and terminology of a 1.5B to 3B model with a small LoRA adapter and short enough for one QLoRA epoch on a 16 GB GPU, while keeping manual review feasible (50 reviewed pairs = 13% of the accepted pairs). It is too small to add new knowledge, so B2 watches eval loss for overfitting.

### Generation settings
Generator: `Qwen/Qwen2.5-3B-Instruct` (local, open weights), temperature 0.0 (greedy, do_sample=False), max_new_tokens 1400, seed 42, prompt version v2, 4 pairs requested per chunk, chunks of 400 to 600 words with 50-word overlap. Library versions: transformers not recorded in this session, torch not recorded in this session. Length limits: instruction 8 to 60 words, response 30 to 250 words; grounding overlap threshold 0.6.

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
