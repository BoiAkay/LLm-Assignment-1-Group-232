## B1 Inference

1. **Observation:** 334 of 334 selected chunks produced 722 parsed pairs; 320 (44.3%) passed the automatic checks and 320 remain after review: 252 train and 68 eval (21.2%, split by chunk with seed 42).
2. **Evidence:** rejections by reason: {'low_overlap': 172, 'ungrounded_command': 129, 'response_length': 57, 'ungrounded_number': 31, 'ungrounded_flag_or_path': 9, 'refers_to_source': 3, 'instruction_length': 1}. Review: no pair has been reviewed by hand yet. Pairs per document: {'aws_04': 161, 'aws_01': 43, 'aws_03': 37, 'ubuntu_01': 31, 'ms_02': 28, 'aws_02': 14, 'ms_01': 6}.
3. **Mechanism:** The largest rejection reason was `low_overlap` (172 of 402): answers drifted from the source wording toward general model knowledge. The grounding check is lexical, so it cannot detect wrong step order or a wrong claim built from correct words; unreviewed pairs carry that risk.
4. **Decision:** Do not freeze yet: 180 pairs short of the target; only 0 review rows have a verdict (need 50).

### Size justification
320 pairs (target about 500) at a mean of 147 tokens per chat example (median 131) give 37,126 training tokens per epoch (252 x 147). That is enough to shift the style and terminology of a 1.5B to 3B model with a small LoRA adapter and short enough for one QLoRA epoch on a 16 GB GPU, while keeping manual review feasible (0 reviewed pairs = 0% of the accepted pairs). It is too small to add new knowledge, so B2 watches eval loss for overfitting.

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
