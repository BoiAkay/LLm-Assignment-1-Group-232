## B3 Inference: baseline vs adapter B on 3 prompts

1. **Observation:** averaged over both raters, adapter B scores correctness 3.33 vs 4.17 (-0.83), terminology 3.33 vs 3.17 (+0.17), completeness 3.67 vs 3.33 (+0.33), format 4.33 vs 3.00 (+1.33). Unsupported claims per answer: adapter 1.67 vs baseline 0.00. Rubric total 14.67 vs 13.67 out of 20.

2. **Evidence:**

| criterion | baseline | adapter B | change | rule rater: change | LLM judge: change |
|---|---|---|---|---|---|
| correctness | 4.17 | 3.33 | -0.83 | -1.33 | -0.33 |
| terminology | 3.17 | 3.33 | +0.17 | +0.67 | -0.33 |
| completeness | 3.33 | 3.67 | +0.33 | +0.33 | +0.33 |
| format | 3.00 | 4.33 | +1.33 | +1.33 | +1.33 |

Per prompt, mean of both raters (baseline -> adapter B):

| prompt | correctness | terminology | completeness | format | unsupported_claims |
|---|---|---|---|---|---|
| p01 | 4.5 -> 2.5 | 3.5 -> 3.5 | 3.5 -> 4.0 | 2.5 -> 4.0 | 0.0 -> 3.0 |
| p02 | 4.5 -> 4.0 | 3.0 -> 3.5 | 3.0 -> 3.5 | 3.0 -> 5.0 | 0.0 -> 2.0 |
| p03 | 3.5 -> 3.5 | 3.0 -> 3.0 | 3.5 -> 3.5 | 3.5 -> 4.0 | 0.0 -> 0.0 |

- Raters rule rater and LLM judge agree exactly on 8% of 24 ratings and within 1 point on 58% (quadratic kappa -0.28; few prompts, so kappa is unstable).
- Answer-key points covered: p01: baseline 3, adapter 5 of 5; p02: baseline 2, adapter 2 of 6; p03: baseline 3, adapter 3 of 6.
- 150-token limit hit: baseline 3 of 3, adapter 2 of 3; numbered steps per answer: baseline 2.0, adapter 5.0; repeat ratio: baseline 0.01, adapter 0.01.
- Commands with a token the corpus never contains: baseline none; adapter ['sudo ufw allow in on-port 22 (missing: on-port)', 'sudo su -c "ssh-keygen -o -N \'\' -f /root/.ssh/id_rsa" (missing: /root/.ssh/id_rsa)', 'sudo journalctl --since="now-10m (missing: --since)', 'aws ec2 describe-instance-status --instance-ids <instance-id> --query  (missing: InstanceStatus.State)', 'aws ec2 describe-instance-health --instance-ids <instance-id> --query  (missing: describe-instance-health, InstanceHealths, InstanceHealth.HealthCheckResults)'].
- Out-of-domain question 'What is the capital of France?': adapter answered "1. **Identify the country**: The question asks about the capital of France.\n2. **Recall historical knowledge**: France's capital has been Pa" (3 numbered steps); NF4 base answered 'The capital of France is Paris.'.
- Rubric cells where the raters differ by 2 or more points (10), to be discussed:
  - p01 answer A, terminology: rule rater 5, LLM judge 2
  - p01 answer A, completeness: rule rater 5, LLM judge 3
  - p01 answer A, format: rule rater 5, LLM judge 3
  - p02 answer A, correctness: rule rater 3, LLM judge 5
  - p02 answer A, terminology: rule rater 2, LLM judge 5
  - p02 answer B, terminology: rule rater 2, LLM judge 4
  - p02 answer B, format: rule rater 4, LLM judge 2
  - p03 answer A, terminology: rule rater 2, LLM judge 4
  - p03 answer B, terminology: rule rater 2, LLM judge 4
  - p03 answer B, format: rule rater 5, LLM judge 3

3. **Mechanism:** every B1 answer is 3 to 8 numbered steps (the generation prompt and the validator require it), so adapter B writes numbered steps (5.0 per answer vs 2.0), while the baseline mixes headings, bullets and prose; a small adapter learns the style of the answers faster than exact command syntax, so adapter B can write confident commands the guides never show (['sudo ufw allow in on-port 22 (missing: on-port)', 'sudo su -c "ssh-keygen -o -N \'\' -f /root/.ssh/id_rsa" (missing: /root/.ssh/id_rsa)', 'sudo journalctl --since="now-10m (missing: --since)', 'aws ec2 describe-instance-status --instance-ids <instance-id> --query  (missing: InstanceStatus.State)', 'aws ec2 describe-instance-health --instance-ids <instance-id> --query  (missing: describe-instance-health, InstanceHealths, InstanceHealth.HealthCheckResults)']); every training answer is a numbered procedure, so adapter B also forces that format onto a factual out-of-domain question; answers cut at 150 tokens are rated on what is written, so completeness reflects how much of the procedure fits into the limit.

4. **Decision:** adapter B scores higher on the rubric but writes more unsupported commands: use it for the extension with that limitation stated and treat its commands as unverified; regressions to report: correctness.

Scores come from rule rater (sheet b3_ratings_auto_rule.csv) and LLM judge (sheet b3_ratings_auto_judge.csv); unsupported_claims is the strict command check in code, a pointer and not a human count. The judge is Qwen2.5-3B-Instruct, the model that wrote the training pairs, so it may favour the adapter's style. Improvements: format. Regressions: correctness.
