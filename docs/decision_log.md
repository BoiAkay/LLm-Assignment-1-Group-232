
# Group 232 — Assignment 1B Decision Log

## 1. Project and domain
- Domain: V2 — Enterprise IT Troubleshooting Assistant.
- Focus: AWS, Ubuntu/Linux, Cisco and Microsoft troubleshooting.
- Pipeline: Domain corpus → instruction dataset → QLoRA fine-tuning → inference optimization → production cost analysis.

## 2. Model selection
- Target model: Qwen/Qwen2.5-1.5B-Instruct.
- Draft model: Qwen/Qwen2.5-0.5B-Instruct.
- Reason: The models belong to the same model family and support the target/draft speculative decoding setup.

## 3. Fine-tuning configuration
- Adapter: Adapter B (balanced).
- LoRA rank: 16.
- LoRA alpha: 32.
- Target modules: q_proj and v_proj.
- Quantization for QLoRA: 4-bit NF4.
- Training hardware: Google Colab T4.

## 4. Reproducibility
- Random seed: 42.
- GPU used for Member 4 C3 benchmark: Tesla T4.
- Hourly GPU cost: ₹3.50.
- Batch size: 1.
- Maximum generated tokens: 150.

## 5. Inference decisions
- Selected decoding configuration for C3: temperature 0.3.
- Speculative decoding draft tokens: 3.
- Quantization method: NF4.
- Compute dtype: bfloat16.
- Benchmark set: 10 fixed prompts for C3 cost and performance comparison.

## 6. C3 measured findings
- BF16: 2.895 GB peak VRAM, 19.103 tokens/sec, ₹50.89 per 1M tokens.
- 4-bit NF4: 1.169 GB peak VRAM, 15.878 tokens/sec, ₹61.23 per 1M tokens.
- 4-bit NF4 + speculative: 2.093 GB peak VRAM, 14.395 tokens/sec, ₹67.54 per 1M tokens.
- Rubric overall scores: BF16 3.83, NF4 3.17, NF4 + speculative 2.92.

## 7. Deployment recommendation
BF16 is preferred when response quality and measured throughput are the priority. NF4 reduces memory usage but has a quality and throughput trade-off. Speculative decoding did not provide a speed improvement in the measured T4 configuration.

## 8. Limitations
- Measurements were performed on a Colab T4 with batch size 1.
- Results may differ on production GPUs and with concurrent request batching.
- The benchmark findings should not be interpreted as universal performance guarantees.
