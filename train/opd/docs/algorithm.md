# One MoPD update

1. Read 24 prepared records: caption8, other-region8, general8. For eligible
   region tasks, sample crop50 for the student prefix. Convert image placeholders
   into multimodal messages. Apply the student's processor with thinking disabled;
   the standard profile keeps its empty `<think>\n\n</think>\n\n` generation suffix.
2. vLLM, synchronized with the current student, samples one full response per
   prefix at temperature1/top-p1. Generation is autoregressive and has no gradient.
3. Route each response by `data_source`. Region responses are scored by GAR on
   its independently tokenized original-image + mask/ROI teacher prefix. General
   responses are scored by base Qwen on the student's general prefix. Teacher
   response IDs are the same IDs sampled by the student; teachers do not generate
   replacements. Teacher ROI placeholders use teacher tokenizer IDs. The teacher
   scoring loop aligns prefix/response positions and excludes prompt loss.
4. A frozen HF teacher forward produces log probabilities for its top1024 tokens
   at every response position. The probabilities use full-vocabulary normalization;
   top-k probabilities are not renormalized to sum to one.
5. The FSDP2 student runs a differentiable forward on its own prefix plus response.
   Chunked fp32 logsumexp computes student log probabilities at those teacher IDs
   without materializing a full fp32 log-softmax buffer. Student logits are still
   full-vocabulary logits. The optimization forward is required even though the
   separate old-logprob diagnostic forward is bypassed using rollout logprobs.
6. On teacher support K, each response token contributes
   `sum_v q(v) * (log q(v) - log p(v))`. This is truncated forward KL, not exact
   full-vocabulary KL. The compatibility profile clamps log probabilities at -10
   and token losses to [-10,10]. Teacher/student mass metrics use probabilities
   before clamping. Overlap diagnostics are disabled to avoid an extra student
   top-k operation and a K-by-K comparison buffer.
7. Mask padding, average tokens within each response, then average sequences in
   the global batch. This gives caption/region/general equal sequence weights
   with source contributions summing to total loss. Dynamic microbatches preserve
   global normalization. FSDP backward can accumulate gradients over multiple
   microbatches; there is one optimizer update for the global batch.
8. Clip gradients at1, update the student with AdamW (lr3e-7, weight decay0.01),
   and synchronize new weights into vLLM. Teachers remain frozen. The vision tower
   is frozen in this profile; language parameters receive distillation gradients.
   Save model, optimizer, RNG/extra and dataloader state at the configured interval.

```mermaid
flowchart TD
    D[Prepared mixed batch] --> S[Student crop50 prefix]
    S --> R[vLLM student rollout]
    R --> Y[Shared response IDs]
    Y --> T[Frozen GAR or Qwen HF teacher]
    D --> TP[Independent teacher prefix / shared general prefix]
    TP --> T
    Y --> F[Differentiable student forward]
    S --> F
    T --> K[Teacher top-k forward KL]
    F --> K
    K --> U[Masked global loss, backward and optimizer step]
    U --> R
```

## Source pointers after preparing verl

| Responsibility | File |
| --- | --- |
| Student crop/prefix | `train/opd/data/crop.py`, `train/opd/data/dataset.py` |
| Teacher prefix, mask/ROI, think gates | `verl/experimental/agent_loop/single_turn_agent_loop.py` |
| Response alignment and teacher scoring | `verl/experimental/agent_loop/agent_loop.py` |
| Teacher routing | `verl/experimental/teacher_loop/teacher_manager.py` |
| HF teacher serving | `verl/workers/rollout/hf_async_rollout/hf_async_server.py` |
| Top-k forward KL | `verl/trainer/distillation/fsdp/losses.py` |
| Loss aggregation and source contributions | `verl/trainer/distillation/losses.py` |
| Batch guards, old-logprob bypass | `verl/trainer/ppo/v1/trainer_base.py` |
| Student update and rollout weight synchronization | `verl/workers/engine_workers.py` |

The baseline already provides distillation and chunked top-k primitives. GAR's
patch adds the independent multimodal teacher path, HF serving, normalization
and worker fixes, and guards/tests around the established training path.
