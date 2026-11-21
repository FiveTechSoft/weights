# Model report: thinkingmachines/Inkling-2-Mini

Base: thinkingmachines/TML-d24-varloop-research  
Blocks of 128 rows per tensor.

## Card (what the model page says; not verified)

- repo: thinkingmachines/Inkling-2-Mini
- base_model: None
- license: apache-2.0
- words the page mentions: distillation

## Compatibility

- only in base: 0; only in model: 0; shape mismatch: 0; stored dtype differs: 0 (compared after rounding to the lower precision)

## How it was changed

- method: **full_fine_tune**
- layers 0-23 (24 touched)
- rank of the change in a block: median 54, max 1167 (directions for 90 % of the energy)
- touched: attn.attn_sink_proj.weight, attn.gate_attn.weight, attn.k_sconv.static_w, attn.k_sconv.weight, attn.k_sconv.weight_proj, attn.q_l2_clip.scale, attn.rel_l2_clip.scale, attn.rel_logits_proj.proj, attn.v_sconv.static_w, attn.v_sconv.weight, attn.v_sconv.weight_proj, attn.wk_dv.weight, attn.wo_ud.weight, attn.wq_du.weight, attn.wr_du.weight, attn.wv_dv.weight, attn_norm.weight, attn_sconv.weight, controllers.attn.down_weight, controllers.attn.forget_weight, controllers.attn.gain_weight, controllers.k.down_weight, controllers.k.forget_weight, controllers.k.gain_weight, controllers.mlp.down_weight, controllers.mlp.forget_weight, controllers.mlp.gain_weight, controllers.v.down_weight, controllers.v.forget_weight, controllers.v.gain_weight, dflare_norm.weight, fuse_weight, input_layernorm.weight, k_input_norm.weight, markov_head.dflare_norm.weight, markov_head.hidden_out.bias, markov_head.hidden_out.weight, markov_head.markov_w1.weight, markov_head.rnn_proj.bias, markov_head.rnn_proj.weight, mask_embed, mlp.down_proj.weight, mlp.experts.w13_weight, mlp.experts.w13_weight_amax, mlp.experts.w13_weight_scale, mlp.experts.w2_weight, mlp.experts.w2_weight_amax, mlp.experts.w2_weight_scale, mlp.gate.weight, mlp.gate_proj.weight, mlp.up_proj.weight, mlp_norm.weight, mlp_sconv.weight, model.llm.attn_res.attn_queries, model.llm.attn_res.mlp_queries, model.llm.attn_res.output_query, model.llm.embed.weight, model.llm.embed_norm.weight, model.llm.middle_cycle_cross_pass_kv_queries, model.llm.middle_cycle_cross_pass_queries, model.llm.norm.weight, model.llm.unembed.weight, norm.weight, post_attention_layernorm.weight, q_input_norm.weight, self_attn.k_norm.weight, self_attn.k_norm_ctx.weight, self_attn.k_proj.weight, self_attn.k_proj_ctx.weight, self_attn.o_proj.weight, self_attn.q_norm.weight, self_attn.q_proj.weight, self_attn.v_proj.weight, self_attn.v_proj_ctx.weight, v_input_norm.weight
- untouched: mlp.experts.w13_weight_outer_scale_denominator, mlp.experts.w2_weight_outer_scale_denominator, mlp.gate.bias

## Where (median relative change per tensor type, in the sampled blocks)

| type | touched / tensors | rel. change | rank90 | layers |
|---|---|---|---|---|
| controllers.attn.gain_weight | 12/12 | 92.2405% | 39.5 | 6-17 |
| controllers.mlp.gain_weight | 12/12 | 91.5761% | 36.0 | 6-17 |
| controllers.v.gain_weight | 12/12 | 77.6443% | 40.5 | 6-17 |
| mlp.gate_proj.weight | 3/3 | 76.1992% | 108 | 0-2 |
| mlp.up_proj.weight | 3/3 | 75.0726% | 108 | 0-2 |
| controllers.mlp.forget_weight | 12/12 | 71.7274% | 40.5 | 6-17 |
| controllers.k.gain_weight | 12/12 | 71.0830% | 40.5 | 6-17 |
| controllers.attn.forget_weight | 12/12 | 69.4596% | 41.0 | 6-17 |
| controllers.k.forget_weight | 12/12 | 67.1671% | 41.0 | 6-17 |
| controllers.v.forget_weight | 12/12 | 64.3419% | 41.0 | 6-17 |
| controllers.attn.down_weight | 12/12 | 63.9227% | 51.0 | 6-17 |
| attn.wr_du.weight | 24/24 | 63.3663% | 92.0 | 0-23 |
| mlp.experts.w13_weight | 24/24 | 58.5445% (value layers); packed layers: 97.8% bytes differ | 1165.5 | 0-23 |
| mlp.experts.w2_weight | 24/24 | 57.1652% (value layers); packed layers: 97.7% bytes differ | 756.0 | 0-23 |
| controllers.mlp.down_weight | 12/12 | 55.8923% | 51.0 | 6-17 |
| attn.wq_du.weight | 24/24 | 54.5935% | 106.0 | 0-23 |
| controllers.v.down_weight | 12/12 | 54.5475% | 53.5 | 6-17 |
| controllers.k.down_weight | 12/12 | 53.9818% | 53.0 | 6-17 |
| model.llm.middle_cycle_cross_pass_queries | 1/1 | 49.6694% | 13 | - |
| markov_head.hidden_out.weight | 1/1 | 47.3855% | 82 | - |
| model.llm.attn_res.output_query | 1/1 | 45.1013% | - | - |
| attn.wk_dv.weight | 24/24 | 44.8356% | 106.0 | 0-23 |
| self_attn.q_proj.weight | 3/3 | 38.7865% | 93 | 0-2 |
| model.llm.attn_res.attn_queries | 23/23 | 38.5310% | 3.0 | - |
| model.llm.middle_cycle_cross_pass_kv_queries | 1/1 | 36.8706% | 15 | - |
| attn.wo_ud.weight | 24/24 | 35.4072% | 109.0 | 0-23 |
| model.llm.attn_res.mlp_queries | 24/24 | 34.9157% | - | - |
| attn.wv_dv.weight | 24/24 | 34.8180% | 104.0 | 0-23 |
| self_attn.k_proj_ctx.weight | 3/3 | 31.8168% | 108 | 0-2 |
| self_attn.o_proj.weight | 3/3 | 31.2924% | 110 | 0-2 |
| self_attn.k_proj.weight | 3/3 | 30.4558% | 107 | 0-2 |
| model.llm.embed.weight | 1/1 | 29.7991% | 79 | - |
| attn.k_sconv.weight_proj | 4/4 | 28.8584% | 23.5 | 5-23 |
| mlp.experts.w2_weight_scale | 24/24 | 28.3559% (value layers); packed layers: 18.7% bytes differ | 61.0 | 0-23 |
| mlp.down_proj.weight | 3/3 | 27.5631% | 113 | 0-2 |
| attn.gate_attn.weight | 24/24 | 26.9303% | 102.5 | 0-23 |
| mlp.gate.weight | 24/24 | 26.8866% | 93.0 | 0-23 |
| mlp.experts.w13_weight_scale | 24/24 | 26.8213% (value layers); packed layers: 19.7% bytes differ | 120.0 | 0-23 |
| self_attn.v_proj.weight | 3/3 | 26.5563% | 104 | 0-2 |
| attn.attn_sink_proj.weight | 24/24 | 25.1925% | 16.0 | 0-23 |
| self_attn.v_proj_ctx.weight | 3/3 | 24.5454% | 108 | 0-2 |
| attn.v_sconv.weight_proj | 4/4 | 18.9553% | 22.0 | 5-23 |
| markov_head.rnn_proj.weight | 1/1 | 17.3069% | 109 | - |
| mlp_sconv.weight | 24/24 | 16.8928% | - | 0-23 |
| mlp.experts.w2_weight_amax | 20/20 | 13.7852% | - | 0-19 |
| attn.rel_logits_proj.proj | 24/24 | 13.6396% | 12.0 | 0-23 |
| mlp.experts.w13_weight_amax | 20/20 | 12.7719% | - | 0-19 |
| model.llm.unembed.weight | 1/1 | 12.5347% | 79 | - |
| q_input_norm.weight | 4/4 | 11.3503% | - | 5-23 |
| attn_norm.weight | 20/20 | 11.2224% | - | 0-22 |
| attn.v_sconv.static_w | 4/4 | 11.0475% | 3.0 | 5-23 |
| attn_sconv.weight | 24/24 | 10.5835% | - | 0-23 |
| attn.v_sconv.weight | 20/20 | 10.2259% | - | 0-22 |
| attn.k_sconv.weight | 20/20 | 9.6743% | - | 0-22 |
| attn.k_sconv.static_w | 4/4 | 9.0433% | 3.0 | 5-23 |
| attn.q_l2_clip.scale | 24/24 | 8.9787% | 12.0 | 0-23 |
| v_input_norm.weight | 4/4 | 7.7731% | - | 5-23 |
| k_input_norm.weight | 4/4 | 7.7350% | - | 5-23 |
| attn.rel_l2_clip.scale | 24/24 | 7.5950% | 6.0 | 0-23 |
| mlp_norm.weight | 24/24 | 7.3203% | - | 0-23 |
| model.llm.embed_norm.weight | 1/1 | 5.9091% | - | - |
| model.llm.norm.weight | 1/1 | 3.5203% | - | - |
| fuse_weight | 1/1 | 3.2709% | 1 | - |
| mask_embed | 1/1 | 0.4179% | - | - |
| markov_head.markov_w1.weight | 1/1 | 0.1694% | 8 | - |
| self_attn.k_norm_ctx.weight | 3/3 | 0.1297% | - | 0-2 |
| markov_head.rnn_proj.bias | 1/1 | 0.1067% | - | - |
| markov_head.hidden_out.bias | 1/1 | 0.1027% | - | - |
| post_attention_layernorm.weight | 3/3 | 0.0543% | - | 0-2 |
| markov_head.dflare_norm.weight | 1/1 | 0.0487% | - | - |
| self_attn.q_norm.weight | 3/3 | 0.0274% | - | 0-2 |
| norm.weight | 1/1 | 0.0136% | - | - |
| dflare_norm.weight | 3/3 | 0.0135% | - | 0-2 |
| self_attn.k_norm.weight | 3/3 | 0.0123% | - | 0-2 |
| input_layernorm.weight | 3/3 | 0.0093% | - | 0-2 |
| mlp.experts.w13_weight_outer_scale_denominator | 0/20 | 0.0000% | - | - |
| mlp.experts.w2_weight_outer_scale_denominator | 0/20 | 0.0000% | - | - |
| mlp.gate.bias | 0/24 | 0.0000% | - | - |

"Untouched" means unchanged in the sampled rows; a full `delta_stats` settles it.

## Closest studied models (Spearman of where they change)

- nyx_rp (role-play LoRA (control)): 0.95
- wemm_embed (embedding model (control)): 0.95
- dsv4_distill (reasoning distillation, LoRA-like): 0.94
- mimo (reasoning distillation, full): 0.91
- angry_claudius (degradation (control)): 0.85

## Outside the weights (config, tokenizer, chat template)

- config changes: dtype, text_config.loop_config.is_varloop
- files only in base: -; only in model: -; byte-identical: generation_config.json, tokenizer.json, tokenizer_config.json, special_tokens_map.json, chat_template.jinja
- config: 2 real changes, 0 cosmetic (library version, moved keys, absent vs None)
- tokenizer: vocab same, merges same, normalizer same, pre-tokenizer same, decoder same

| script | same ids | tokens base -> model |
|---|---|---|
| english | yes | 15 -> 15 |
| spanish | yes | 20 -> 20 |
| code | yes | 24 -> 24 |
| math | yes | 27 -> 27 |
| chinese | yes | 9 -> 9 |
| japanese | yes | 15 -> 15 |
| korean | yes | 11 -> 11 |
| russian | yes | 16 -> 16 |
| vietnamese | yes | 8 -> 8 |
| hindi | yes | 7 -> 7 |
| bengali | yes | 8 -> 8 |
| thai | yes | 12 -> 12 |
| arabic_diacritics | yes | 15 -> 15 |
| emoji | yes | 8 -> 8 |

- chat template: same

## What is usable, and how

- Diffuse full fine-tune: rank-one ops cannot reproduce it. Candidate for `subspace_transfer` along the residual directions that improved models share (findings F7, F12, F14); a transfer must beat a random subspace of the same size before it counts (plan H4, not yet run).
- Closest studied model by where it changes: nyx_rp (role-play LoRA (control)), Spearman 0.95.

