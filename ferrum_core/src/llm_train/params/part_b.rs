use super::*;

pub(in super::super) fn param_data_ref(model: &LlamaModel) -> Vec<&[f32]> {
    let mut v: Vec<&[f32]> = vec![&model.tok_emb];
    for b in &model.blocks {
        v.push(&b.attn_norm.weight);
        v.push(&b.attn.wq.weight.data);
        v.push(bias_ref(&b.attn.wq));
        v.push(&b.attn.wk.weight.data);
        v.push(bias_ref(&b.attn.wk));
        v.push(&b.attn.wv.weight.data);
        v.push(bias_ref(&b.attn.wv));
        v.push(&b.attn.wo.weight.data);
        v.push(bias_ref(&b.attn.wo));
        v.push(&b.ffn_norm.weight);
        v.push(&b.ffn.gate.weight.data);
        v.push(bias_ref(&b.ffn.gate));
        v.push(&b.ffn.up.weight.data);
        v.push(bias_ref(&b.ffn.up));
        v.push(&b.ffn.down.weight.data);
        v.push(bias_ref(&b.ffn.down));
    }
    v.push(&model.final_norm.weight);
    v.push(if model.tied_head {
        &[]
    } else {
        &model.lm_head.weight.data
    });
    v.push(bias_ref(&model.lm_head));
    v
}

pub(in super::super) fn param_data_mut(model: &mut LlamaModel) -> Vec<&mut [f32]> {
    let mut v: Vec<&mut [f32]> = vec![&mut model.tok_emb];
    for b in &mut model.blocks {
        v.push(&mut b.attn_norm.weight);
        v.extend(wb_mut(&mut b.attn.wq, false));
        v.extend(wb_mut(&mut b.attn.wk, false));
        v.extend(wb_mut(&mut b.attn.wv, false));
        v.extend(wb_mut(&mut b.attn.wo, false));
        v.push(&mut b.ffn_norm.weight);
        v.extend(wb_mut(&mut b.ffn.gate, false));
        v.extend(wb_mut(&mut b.ffn.up, false));
        v.extend(wb_mut(&mut b.ffn.down, false));
    }
    v.push(&mut model.final_norm.weight);
    v.extend(wb_mut(&mut model.lm_head, model.tied_head));
    v
}
