"""Transcription of Fast_dLLM_QwenForCausalLM.generate() for batch size 1, temperature 0,
use_block_cache=False, no scores or hidden states.

Source: Efficient-Large-Model/Fast_dLLM_v2_1.5B, revision 25093b6f63300adfd57f72145083c8a528fe4f16,
modeling.py L653-822 plus sample_with_top_p (temperature == 0 branch). Only `self` became `model`
and the model-specific defaults became arguments. Keep it verbatim: it is the oracle.

Original code by the Fast-dLLM v2 authors (NVIDIA), Apache License 2.0. Apache-2.0 section 4: the
license text is redistributed next to this file as tests/support/LICENSE-FastDLLM.
"""

import torch


def official_generate(
    model,
    input_ids,
    max_new_tokens,
    threshold,
    *,
    mask_id,
    stop_token,
    block_size=32,
    small_block_size=8,
):
    num_blocks = max_new_tokens // block_size
    original_input_length = input_ids.shape[1]

    if input_ids.shape[1] > block_size:
        output = model.forward(
            input_ids=input_ids[:, : (input_ids.shape[1] // block_size * block_size)],
            use_cache=True,
            update_past_key_values=True,
            block_size=block_size,
        )
        logits, past_key_values = output.logits, output.past_key_values

        if input_ids.shape[1] % block_size == 0:
            next_token = logits[:, -1:, :].argmax(dim=-1)
            input_ids = torch.cat([input_ids, next_token], dim=1)
    else:
        past_key_values = None

    num_small_blocks = block_size // small_block_size

    for _block_idx in range(num_blocks):
        if stop_token in input_ids[:, original_input_length:]:
            break
        prompt_length = input_ids.shape[1]
        x_init = mask_id * torch.ones(
            (input_ids.shape[0], block_size - prompt_length % block_size),
            device=input_ids.device,
            dtype=torch.long,
        )
        x_init = torch.cat([input_ids, x_init], dim=1)

        x_t = x_init.clone()

        while True:
            if stop_token in x_t[:, prompt_length:]:
                stop_token_idx = (x_t[:, prompt_length:] == stop_token).nonzero()[0][1]
                if (x_t[:, prompt_length : prompt_length + stop_token_idx] == mask_id).sum() == 0:
                    break
            mask_idx = x_t[:, -block_size:] == mask_id

            if mask_idx.sum() == 0:
                output = model.forward(
                    input_ids=x_t[:, -block_size:],
                    use_cache=True,
                    past_key_values=past_key_values,
                    update_past_key_values=True,
                    block_size=block_size,
                )
                logits, past_key_values = output.logits, output.past_key_values
                next_token = logits[:, -1:, :].argmax(dim=-1)
                x_t = torch.cat([x_t, next_token], dim=1)
                break

            for small_block_idx in range(num_small_blocks):
                small_block_start_idx = small_block_idx * small_block_size
                small_block_end_idx = small_block_start_idx + small_block_size

                start = -block_size + small_block_start_idx
                end = (
                    None if block_size == small_block_end_idx else -block_size + small_block_end_idx
                )

                while True:
                    mask_idx = x_t[:, -block_size:] == mask_id
                    if mask_idx[:, start:end].sum() == 0:
                        break
                    if stop_token in x_t[:, prompt_length:]:
                        stop_token_idx = (x_t[:, prompt_length:] == stop_token).nonzero()[0][1]
                        if (
                            x_t[:, prompt_length : prompt_length + stop_token_idx] == mask_id
                        ).sum() == 0:
                            break

                    output = model.forward(
                        input_ids=x_t[:, -block_size:],
                        use_cache=True,
                        past_key_values=past_key_values,
                        update_past_key_values=False,
                    )
                    logits = output.logits
                    logits = torch.cat([logits[:, :1, :], logits[:, :-1, :]], dim=1)
                    logits = logits[:, start:end]

                    p_1t = torch.softmax(logits, dim=-1)
                    x_1 = p_1t.argmax(dim=-1)
                    x1_p = torch.squeeze(
                        torch.gather(p_1t, dim=-1, index=torch.unsqueeze(x_1, -1)), -1
                    )
                    x1_p = torch.where(mask_idx[:, start:end], x1_p, -torch.inf)

                    unmask_idx = x1_p > threshold
                    max_prob_idx = x1_p.argmax(dim=-1)
                    unmask_idx[torch.arange(x_1.shape[0]), max_prob_idx] = True
                    unmask_idx = unmask_idx & mask_idx[:, start:end]

                    x_t[:, start:end][unmask_idx] = x_1[unmask_idx]

        input_ids = x_t

    if stop_token in input_ids[:, original_input_length:]:
        stop_token_idx = (input_ids[:, original_input_length:] == stop_token).nonzero()[0][1]
        input_ids = input_ids[:, : stop_token_idx + original_input_length + 1]

    return input_ids
