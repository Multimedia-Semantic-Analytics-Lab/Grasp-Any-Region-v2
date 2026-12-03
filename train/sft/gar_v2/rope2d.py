import itertools
from typing import Optional

import torch


def get_rope_index_35(
    spatial_merge_size: Optional[int] = 2,
    input_ids: torch.LongTensor | None = None,
    mm_token_type_ids: torch.IntTensor | None = None,
    image_grid_thw: torch.LongTensor | None = None,
    video_grid_thw: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Qwen3.5 3D RoPE position ids from modality token spans.

    This mirrors the helper used by the original GAR training plugin. The
    model can compute these internally, but precomputing them keeps the wrapper
    path aligned with the reference GAR implementation.
    """

    def get_vision_position_ids(
        start_position: int,
        grid_thw: list[int] | torch.Tensor,
        temp_merge_size: int = 1,
        spatial_merge_size: int = 1,
        time_interval: int = 1,
        device: str | torch.device | None = None,
    ):
        llm_grid_t, llm_grid_h, llm_grid_w = (
            grid_thw[0].item() // temp_merge_size,
            grid_thw[1].item() // spatial_merge_size,
            grid_thw[2].item() // spatial_merge_size,
        )

        position_temporal = torch.arange(llm_grid_t, device=device) * time_interval
        position_width = torch.arange(llm_grid_w, device=device) + start_position
        position_height = torch.arange(llm_grid_h, device=device) + start_position

        position_width = position_width.repeat(llm_grid_h * llm_grid_t)
        position_height = position_height.repeat_interleave(llm_grid_w).repeat(llm_grid_t)
        position_temporal = position_temporal.repeat_interleave(llm_grid_h * llm_grid_w) + start_position
        return torch.stack([position_temporal, position_height, position_width], dim=0)

    if input_ids is None or mm_token_type_ids is None:
        raise ValueError("input_ids and mm_token_type_ids are required to compute Qwen3.5 RoPE ids.")

    if video_grid_thw is not None:
        video_grid_thw = torch.repeat_interleave(video_grid_thw, video_grid_thw[:, 0], dim=0)
        video_grid_thw[:, 0] = 1

    position_ids = torch.zeros(
        3,
        input_ids.shape[0],
        input_ids.shape[1],
        dtype=input_ids.dtype,
        device=input_ids.device,
    )
    grid_iters = {
        1: iter(image_grid_thw) if image_grid_thw is not None else None,
        2: iter(video_grid_thw) if video_grid_thw is not None else None,
    }
    mrope_position_deltas = []

    for batch_idx, current_input_ids in enumerate(input_ids):
        input_token_type = mm_token_type_ids[batch_idx]
        if attention_mask is not None:
            valid_mask = attention_mask[batch_idx].bool()
            current_input_ids = current_input_ids[valid_mask]
            input_token_type = input_token_type[valid_mask]
        else:
            valid_mask = None

        input_type_group = []
        for key, group in itertools.groupby(enumerate(input_token_type.tolist()), lambda item: item[1]):
            group = list(group)
            input_type_group.append((key, group[0][0], group[-1][0] + 1))

        current_pos = 0
        llm_pos_ids_list = []
        for modality_type, start_idx, end_idx in input_type_group:
            if modality_type == 0:
                text_len = end_idx - start_idx
                llm_pos_ids_list.append(
                    torch.arange(text_len, device=input_ids.device).view(1, -1).expand(3, -1) + current_pos
                )
                current_pos += text_len
            else:
                grid_iter = grid_iters.get(modality_type)
                if grid_iter is None:
                    raise ValueError(f"Missing grid_thw for modality type {modality_type}.")
                grid_thw = next(grid_iter)
                llm_pos_ids_list.append(
                    get_vision_position_ids(current_pos, grid_thw, 1, spatial_merge_size, device=input_ids.device)
                )
                current_pos += max(grid_thw[1], grid_thw[2]) // spatial_merge_size

        llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
        if valid_mask is not None:
            position_ids[:, batch_idx, valid_mask] = llm_positions.to(position_ids.device)
        else:
            position_ids[:, batch_idx] = llm_positions.to(position_ids.device)
        mrope_position_deltas.append(llm_positions.max() + 1 - len(current_input_ids))

    mrope_position_deltas = torch.tensor(mrope_position_deltas, device=input_ids.device).unsqueeze(1)
    return position_ids, mrope_position_deltas
