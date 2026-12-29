# Copyright (c) OpenMMLab. All rights reserved.
import asyncio
from dataclasses import dataclass, fields
from typing import Any

import numpy as np
import torch

from lmdeploy.messages import LogitsProcessor
from lmdeploy.pytorch import envs
from lmdeploy.pytorch.devices import is_ascend

from ..messages import SchedulerSequence
from .guided_process import GuidedDecodingManager


def _process_temperature_(scores: torch.Tensor, temperature: torch.Tensor):
    """Process temperature."""
    temperature = temperature.to(scores.dtype)
    scores.div_(temperature[:, None])
    return scores


def _process_bad_words_(scores: torch.Tensor,
                        bad_words: torch.Tensor,
                        mask: torch.Tensor,
                        filter_value: float = -float('inf'),
                        all_valid: bool = False):
    """Apply bad-word filtering to token scores.

    This function updates ``scores`` in place by setting the scores of
    "bad" token indices to ``filter_value``.
    Args:
        scores (torch.Tensor): A tensor of shape ``[batch_size, vocab_size]``
            containing the logits or scores for each token in the vocabulary.
        bad_words (torch.Tensor): A tensor of shape
            ``[batch_size, num_bad_words]`` containing token indices that
            should be suppressed. Invalid or masked positions may contain
            negative values; these entries are ignored and not used as
            indices into ``scores``.
        mask (torch.Tensor): A boolean tensor with the same shape as
            ``bad_words``. Positions with ``True`` indicate that the
            corresponding entry in ``bad_words`` is a valid bad-word index
            that should be filtered. Positions with ``False`` are treated as
            invalid/masked and are not applied to ``scores``.
        filter_value (float, optional): The value to assign to the scores of
            bad-word tokens. Defaults to ``-float('inf')``.
        all_valid (bool, optional): Whether every entry in ``bad_words`` is
            guaranteed valid and requires no padding mask. Defaults to
            ``False``.
    Returns:
        torch.Tensor: The ``scores`` tensor after bad-word filtering has
        been applied.
    """
    if is_ascend():
        from lmdeploy.pytorch.backends.ascend.logits import _process_bad_words_ as ascend_bad_words
        return ascend_bad_words(scores, bad_words, mask, filter_value)
    if all_valid:
        scores.scatter_(1, bad_words, filter_value)
        return scores
    # invalid badwords might be negative
    valid_bad_words = bad_words.where(mask, 0)
    # Padding aliases token zero. Reduce using +inf as the neutral value
    # so padding can never undo a real suppression at the same index.
    if filter_value == -float('inf'):
        values = torch.where(mask, scores.new_full((), filter_value), scores.new_full((), float('inf')))
        scores.scatter_reduce_(1, valid_bad_words, values, reduce='amin', include_self=True)
    else:
        blocked = torch.zeros_like(scores, dtype=torch.bool)
        blocked.scatter_reduce_(1, valid_bad_words, mask, reduce='amax', include_self=True)
        scores.masked_fill_(blocked, filter_value)
    return scores


def _process_repetition_penalty_(scores: torch.Tensor, input_ids: torch.Tensor, penalty: torch.Tensor):
    """Process repetition penalty."""
    if input_ids.size(1) == 0:
        return scores
    # Redirect left padding to a real token in the same row: duplicate writes then
    # agree even when the tokenizer pad ID itself appears in valid history.
    last = input_ids[:, -1:]
    input_ids = torch.where(input_ids >= 0, input_ids, last.clamp_min(0))
    penalty = torch.where(last[:, 0] >= 0, penalty.to(scores.dtype), 1.)
    score = torch.gather(scores, 1, input_ids)
    score = torch.where(score < 0, score * penalty[:, None], score / penalty[:, None])
    scores.scatter_(1, input_ids, score)
    return scores


def _filter_topk_sorted_(scores: torch.Tensor, topk: torch.LongTensor, filter_value: float = -float('inf')):
    """Filter topk on sorted scores."""
    filter_value = -float('inf')
    num_tokens = scores.size(1)
    token_idx = torch.arange(num_tokens, device=scores.device)
    mask = token_idx[None, :] >= topk[:, None]
    scores.masked_fill_(mask, filter_value)
    return scores


def _filter_topp_sorted_(scores: torch.Tensor, topp: torch.Tensor, filter_value: float = -float('inf'),
                         max_top_k: int = 0):
    """Filter topp on sorted scores."""
    from lmdeploy.pytorch.backends.cuda.batch_invariant import is_batch_invariant_policy_enabled
    invariant = is_batch_invariant_policy_enabled()
    if invariant and scores.is_cuda:
        from lmdeploy.pytorch.kernels.cuda.fixed_cumsum import filter_top_p_sorted_
        # Top-k has already masked the tail; its unnormalized mass is zero.
        active = scores[:, :max_top_k] if 0 < max_top_k < scores.size(1) else scores
        filter_top_p_sorted_(active, topp, filter_value)
        return scores
    softmax_scores = scores.softmax(-1, dtype=torch.float32)
    mask = (softmax_scores.cumsum(1) - softmax_scores) > topp.to(softmax_scores.dtype)[:, None]
    if invariant:
        mask &= topp[:, None] < 1.0
    mask[:, 0] = False  # keep at least one
    scores.masked_fill_(mask, filter_value)
    return scores


def _filter_minp_sorted_(scores: torch.Tensor, minp: torch.Tensor, filter_value: float = -float('inf')):
    """Filter minp on sorted scores."""
    from lmdeploy.pytorch.backends.cuda.batch_invariant import is_batch_invariant_policy_enabled
    invariant = is_batch_invariant_policy_enabled()
    softmax_scores = scores.softmax(-1, dtype=torch.float32)
    if invariant:
        top_probs = softmax_scores[:, :1]
    else:
        top_probs, _ = softmax_scores.max(dim=-1, keepdim=True)
    scaled_min_p = minp.to(softmax_scores.dtype).unsqueeze(dim=1) * top_probs
    mask = softmax_scores < scaled_min_p
    scores.masked_fill_(mask, filter_value)
    return scores


def _compact_history(history: torch.Tensor, target_width: int) -> torch.Tensor:
    """Right-align the last valid tokens without synchronizing to size the
    result."""
    valid = history >= 0
    rank = valid.flip(1).cumsum(1).flip(1)
    keep = valid & (rank <= target_width)
    # Every discarded entry writes the same sentinel to the dropped column.
    dest = torch.where(keep, target_width - rank, target_width)
    scratch = history.new_full((history.size(0), target_width + 1), -1)
    scratch.scatter_(1, dest, history.masked_fill(~keep, -1))
    return scratch[:, :target_width]


def _legacy_ngram(
    token_ids: torch.Tensor,
    n: torch.Tensor | None,
    threshold: torch.Tensor,
    max_n: int,
    max_window_size: int,
):
    """Match the last n committed tokens exactly, ignoring padding anywhere.

    Keep one column per possible window end for mixed n. For a uniform window, omit the first n-1 columns as in a valid
    convolution.
    """
    batch, length = token_ids.shape
    width = min(length, max_window_size) if max_window_size > 0 else length
    if width == 0 or max_n <= 0 or (n is None and width < max_n):
        empty = token_ids.new_zeros((batch, 0), dtype=torch.bool)
        return empty, empty.new_zeros(batch)

    batch_size, seq_len = token_ids.size()
    if min(seq_len, max_window_size) < max_n:
        # Not enough tokens to form a single n-gram
        matched_mask = torch.zeros((batch_size, 0), dtype=torch.bool, device=token_ids.device)
        found = torch.zeros((batch_size, ), dtype=torch.bool, device=token_ids.device)
        return matched_mask, found
    # token_ids could be 0, so we add 2 to avoid div 0
    token_ids = (token_ids + 2).to(torch.float32).log2()

    # Trim to max_window_size
    if seq_len >= max_window_size:
        token_ids = token_ids[:, -max_window_size:]
    max_window_size = token_ids.size(1)

    # normalize ids
    # we would set n=None if n shared same value. Read lmdeploy/pytorch/strategies/ar/sampling.py for more details
    same_n = n is None
    norm = token_ids[:, -max_n:]
    if not same_n:
        # fill 0 for n < max_n
        mask = torch.arange(max_n, device=token_ids.device).unsqueeze(0) >= (max_n - n.unsqueeze(1))
        norm = norm * mask.to(torch.float32)
    norm = norm.norm(2, dim=-1, keepdim=True)
    normed_ids = token_ids / norm

    # concate p1 and p2 so we can check distance and vector in one conv1d
    normed_n_ids = normed_ids[:, -max_n:]
    normed_ids_p2 = normed_ids * normed_ids
    ones_ids = torch.ones_like(normed_n_ids)
    if not same_n:
        # fill 0 for n < max_n
        normed_n_ids = normed_n_ids * mask.to(torch.float32)
        ones_ids = ones_ids * mask.to(torch.float32)
    normed_ids = torch.cat([normed_ids, normed_ids_p2], dim=0)
    normed_n_ids = torch.cat([normed_n_ids, ones_ids], dim=0)

    # check cos distance & check vector length
    match_norm = torch.conv1d(normed_ids.unsqueeze(0), normed_n_ids.unsqueeze(1), groups=batch_size * 2)[0]
    match_norm, match_ones = match_norm.chunk(2, dim=0)

    # both match result should be close to 1
    one_tensor = _ngram_one(dtype=match_norm.dtype, device=match_norm.device, fill=1)
    matched_mask = match_norm.isclose(one_tensor) & match_ones.isclose(one_tensor)

    # threshold
    count = matched_mask.sum(-1)
    found = (count >= threshold) & (threshold > 0)

    return matched_mask, found


def ngram(
    token_ids: torch.Tensor,
    n: torch.Tensor | None,
    threshold: torch.Tensor,
    max_n: int,
    max_window_size: int,
):
    """Count exact matches of each row's valid suffix, indexed by window
    end."""
    from lmdeploy.pytorch.backends.cuda.batch_invariant import is_batch_invariant_policy_enabled
    if not is_batch_invariant_policy_enabled():
        return _legacy_ngram(token_ids, n, threshold, max_n, max_window_size)
    ids = token_ids[:, -max_window_size:]
    width = min(max_n, ids.size(1))
    if width == 0:
        matches = ids.new_zeros(ids.shape, dtype=torch.bool)
        return matches, torch.zeros_like(threshold, dtype=torch.bool)
    lengths = torch.full_like(threshold, max_n) if n is None else n
    windows = torch.nn.functional.pad(ids, (width - 1, 0), value=-1).unfold(1, width, 1)
    suffix = ids[:, None, -width:]
    matches = ((lengths > 0) & (lengths <= width))[:, None].expand_as(ids).clone()
    # Bound temporary memory for unusually large n; unfold itself is a view.
    for start in range(0, width, 32):
        end = min(start + 32, width)
        target = suffix[:, :, start:end]
        offset = torch.arange(start, end, device=ids.device)
        ignore = offset < (width - lengths[:, None])
        equal = (target >= 0) & (windows[:, :, start:end] == target)
        matches &= (equal | ignore[:, None, :]).all(-1)
    return matches, (threshold > 0) & (matches.sum(-1) >= threshold)


def _filter_repetition_ngram_(
    scores: torch.Tensor,
    stop_words: torch.Tensor,
    generated_ids: torch.Tensor,
    n: torch.Tensor | None,
    threshold: torch.Tensor,
    max_n: int,
    max_ngram_window_size: int,
    num_ignore_eos: torch.Tensor | None = None,
):
    """Filter ngram.

    if generated ngram found, set all scores -inf, and set stop words to 0. We assume that stop words always exist.
    """
    if stop_words is None or stop_words.numel() == 0:
        return scores
    # use first stop words
    _, found = ngram(generated_ids, n, threshold, max_n, max_ngram_window_size)
    stop_words = stop_words[:, 0]
    found &= stop_words >= 0
    if num_ignore_eos is not None:
        # Never force a token the minimum-length filter will immediately mask.
        found &= num_ignore_eos <= 0
    stop_words = stop_words.clamp_min(0)
    # fill all scores -inf
    scores.masked_fill_(found[:, None], -float('inf'))
    # set stop words to 0
    stop_scores = scores.gather(1, stop_words[:, None])
    stop_scores.masked_fill_(found[:, None], 0)
    scores.scatter_(1, stop_words[:, None], stop_scores)
    return scores


def _multinomial_sampling(scores: torch.Tensor,
                          seeds: torch.LongTensor,
                          offsets: torch.LongTensor,
                          indices: torch.LongTensor = None):
    """sampling."""
    from lmdeploy.pytorch.nn.multinomial_sampling import multinomial_sampling
    return multinomial_sampling(scores, seeds, offsets, indices)


SeqList = list[SchedulerSequence]


@dataclass
class SamplingInputsDelta:
    """Per-step sampling history and counters advanced between model
    forwards."""
    num_ignore_eos: torch.Tensor = None
    random_offsets: torch.Tensor = None
    # Only the last emitted window crosses the async host/worker boundary.
    history_start: torch.Tensor | None = None
    emitted: torch.Tensor | None = None
    all_ids: None | torch.Tensor = None
    max_ignore_eos: int | None = None
    generated_ids: torch.Tensor | None = None
    ngram_window: int | None = None


@dataclass
class SamplingInputs:
    """Batch-aligned sampling parameters and request histories consumed by the
    logits processor."""
    temperature: torch.Tensor = None
    bad_words: torch.LongTensor = None
    bad_mask: torch.BoolTensor = None
    stop_words: torch.LongTensor = None
    stop_mask: torch.BoolTensor = None
    repetition_penalty: torch.Tensor = None
    # Raw token-sampling fields. Keep select_sampling_rows in sync.
    top_k: torch.LongTensor = None
    top_p: torch.Tensor = None
    min_p: torch.Tensor = None
    random_seeds: torch.Tensor = None
    random_offsets: torch.Tensor = None
    # Host-side summaries used to route sampling without reading device data.
    max_top_k: int = 1
    has_greedy: bool = False
    min_top_p: float | None = None
    response_formats: list[str, ...] = ()
    logits_processors: list[list[LogitsProcessor]] = None
    max_num_logprobs: None | int = None
    # sorted union of requested candidate ids for input-logprob rows
    logprob_extra_token_ids: None | torch.LongTensor = None
    all_ids: None | torch.Tensor = None
    num_ignore_eos: torch.Tensor = None
    batch_size: int = 0
    session_ctx: None | list[dict[str, Any]] = None
    session_to_cleanup: None | list[int] = None
    # Worker-side identity for speculative proposal rows; immutable within a step loop.
    sequence_ids: torch.LongTensor | None = None
    # for repetition_penalty and ngram
    generated_ids: torch.Tensor | None = None
    generated_ids_cpu: np.ndarray | None = None
    history_lengths: torch.Tensor | None = None  # generated tokens represented by this snapshot
    all_lengths: torch.Tensor | None = None      # valid prompt + generated tokens for callbacks

    # n gram
    repetition_ngram_size: torch.Tensor | None = None
    repetition_ngram_threshold: torch.Tensor | None = None
    max_repetition_ngram_size: int = 0
    bad_words_all_valid: bool = False
    has_ignore_eos: bool = True
    max_ignore_eos: int | None = None
    reuse_static: bool = False
    static_cache_epoch: int = 0

    # max_top_k is zero if ANY row is unbounded. Keep the distinction
    # between [0, 1] (greedy override only) and [0, k>1] across expansion.
    has_random_top_k: bool | None = None

    def __post_init__(self):
        if self.has_random_top_k is None and self.top_k is not None and self.top_k.device.type == 'cpu':
            self.has_random_top_k = any(k > 1 or (k == 1 and not self.has_greedy) for k in self.top_k.tolist())
        if self.min_top_p is None and self.top_p is not None:
            # Direct callers may omit the summary. Be conservative on device.
            self.min_top_p = 0.0
            if self.top_p.device.type == 'cpu' and self.top_p.numel():
                self.min_top_p = float(self.top_p.min())

    def is_unfiltered(self) -> bool:
        """Whether random rows can sample directly in vocabulary order."""
        if self.max_top_k > 0 or self.min_p is not None:
            return False
        if self.top_p is not None and (self.min_top_p is None or self.min_top_p < 1):
            return False
        return self.top_k is None or self.has_random_top_k is False

    def is_pure_greedy(self) -> bool:
        """Return True when sampling reduces to unconstrained argmax."""
        return (
            self.max_top_k == 1
            and (self.max_num_logprobs is None or self.max_num_logprobs < 0)
            and not self.session_to_cleanup
            and not any(self.logits_processors or ())
            and self.repetition_penalty is None
            and self.max_repetition_ngram_size == 0
            and self.bad_words is None
            and (self.stop_words is None
                 or (self.max_ignore_eos is not None and self.max_ignore_eos <= 0)
                 or not self.has_ignore_eos)
            and not any(f is not None for f in self.response_formats or ())
        )

    def select_sampling_rows(self, rows: slice) -> 'SamplingInputs':
        """Select the fields consumed by raw token sampling."""
        start, stop, step = rows.indices(self.batch_size)
        if step <= 0:
            raise ValueError('sampling row selection requires a positive step')

        batch_size = len(range(start, stop, step))
        if start == 0 and step == 1 and batch_size == self.batch_size:
            return self

        rows = slice(start, stop, step)

        def select(value: torch.Tensor | None) -> torch.Tensor | None:
            if value is None:
                return None
            return value[rows]

        return SamplingInputs(
            top_k=select(self.top_k),
            top_p=select(self.top_p),
            min_p=select(self.min_p),
            random_seeds=select(self.random_seeds),
            random_offsets=select(self.random_offsets),
            max_top_k=self.max_top_k,
            min_top_p=self.min_top_p,
            has_random_top_k=self.has_random_top_k,
            has_greedy=self.has_greedy,
            batch_size=batch_size,
            max_ignore_eos=self.max_ignore_eos,
        )

    def to_device(self, device: str, non_blocking: bool = False):
        """To device."""
        if self.reuse_static:
            return self
        out_dict = dict()
        if self.generated_ids is None and self.generated_ids_cpu is not None:
            self.generated_ids = torch.from_numpy(self.generated_ids_cpu.copy())
        for f in fields(self):
            k = f.name
            v = getattr(self, k)
            if isinstance(v, torch.Tensor):
                v = v.to(device, non_blocking=non_blocking)
            out_dict[k] = v

        return SamplingInputs(**out_dict)

    def record_stream(self, stream: torch.cuda.Stream) -> None:
        """Record forward-stream use of tensor fields."""
        if self.reuse_static:
            return
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, torch.Tensor) and value.is_cuda:
                value.record_stream(stream)

    def get_delta(self) -> SamplingInputsDelta:
        """Get delta."""
        return SamplingInputsDelta(
            num_ignore_eos=self.num_ignore_eos,
            random_offsets=self.random_offsets,
            history_start=self.history_lengths,
            max_ignore_eos=self.max_ignore_eos,
        )

    def append_history(self, tokens: torch.Tensor, start: torch.Tensor, count: torch.Tensor):
        """Append tokens[row, start:start+count] to right-aligned request
        histories."""
        def append(history):
            width = history.size(1)
            col = torch.arange(width + tokens.size(1), device=tokens.device)
            src = col + count[:, None] - tokens.size(1)
            src = torch.where(src >= width, src + start[:, None], src)
            return torch.cat((history, tokens), 1).gather(1, src.clamp_min(0)).masked_fill_(src < 0, -1)

        if self.generated_ids is not None:
            self.generated_ids = append(self.generated_ids)
        if self.all_ids is not None:
            self.all_ids = append(self.all_ids)
            if self.all_lengths is not None:
                self.all_lengths = self.all_lengths + count

    def update_delta(self, delta: SamplingInputsDelta):
        """Reconcile a fresh scheduler snapshot with the previous worker
        output.""" 
        if delta.num_ignore_eos is not None:
            self.num_ignore_eos = delta.num_ignore_eos
        if delta.random_offsets is not None:
            self.random_offsets = delta.random_offsets
        if self.history_lengths is not None and delta.emitted is not None:
            # Host can already include the window (e.g. after a prefill interleave).
            # Accepted tokens are a contiguous prefix; rejected slots are -1.
            valid = (delta.emitted >= 0).sum(1)
            start = (self.history_lengths - delta.history_start).clamp_min(0).minimum(valid)
            missing = valid - start
            self.append_history(delta.emitted, start, missing)
            self.history_lengths = self.history_lengths + missing
        if delta.max_ignore_eos is not None:
            self.max_ignore_eos = delta.max_ignore_eos
            self.has_ignore_eos = delta.max_ignore_eos > 0


def _apply_custom_logits_processors(batched_logits_processors, all_ids, logits, all_lengths=None):
    """Expose only this request's actual tokens, including a genuine leading
    pad ID."""
    lengths = None
    for seq_id, processors in enumerate(batched_logits_processors):
        if processors:
            # Python callbacks need exact row lengths. Copy the batch once, only on first use.
            if lengths is None and all_lengths is not None:
                lengths = all_lengths.tolist()
            row = all_ids[seq_id]
            if lengths is not None:
                row = row[row.numel() - lengths[seq_id]:]
            else:
                row = row[row >= 0]
            for processor in processors:
                logits[seq_id] = processor(row, logits[seq_id])
    return logits


def _torch_topk(x: torch.Tensor, k: int, dim: int = -1, largest: bool = True, sorted: bool = True):
    if k == 1:
        # torch.topk would not fallback to torch.max/torch.min automatically
        if largest:
            return torch.max(x, dim=dim, keepdim=True)
        else:
            return torch.min(x, dim=dim, keepdim=True)
    else:
        return torch.topk(x, k, dim=dim, largest=largest, sorted=sorted)


def _threshold_top_logprobs(scores: torch.Tensor, k: int):
    """Select the smallest IDs at the cutoff; sort at most 2*k candidates per
    row."""
    rows, vocab = scores.shape
    token_ids = torch.arange(vocab, device=scores.device, dtype=torch.int32)
    result = scores.new_empty((rows, k))
    indices = scores.new_empty((rows, k), dtype=torch.long)
    block_rows = min(32, max(1, (8 << 20) // vocab))
    for start in range(0, rows, block_rows):
        block = scores[start:start + block_rows]
        values, ids = block.topk(k)
        cutoff = values[:, -1:]

        def tied(x):
            return (x == cutoff) | (x.isnan() & cutoff.isnan())

        # Strictly higher scores are all present in topk, but the cutoff plateau
        # can be arbitrarily wide. Pick its k smallest IDs without sorting vocab.
        boundary = torch.where(tied(block), token_ids, vocab).topk(k, largest=False, sorted=False).values
        pool = torch.cat((ids.masked_fill(tied(values), vocab), boundary), 1).sort(1).values
        candidates = block.gather(1, pool.clamp_max(vocab - 1)).masked_fill_(pool == vocab, -float('inf'))
        # Pool is in ID order; invalid slots sort last even when cutoff is -inf.
        order = torch.argsort(candidates, dim=1, descending=True, stable=True)[:, :k]
        best = pool.gather(1, order)
        indices[start:start + block_rows] = best
        result[start:start + block_rows] = block.gather(1, best)
    return result, indices


def _top_logprobs(scores: torch.Tensor, k: int):
    """Rank returned BI candidates by score descending, then token ID
    ascending."""
    from lmdeploy.pytorch.backends.cuda.batch_invariant import is_batch_invariant_policy_enabled
    if k <= 1 or not is_batch_invariant_policy_enabled():
        return _torch_topk(scores, k)
    # Large input-scoring batches benefit; small decode batches keep the cheaper sort.
    if (scores.is_cuda and scores.dtype == torch.float32 and scores.size(0) >= 16
            and scores.size(1) >= 131072 and k <= 10):
        return _threshold_top_logprobs(scores, k)
    # Input scoring can have thousands of token rows. Bound full-vocabulary
    # sort temporaries instead of keeping an int64 permutation for every row.
    rows_per_block = max(1, (1 << 20) // max(1, scores.size(-1)))
    if scores.size(0) <= rows_per_block:
        values, indices = torch.sort(scores, dim=-1, descending=True, stable=True)
        return values.narrow(-1, 0, k), indices.narrow(-1, 0, k)
    values = scores.new_empty((scores.size(0), k))
    indices = scores.new_empty(values.shape, dtype=torch.long)
    for start in range(0, scores.size(0), rows_per_block):
        block = scores[start:start + rows_per_block]
        order = torch.argsort(block, dim=-1, descending=True, stable=True).narrow(-1, 0, k)
        indices[start:start + rows_per_block] = order
        values[start:start + rows_per_block] = block.gather(-1, order)
    return values, indices


class FusedLogitsProcessor:
    """Custom logits processor."""

    def __init__(
        self,
        sampling_inputs: SamplingInputs,
        logprobs_mode: None | str = None,
        guided_decoding_manager: None | GuidedDecodingManager = None,
    ):
        self.sampling_inputs: SamplingInputs = sampling_inputs
        self.logprobs_mode = logprobs_mode
        self.guided_decoding_manager = guided_decoding_manager
        self._prefiltered_sorted: tuple[torch.Tensor, torch.Tensor] | None = None
        self._pre_temp_scores: torch.Tensor | None = None
        if sampling_inputs.session_to_cleanup:
            self.cleanup_sessions(sampling_inputs.session_to_cleanup)

        if self.guided_decoding_manager:
            self.guided_processors = self.guided_decoding_manager.get_processors(sampling_inputs.session_ctx,
                                                                                 sampling_inputs.response_formats)
        else:
            self.guided_processors = {}

    async def _wait_stream_once(self):
        """Wait stream once."""
        stream = torch.cuda.current_stream()
        if not stream.query():
            await asyncio.sleep(0)

    def _fill_guided_bitmask(self, guided_bitmask: torch.Tensor):
        guided_bitmask.data.fill_(-1)
        for i, processor in self.guided_processors.items():
            if not self.guided_decoding_manager.is_terminated(processor):
                self.guided_decoding_manager.fill_bitmap(processor, guided_bitmask, i)

    def _accept_guided_tokens(self, next_token_ids: torch.Tensor, ready_event: torch.cuda.Event | None):
        if ready_event is not None:
            ready_event.synchronize()
        cpu_result = next_token_ids.tolist()
        for i, processor in self.guided_processors.items():
            if self.guided_decoding_manager.is_terminated(processor):
                continue
            token = cpu_result[i]
            self.guided_decoding_manager.accept_token(processor, int(token))

    async def accept_guided_tokens(self, next_token_ids: torch.Tensor):
        """Advance active guided-decoding processors with the tokens actually
        selected."""
        if self.guided_decoding_manager and self.guided_processors:
            ready_event = None
            if next_token_ids.is_cuda:
                # Sampling runs on the forward stream, while to_thread uses a
                # different thread-local CUDA stream. Preserve that dependency.
                ready_event = torch.cuda.Event()
                ready_event.record()
            await asyncio.to_thread(self._accept_guided_tokens, next_token_ids, ready_event)

    async def __call__(self,
                       scores: torch.Tensor,
                       *,
                       apply_custom_processors: bool = True,
                       return_filtered: bool = False,
                       defer_processed_logprobs: bool = False) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Process scores and optionally retain raw logits or logprobs.

        Non-final AR prefill chunks still need the internal sampling result, but user callbacks may advance state on
        every invocation. When ``return_filtered`` is True and ``logprobs_mode == 'processed_logprobs'`` with
        ``max_num_logprobs >= 0``, return the single-pass FP32-filtered scores alongside their normalized logprobs so
        speculative verification can reuse the exact same distribution without sorting twice. When
        ``defer_processed_logprobs`` is True, keep FP32 temperature scaling active for ``processed_logprobs`` while
        skipping the final filtering/log-softmax step so callers can apply a grammar bitmask first.
        """
        self._pre_temp_scores = None
        num_logprobs = self.sampling_inputs.max_num_logprobs
        # get raw logprobs
        if num_logprobs is None or num_logprobs < 0:
            logprobs = None
        else:
            if self.logprobs_mode == 'raw_logits':
                logprobs = scores.clone()
            elif self.logprobs_mode == 'raw_logprobs':
                logprobs = scores.log_softmax(dim=-1)
            else:
                logprobs = None

        sampling_inputs = self.sampling_inputs
        all_ids = sampling_inputs.all_ids
        custom_logits_processors = self.sampling_inputs.logits_processors
        if self.guided_decoding_manager and self.guided_processors:
            if not hasattr(self, 'guided_bitmask'):
                self.guided_bitmask = self.guided_decoding_manager.allocate_batched_bitmap(len(scores))

            assert self.guided_bitmask is not None
            guided_bitmask = self.guided_bitmask

            await self._wait_stream_once()
            await asyncio.to_thread(self._fill_guided_bitmask, guided_bitmask)
            self.guided_decoding_manager.apply_batched_bitmap(scores, guided_bitmask)

        if apply_custom_processors and any(custom_logits_processors or ()):
            await self._wait_stream_once()
            scores = _apply_custom_logits_processors(custom_logits_processors, all_ids, scores,
                                                     sampling_inputs.all_lengths)

        repetition_penalty = sampling_inputs.repetition_penalty
        if repetition_penalty is not None:
            generated_ids = sampling_inputs.generated_ids
            scores = _process_repetition_penalty_(scores, generated_ids, repetition_penalty)

        if sampling_inputs.max_repetition_ngram_size > 0:
            generated_ids = sampling_inputs.generated_ids
            assert generated_ids is not None
            assert sampling_inputs.repetition_ngram_threshold is not None
            max_repetition_ngram_window_size = envs.repetition_window_size
            scores = _filter_repetition_ngram_(
                scores,
                sampling_inputs.stop_words,
                generated_ids,
                sampling_inputs.repetition_ngram_size,
                sampling_inputs.repetition_ngram_threshold,
                sampling_inputs.max_repetition_ngram_size,
                max_repetition_ngram_window_size,
                sampling_inputs.num_ignore_eos,
            )

        want_processed_logprobs = (
            num_logprobs is not None and num_logprobs >= 0 and self.logprobs_mode == 'processed_logprobs'
        )
        temperature = sampling_inputs.temperature
        if temperature is not None:
            if not want_processed_logprobs and sampling_inputs.max_top_k == 1 and sampling_inputs.top_k is None:
                # Pure greedy rows without processed_logprobs only depend on argmax;
                # skip division to avoid FP32 allocation and extreme low-temperature saturation.
                pass
            else:
                if want_processed_logprobs and (sampling_inputs.max_top_k == 1 or sampling_inputs.has_greedy):
                    self._pre_temp_scores = scores.clone()
                if scores.dtype in (torch.float16, torch.bfloat16):
                    scores = scores.float()
                if not want_processed_logprobs and sampling_inputs.top_k is not None:
                    top_k = sampling_inputs.top_k
                    if top_k.device != temperature.device:
                        top_k = top_k.to(device=temperature.device)
                    effective_temperature = torch.where(top_k == 1, torch.ones_like(temperature), temperature)
                    scores = _process_temperature_(scores, effective_temperature)
                else:
                    scores = _process_temperature_(scores, temperature)

        bad_words = sampling_inputs.bad_words
        if bad_words is not None:
            bad_mask = sampling_inputs.bad_mask
            scores = _process_bad_words_(scores, bad_words, bad_mask,
                                         all_valid=sampling_inputs.bad_words_all_valid)

        stop_words = sampling_inputs.stop_words
        if stop_words is not None and sampling_inputs.has_ignore_eos and (
                sampling_inputs.max_ignore_eos is None or sampling_inputs.max_ignore_eos > 0):
            ignore_eos = sampling_inputs.num_ignore_eos > 0
            stop_mask = sampling_inputs.stop_mask
            stop_mask = torch.where(ignore_eos[:, None], stop_mask, False)
            scores = _process_bad_words_(scores, stop_words, stop_mask)

        if want_processed_logprobs and not defer_processed_logprobs:
            if return_filtered:
                scores, logprobs = self.filter_and_processed_logprobs(scores)
            else:
                logprobs = self.processed_logprobs(scores)
        return scores, logprobs

    def filter_and_processed_logprobs(self, scores: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Filter scores once and return ``(filtered_scores,
        processed_logprobs)``.

        Greedy rows (``top_k == 1``) retain their unmodified ``scores`` so
        argmax tie-breaking matches the all-greedy path. Random rows apply
        ``top_k``/``top_p``/``min_p`` filtering in FP32 and normalize directly
        from that filtered tensor while retaining ``(sorted_scores,
        sorted_indices)`` on ``self._prefiltered_sorted`` for single-pass
        descending-CDF sampling.
        """
        policy = self.sampling_inputs
        filtered = scores
        self._prefiltered_sorted = None
        if policy.max_top_k != 1 and not policy.is_unfiltered():
            sorted_scores, sorted_indices = self._filter_sorted_logits(scores)
            filtered = torch.full_like(scores, -float('inf')).scatter_(1, sorted_indices, sorted_scores)
            if policy.has_greedy:
                filtered = torch.where(policy.top_k[:, None] == 1, scores, filtered)
            self._prefiltered_sorted = (sorted_scores, sorted_indices)
        return filtered, filtered.log_softmax(dim=-1, dtype=torch.float32)

    def processed_logprobs(self, scores: torch.Tensor) -> torch.Tensor:
        """Normalize the target scores consumed by AR and speculative sampling.

        Greedy rows use the scores passed to argmax. Random rows use the distribution after truncation, including top-k,
        top-p and min-p.
        """
        return self.filter_and_processed_logprobs(scores)[1]

    def _sort_logits(self, logits: torch.Tensor):
        """Sort and apply the per-row top-k limits."""
        from lmdeploy.pytorch.backends.cuda.batch_invariant import is_batch_invariant_policy_enabled

        sampling_inputs = self.sampling_inputs
        max_topk = sampling_inputs.max_top_k
        top_k = sampling_inputs.top_k
        if is_batch_invariant_policy_enabled():
            # Vocabulary order breaks ties; full width keeps every row's reduction tree fixed.
            scores, indices = logits.sort(dim=1, descending=True, stable=True)
            if top_k is None and max_topk > 0:
                scores.masked_fill_(torch.arange(scores.size(1), device=scores.device)[None] >= max_topk,
                                    -float('inf'))
            if top_k is not None:
                top_k = torch.where(top_k <= 0, scores.size(1), top_k)
        elif max_topk <= 0:
            scores, indices = logits.sort(1, descending=True)
            if top_k is not None:
                top_k = torch.masked_fill(top_k, top_k <= 0, scores.size(1))
        else:
            scores, indices = _torch_topk(logits, max_topk, dim=1)
        if top_k is not None:
            scores = _filter_topk_sorted_(scores, top_k)
        return scores, indices

    def _filter_probs_(self, scores: torch.Tensor):
        """Apply probability thresholds in the original scan shape."""
        sampling_inputs = self.sampling_inputs
        if sampling_inputs.top_p is not None:
            scores = _filter_topp_sorted_(scores, sampling_inputs.top_p, max_top_k=sampling_inputs.max_top_k)
        if sampling_inputs.min_p is not None:
            scores = _filter_minp_sorted_(scores, sampling_inputs.min_p)
        return scores

    def _filter_sorted_logits(self, logits: torch.Tensor):
        scores, indices = self._sort_logits(logits)
        return self._filter_probs_(scores), indices

    @torch.inference_mode()
    def get_probs(self, logits: torch.Tensor):
        """The shared AR/spec target distribution, in stable candidate
        order."""
        scores, indices = self._filter_sorted_logits(logits)
        return scores.softmax(1, dtype=torch.float32), indices

    @torch.inference_mode()
    def filter_probs(self, logits: torch.Tensor):
        """Return the same normalized distribution in original vocabulary
        order."""
        probs, indices = self.get_probs(logits)
        return torch.zeros_like(logits, dtype=torch.float32).scatter_(1, indices, probs)

    @torch.inference_mode()
    def filter_logits(self, logits: torch.Tensor):
        """Apply sampling filters in vocabulary order without modifying logits.

        Speculative verification needs the same target distribution as AR, but its backend consumes logits rather than
        sampled token IDs.
        """
        inputs = self.sampling_inputs
        if inputs.is_unfiltered():
            return logits
        scores, indices = self._filter_sorted_logits(logits)
        return torch.full_like(logits, -float('inf')).scatter_(1, indices, scores)

    @torch.inference_mode()
    def filter_spec_logits(self, logits: torch.Tensor, bonus_inputs: SamplingInputs):
        """Filter [batch, drafts + 1, vocab] once and sample the bonus rows."""
        inputs = self.sampling_inputs
        batch, width, _ = logits.shape
        bonus = FusedLogitsProcessor(bonus_inputs)
        if inputs.is_unfiltered():
            return logits[:, :-1], bonus.sampling(logits[:, -1])
        if (inputs.max_top_k <= 0 and inputs.top_k is None and inputs.min_p is None
                and logits.is_cuda and torch.version.cuda is not None and logits.dtype == torch.bfloat16):
            from lmdeploy.pytorch.kernels.cuda.spec_topp import try_spec_topp

            filtered = try_spec_topp(logits, inputs.top_p)
            if filtered is not None:
                drafts, scores, indices = filtered
                return drafts, bonus._sample_sorted(logits[:, -1], scores, indices)

        scores, indices = self._sort_logits(logits.flatten(0, 1))
        # ATen chooses its cumsum tree from both dimensions. Share the sort,
        # but preserve [B, K] for sampling and [B * width, K] for verification.
        bonus_scores = scores[width - 1::width]
        if inputs.top_p is not None or inputs.min_p is not None:
            bonus_scores = bonus._filter_probs_(bonus_scores.clone())
            self._filter_probs_(scores)
        scores = scores.view(batch, width, -1)
        indices = indices.view(batch, width, -1)
        bonus_ids = bonus._sample_sorted(logits[:, -1], bonus_scores, indices[:, -1])
        # Only the draft positions need to be restored to vocabulary order.
        drafts = logits.new_full(logits[:, :-1].shape, -float('inf'))
        drafts.scatter_(-1, indices[:, :-1], scores[:, :-1])
        return drafts, bonus_ids

    def _greedy_argmax(self, logits: torch.Tensor, rows: torch.Tensor | None = None) -> torch.Tensor:
        """Compute greedy argmax using pre-temperature scores when available so
        FP32 temperature division cannot flip near-tied maxima under
        ``processed_logprobs``."""
        pre = getattr(self, '_pre_temp_scores', None)
        if pre is not None and pre.shape == logits.shape and pre.device == logits.device:
            if rows is not None:
                return pre.index_select(0, rows).masked_fill(
                    logits.index_select(0, rows).isneginf(), -float('inf')
                ).argmax(-1)
            return pre.masked_fill(logits.isneginf(), -float('inf')).argmax(-1)
        return (logits.index_select(0, rows) if rows is not None else logits).argmax(-1)

    @torch.inference_mode()
    def sampling(
        self,
        logits: torch.Tensor,
        *,
        prefiltered: bool = False,
        prefiltered_sorted: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        """Sample token IDs from processed or pre-filtered logits."""
        sampling_inputs = self.sampling_inputs
        if sampling_inputs.max_top_k == 1:
            return self._greedy_argmax(logits)
        from lmdeploy.pytorch.backends.cuda.batch_invariant import is_batch_invariant_policy_enabled
        if is_batch_invariant_policy_enabled():
            probs, indices = self.get_probs(logits)
            sampled = _multinomial_sampling(probs, sampling_inputs.random_seeds,
                                            sampling_inputs.random_offsets, indices)
            if sampling_inputs.has_greedy and sampling_inputs.top_k is not None:
                sampled = torch.where(sampling_inputs.top_k == 1, self._greedy_argmax(logits), sampled)
            return sampled
        if prefiltered:
            order = (prefiltered_sorted if prefiltered_sorted is not None
                     else getattr(self, '_prefiltered_sorted', None))
            if order is not None:
                return self._sample_sorted(logits, order[0], order[1])
            return self._sample_sorted(logits, logits, None)
        if sampling_inputs.is_unfiltered():
            return self._sample_sorted(logits, logits, None)
        return self._sample_sorted(logits, *self._filter_sorted_logits(logits))

    def _sample_sorted(self, logits, scores, indices):
        """Sample filtered scores using the original logits for greedy ties."""
        sampling_inputs = self.sampling_inputs
        # Use the same precision as the rejection sampler's target p.
        output = _multinomial_sampling(scores.softmax(1, dtype=torch.float32), sampling_inputs.random_seeds,
                                       sampling_inputs.random_offsets, indices)
        if sampling_inputs.has_greedy:
            # Match all-greedy AR and speculative verification on tied maxima;
            # topk/sort need not retain the lowest vocabulary ID first.
            output = torch.where(sampling_inputs.top_k == 1, self._greedy_argmax(logits), output)
        return output

    @torch.inference_mode()
    def sample_bonus_and_probs(
        self,
        logits: torch.Tensor,
        rows: torch.Tensor,
        *,
        prefiltered: bool = False,
        prefiltered_sorted: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        """Normalize once and sample selected rows with the same CDF order as
        sampling()."""
        inputs = self.sampling_inputs
        indices = None
        if prefiltered:
            probs = logits.softmax(-1, dtype=torch.float32)
            order = (prefiltered_sorted if prefiltered_sorted is not None
                     else getattr(self, '_prefiltered_sorted', None))
            if order is not None:
                indices = order[1].index_select(0, rows)
                bonus_probs = probs[rows[:, None], indices]
            else:
                bonus_probs = probs.index_select(0, rows)
        elif inputs.is_unfiltered():
            probs = logits.softmax(-1, dtype=torch.float32)
            bonus_probs = probs.index_select(0, rows)
        else:
            scores, order = self._filter_sorted_logits(logits)
            # Normalize in vocabulary order like dense rejection. Restore
            # the filtered CDF order only for the selected bonus rows.
            filtered = torch.full_like(logits, -float('inf')).scatter_(1, order, scores)
            probs = filtered.softmax(-1, dtype=torch.float32)
            indices = order.index_select(0, rows)
            bonus_probs = probs[rows[:, None], indices]
        bonus = _multinomial_sampling(bonus_probs, inputs.random_seeds.index_select(0, rows),
                                       inputs.random_offsets.index_select(0, rows), indices)
        if inputs.has_greedy:
            greedy = inputs.top_k.index_select(0, rows) == 1
            bonus = torch.where(greedy, self._greedy_argmax(logits, rows), bonus)
        return bonus, probs

    @torch.inference_mode()
    def compute_logprobs(self, raw_logprobs: torch.Tensor, token_ids: torch.LongTensor):
        """Compute logprobs."""
        if raw_logprobs is None:
            return None

        indices = token_ids.unsqueeze(-1)
        logprobs = raw_logprobs.gather(-1, indices)
        self._pre_temp_scores = None
        num_logprobs = self.sampling_inputs.max_num_logprobs
        if num_logprobs > 0:
            topk_logprobs, topk_indices = _top_logprobs(raw_logprobs, num_logprobs)
            logprobs = torch.cat([logprobs, topk_logprobs], dim=-1)
            indices = torch.cat([indices, topk_indices], dim=-1)

        return logprobs, indices.to(torch.int32)

    def cleanup_sessions(self, session_ids: list[int]):
        """Discard guided-decoding state for sessions that have finished."""
        if self.guided_decoding_manager:
            for session_id in session_ids:
                self.guided_decoding_manager.remove_processor(session_id)
