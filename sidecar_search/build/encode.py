__lazy_modules__ = ["sentence_transformers", "torch"]

from collections.abc import Callable, Generator, Iterator, Sequence
from contextlib import nullcontext
from itertools import accumulate, batched, pairwise
from threading import Event, Lock
from typing import TypedDict

import torch
from sentence_transformers import SentenceTransformer

from sidecar_search.utils.gpu_utils import imap, imap_multi_gpu, iqueue

DocumentIdBatch = Sequence[tuple[str, str]]
DocumentEmbeddingBatch = Sequence[tuple[str, "torch.Tensor"]]


class _Chunk(TypedDict):
    ids: Sequence[str]  # the batch this chunk came from
    span: range  # the window positions this batch occupies, in window order
    positions: Sequence[int]  # those positions, in encode order
    features: "dict[str, torch.Tensor]"  # tokenized, pinned for the transfer


class _Staged(_Chunk):
    device: "torch.device"  # the device `features` was copied to


class _Encoded(TypedDict):
    ids: Sequence[str]
    span: range
    positions: Sequence[int]
    embeddings: "torch.Tensor"  # pinned host memory, in encode order
    ready: "torch.cuda.Event"  # the D2H is not complete until this fires


def get_model(
    model_name: str, bf16: bool, trust_remote_code: bool
) -> SentenceTransformer:
    # accepts "model_id" or "model_id@revision" (one "@", both parts non-empty)
    model_id, sep, revision = model_name.partition("@")
    if not model_id or (sep and (not revision or "@" in revision)):
        raise ValueError(f'invalid model name "{model_name}"')
    # NOTE: `device="cpu"` because callers move each model to its own device;
    #       the default would load every model onto cuda:0 first
    return SentenceTransformer(
        model_id,
        device="cpu",
        trust_remote_code=trust_remote_code,
        revision=revision or None,
        model_kwargs={"dtype": torch.bfloat16 if bf16 else torch.float16},
    )


def _tensor_features(
    model: SentenceTransformer, sentences: list[str]
) -> dict[str, torch.Tensor]:
    # NOTE: since v5.4 the dict may carry non-tensor metadata entries
    #       (e.g. `modality: "text"`), so only tensors survive
    return {
        k: v
        for k, v in model.preprocess(sentences).items()
        if isinstance(v, torch.Tensor)
    }


def _forward(
    model: SentenceTransformer, features: dict[str, torch.Tensor]
) -> torch.Tensor:
    with torch.inference_mode():
        # NOTE: __call__, not .forward: Module.compile patches _call_impl, so a
        #       direct .forward call would silently skip the compiled graph
        out_features = model(features)
    return out_features["sentence_embedding"]


class PipelinedEncoder:
    def __init__(
        self,
        model_factory: Callable[[], SentenceTransformer],
        window_batches: int = 4,
        compile_model: bool = True,
    ) -> None:
        if window_batches < 1:
            raise ValueError("window_batches must be >= 1")
        self._models = [
            model_factory().to(f"cuda:{i}").eval()
            for i in range(torch.cuda.device_count())
        ]
        if compile_model:
            # NOTE: dynamic=True, because a chunk pads out to its longest
            #       document and the model recompiles per length otherwise
            for model in self._models:
                model.compile(dynamic=True)

        # NOTE: Inductor's Triton autotuner is not thread-safe, so one lock
        #       serializes the lazy first compiled forward on every device
        self._compiled = [Event() for _ in self._models]
        if not compile_model:
            for event in self._compiled:
                event.set()
        self._compile_lock = Lock()

        self._window_batches = window_batches

    def encode(
        self, batches: Iterator[DocumentIdBatch]
    ) -> Generator[DocumentEmbeddingBatch, None, None]:
        # chunks, so the device stage starts after one chunk instead of a window;
        # two windows' worth queued, so the planner stays ahead of the device stage
        plans = iqueue(
            self._iter_chunks(batches),
            maxsize=2 * self._window_batches,
        )
        staged = imap_multi_gpu(self._stage_chunk, plans)
        encoded = iqueue(imap(self._encode_chunk, staged, n_workers=len(self._models)))

        # a batch's documents can come from any chunk of its window, so the
        # window is only complete once all of its chunks are back
        window: list[_Encoded] = []
        for pending in encoded:
            # settle the launched D2H before reading; it blocks the thread
            # feeding the encode stage, which is why `encoded` is queue-wrapped
            pending["ready"].synchronize()
            window.append(pending)
            if len(window) == self._window_batches:
                yield from self._assemble(window)
                window = []
        if window:
            yield from self._assemble(window)

    def _assemble(self, window: Sequence[_Encoded]) -> list[DocumentEmbeddingBatch]:
        embeddings: dict[int, torch.Tensor] = {}
        for chunk in window:
            for pos, embedding in zip(
                chunk["positions"], chunk["embeddings"], strict=True
            ):
                embeddings[pos] = embedding
        return [
            list(
                zip(
                    chunk["ids"],
                    (embeddings[pos] for pos in chunk["span"]),
                    strict=True,
                )
            )
            for chunk in window
        ]

    def _iter_chunks(
        self, batches: Iterator[DocumentIdBatch]
    ) -> Generator[_Chunk, None, None]:
        for window in batched(batches, self._window_batches):
            yield from self._make_plan(window)

    def _make_plan(self, window: Sequence[DocumentIdBatch]) -> Generator[_Chunk]:
        ids: list[str] = []
        documents: list[str] = []
        lengths: list[int] = []  # documents per batch, batches may be short
        for batch in window:
            lengths.append(len(batch))
            ids.extend(id_ for id_, _ in batch)
            documents.extend(document for _, document in batch)

        # chunks pad out to their longest document, so encode in length order
        by_length = sorted(range(len(documents)), key=lambda i: len(documents[i]))

        # NOTE: one chunk per batch, sized by that batch, which may be short
        # NOTE: tokenizing goes through the first device model, because
        #       `preprocess` reads only the tokenizer and never the weights, so a
        #       host-only copy would be dead memory
        bounds = list(accumulate(lengths, initial=0))
        for start, stop in pairwise(bounds):
            positions = by_length[start:stop]
            yield {
                "ids": ids[start:stop],
                "span": range(start, stop),
                "positions": positions,
                "features": {
                    k: v.pin_memory()
                    for k, v in _tensor_features(
                        self._models[0], [documents[i] for i in positions]
                    ).items()
                },
            }

    # the H2D is a stage of its own, in preparation for overlapping the
    # transfer with the compute explicitly
    def _stage_chunk(self, device: torch.device, chunk: _Chunk) -> _Staged:
        return {
            **chunk,
            "device": device,
            "features": {
                k: v.to(device, non_blocking=True) for k, v in chunk["features"].items()
            },
        }

    def _encode_chunk(self, chunk: _Staged) -> _Encoded:
        device = chunk["device"]

        # NOTE: `Event.record` signals on the current device, so a worker left on
        #       cuda:0 would fire an event for a cuda:1 copy nobody waits on
        torch.cuda.set_device(device)
        model = self._models[device.index]
        features = chunk["features"]
        if not features:
            # NOTE: preprocess returns {} for no input, so there is no kernel to
            #       launch and nothing to copy back
            ready = torch.cuda.Event()
            ready.record()
            return {
                "ids": chunk["ids"],
                "span": chunk["span"],
                "positions": chunk["positions"],
                "embeddings": torch.empty(0, 0),
                "ready": ready,
            }

        compiled = self._compiled[device.index]
        with nullcontext() if compiled.is_set() else self._compile_lock:
            out = _forward(model, features)
            compiled.set()

        # NOTE: pinned destination so the copy is genuinely async; a pageable
        #       one makes non_blocking a no-op and drains the stream
        host = torch.empty_like(out, device="cpu", pin_memory=True)
        host.copy_(out, non_blocking=True)
        ready = torch.cuda.Event()
        ready.record()
        return {
            "ids": chunk["ids"],
            "span": chunk["span"],
            "positions": chunk["positions"],
            "embeddings": host,
            "ready": ready,
        }
