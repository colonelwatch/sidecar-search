__lazy_modules__ = ["sentence_transformers", "torch"]

from collections.abc import Callable, Generator, Iterator, Sequence
from itertools import accumulate, batched, chain, pairwise

import torch
from sentence_transformers import SentenceTransformer

from sidecar_search.utils.gpu_utils import imap_multi_gpu

DocumentIdBatch = Sequence[tuple[str, str]]
DocumentEmbeddingBatch = Sequence[tuple[str, "torch.Tensor"]]


def get_model(
    model_name: str, bf16: bool, trust_remote_code: bool
) -> SentenceTransformer:
    # accepts "model_id" or "model_id@revision" (one "@", both parts non-empty)
    model_id, sep, revision = model_name.partition("@")
    if not model_id or (sep and (not revision or "@" in revision)):
        raise ValueError(f'invalid model name "{model_name}"')
    return SentenceTransformer(
        model_id,
        trust_remote_code=trust_remote_code,
        revision=revision or None,
        model_kwargs={"dtype": torch.bfloat16 if bf16 else torch.float16},
    )


# built from SentenceTransformer.encode but with non-blocking CPU-to-GPU transfers
def encode_faster(
    model: SentenceTransformer,
    sentences: list[str],
) -> torch.Tensor:
    model.eval()

    # Preprocess (which yields a dict) then do a non-blocking transfer
    # NOTE: since v5.4 the dict may carry non-tensor metadata entries
    #       (e.g. `modality: "text"`), so only tensors get moved
    features = {
        k: v.to(model.device, non_blocking=True)
        for k, v in model.preprocess(sentences).items()
        if isinstance(v, torch.Tensor)
    }

    with torch.no_grad():
        out_features = model.forward(features)
        embeddings = out_features["sentence_embedding"]

    return embeddings.cpu()


class PipelinedEncoder:
    def __init__(
        self,
        model_factory: Callable[[], SentenceTransformer],
        tasks_per_gpu: int = 1,
        window_batches: int = 4,
    ) -> None:
        if window_batches < 1:
            raise ValueError("window_batches must be >= 1")
        self._models = [
            model_factory().to(f"cuda:{i}") for i in range(torch.cuda.device_count())
        ]
        self._tasks_per_gpu = tasks_per_gpu
        self._window_batches = window_batches

    def encode(
        self, batches: Iterator[DocumentIdBatch]
    ) -> Generator[DocumentEmbeddingBatch, None, None]:
        # windows come back as batches, so flatten them back out
        encoded = imap_multi_gpu(
            self._encode_window,
            batched(batches, self._window_batches),
            tasks_per_gpu=self._tasks_per_gpu,
        )
        yield from chain.from_iterable(encoded)

    def _encode_window(
        self, device: torch.device, window: Sequence[DocumentIdBatch]
    ) -> list[DocumentEmbeddingBatch]:
        model = self._models[device.index]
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
        bounds = list(accumulate(lengths, initial=0))
        embeddings: dict[int, torch.Tensor] = {}
        for start, stop in pairwise(bounds):
            chunk = by_length[start:stop]
            for pos, embedding in zip(
                chunk, encode_faster(model, [documents[i] for i in chunk]), strict=True
            ):
                embeddings[pos] = embedding

        return [
            list(
                zip(
                    ids[start:stop],
                    (embeddings[pos] for pos in range(start, stop)),
                    strict=True,
                )
            )
            for start, stop in pairwise(bounds)
        ]
