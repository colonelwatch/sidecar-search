__lazy_modules__ = ["sentence_transformers", "torch"]

from collections.abc import Callable, Generator, Iterator, Sequence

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
    ) -> None:
        self._models = [
            model_factory().to(f"cuda:{i}") for i in range(torch.cuda.device_count())
        ]
        self._tasks_per_gpu = tasks_per_gpu

    def encode(
        self, batches: Iterator[DocumentIdBatch]
    ) -> Generator[DocumentEmbeddingBatch, None, None]:
        yield from imap_multi_gpu(
            self._encode_batch, batches, tasks_per_gpu=self._tasks_per_gpu
        )

    def _encode_batch(
        self, device: torch.device, batch: DocumentIdBatch
    ) -> DocumentEmbeddingBatch:
        ids, documents = self._transpose(batch)
        model = self._models[device.index]
        return list(zip(ids, encode_faster(model, documents)))

    @staticmethod
    def _transpose(batch: DocumentIdBatch) -> tuple[list[str], list[str]]:
        ids: list[str] = []
        documents: list[str] = []
        for id_, document in batch:
            ids.append(id_)
            documents.append(document)
        return ids, documents
