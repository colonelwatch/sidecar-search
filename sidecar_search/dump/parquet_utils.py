__lazy_modules__ = ["pyarrow", "pyarrow.parquet"]

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


def open_parquet(path: str | Path, dim: int, bf16: bool) -> pq.ParquetWriter:
    schema: dict[str, pa.DataType] = {"id": pa.string()}
    if bf16:
        # bfloat16 widened to float32 zeroes the low mantissa bits; byte-stream
        # split isolates them, but only on the leaf path and not under a dictionary
        schema["embedding"] = pa.list_(pa.float32(), dim)
        writer = pq.ParquetWriter(
            str(path),
            pa.schema(schema),
            compression="zstd",
            use_dictionary=["id"],
            use_byte_stream_split=["embedding.list.element"],
            use_content_defined_chunking=True,  # make parquets Xet-friendly
        )
    else:
        # otherwise, compressing float embeddings isn't worth it
        schema["embedding"] = pa.list_(pa.float16(), dim)
        writer = pq.ParquetWriter(
            str(path),
            pa.schema(schema),
            compression="none",
            use_content_defined_chunking=True,
        )
    return writer


def write_to_parquet(
    ids_chunk: pa.Array, embd_chunk: pa.Array, writer: pq.ParquetWriter
) -> None:
    schema: pa.Schema = writer.schema  # type: ignore # pyarrow-stubs is wrong here
    batch = pa.table([ids_chunk, embd_chunk], schema=schema)
    writer.write_table(batch, row_group_size=len(ids_chunk))
