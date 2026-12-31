from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ..parquet_utils import open_parquet, write_to_parquet


class TestOpenParquet:
    def test_embedding_uses_byte_stream_split(self, tmp_path: Path) -> None:
        ids = pa.array(["w1", "w2", "w3", "w4"], pa.string())
        embeddings = pa.FixedSizeListArray.from_arrays(
            pa.array([0.5] * 16, pa.float32()), 4
        )

        writer = open_parquet(tmp_path / "embeddings.parquet", dim=4, bf16=True)
        write_to_parquet(ids, embeddings, writer)
        writer.close()

        metadata = pq.ParquetFile(tmp_path / "embeddings.parquet").metadata
        assert "BYTE_STREAM_SPLIT" in metadata.row_group(0).column(1).encodings
