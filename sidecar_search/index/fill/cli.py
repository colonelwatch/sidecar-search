__lazy_modules__ = ["datasets"]

import json
from pathlib import Path
from shutil import copy
from typing import override

from datasets import Dataset
from pydantic import BaseModel, DirectoryPath, Field
from pydantic_settings import CliPositionalArg

from sidecar_search.args import get_progress
from sidecar_search.utils.contextmanager_utils import del_on_exc

from ..args import (
    IndexMixin,
    empty_index_path,
    ids_path,
    index_paths,
    untuned_params_path,
)
from ..make import MakeIndexProvisioner
from ..parameters import Params
from ..utils.datasets_utils import BATCH_SIZE, load_dataset, resolve_dimensions


class IndexFill(IndexMixin, BaseModel):
    """Build a filled index from a trained base and a dataset.

    Reads the trained base from the build directory and writes the filled index
    to the build directory.
    """

    source: CliPositionalArg[DirectoryPath] = Field(
        description="HuggingFace dataset to read from"
    )

    @override
    def check_inputs(self) -> None:
        empty_index = empty_index_path()
        if not empty_index.exists():
            raise ValueError(f'empty index "{empty_index}" does not exist')
        untuned_params = untuned_params_path()
        if not untuned_params.exists():
            raise ValueError(f'untuned params "{untuned_params}" does not exist')

    @override
    def cli_cmd(self) -> None:
        super().cli_cmd()

        with open(untuned_params_path()) as f:
            params: Params = json.load(f)
        dimensions = params["dimensions"]
        normalize = params["normalize"]

        dataset = load_dataset(self.source)

        dimensions = resolve_dimensions(dataset, dimensions)
        provisioner = MakeIndexProvisioner(
            empty_index_path=empty_index_path(),
            dataset=dataset,
            holdouts=None,
            d=dimensions,
            normalize=normalize,
        )
        output = provisioner.provision(progress=get_progress())

        index_path, ondisk_path = index_paths()

        with del_on_exc([ids_path(), index_path, ondisk_path]):
            _save_ids(ids_path(), dataset)
            copy(output.index_path, index_path)
            copy(output.ondisk_path, ondisk_path)


def _save_ids(path: Path, dataset: Dataset) -> None:
    # only the id column is needed to run the index
    dataset.select_columns("id").to_parquet(path, BATCH_SIZE, compression="lz4")
