__lazy_modules__ = ["torch"]

import json
from typing import cast, override

import torch
from pydantic import AliasChoices, BaseModel, DirectoryPath, Field
from pydantic_settings import CliPositionalArg

from sidecar_search.args import get_progress
from sidecar_search.utils.contextmanager_utils import del_on_exc

from ..args import (
    IndexMixin,
    empty_index_path,
    params_path,
    untuned_params_path,
)
from ..make import MakeIndexProvisioner
from ..parameters import Params, save_params
from ..utils.datasets_utils import load_dataset, resolve_dimensions
from .ground_truth import GroundTruthProvisioner, ground_truth_to_faiss
from .tune import serialize_operating_points, tune_index


class IndexTune(IndexMixin, BaseModel):
    """Find tuned parameters for a trained index and a dataset."""

    source: CliPositionalArg[DirectoryPath] = Field(
        description="HuggingFace dataset to tune on"
    )
    intersection: int | None = Field(  # 1R1 else kR@k
        None,
        validation_alias=AliasChoices("k", "intersection"),
        description="use k-recall@k as the tuning criterion",
    )
    queries: int = Field(
        8192,
        validation_alias=AliasChoices("q", "queries"),
        description="number of hold-out queries to use when tuning",
    )

    @property
    def k(self) -> int:
        return 1 if self.intersection is None else self.intersection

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
        dimensions: int | None = params["dimensions"]
        normalize: bool = params["normalize"]

        dataset = load_dataset(self.source)

        # the queries is to be held out from the making of a provisional index
        queries = dataset.shuffle(seed=42).skip(len(dataset) - self.queries)

        # NOTE: for normalized vectors, L2-minimizing == IP-maximizing
        provisioner = GroundTruthProvisioner(
            dataset=dataset,
            queries=queries,
            do_inner_product_search=normalize,
            k=self.k,
        )
        ground_truth = provisioner.provision(progress=get_progress())

        with queries.formatted_as("torch"):
            q_ids = cast(torch.Tensor, queries._getitem("index"))

        dimensions = resolve_dimensions(dataset, dimensions)
        provisioner = MakeIndexProvisioner(
            empty_index_path=empty_index_path(),
            dataset=dataset,
            holdouts=q_ids,
            d=dimensions,
            normalize=normalize,
        )
        merged_index = provisioner.provision(progress=get_progress()).open()

        gt_queries, gt_ids = ground_truth_to_faiss(ground_truth, dimensions, normalize)
        results = tune_index(
            merged_index, gt_queries, gt_ids, self.intersection, progress=get_progress()
        )
        optimal_params = serialize_operating_points(results)

        with del_on_exc(params_path()):
            save_params(params_path(), dimensions, normalize, optimal_params)
