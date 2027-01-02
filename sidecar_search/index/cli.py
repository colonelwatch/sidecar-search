from pathlib import Path

from pydantic import AliasChoices, BaseModel, DirectoryPath, Field, NewPath
from pydantic_settings import CliApp, CliSubCommand, get_subcommand

from sidecar_search.utils.cli_utils import extract_short_description

from .args import index_scope
from .clean.cli import IndexClean
from .fill.cli import IndexFill
from .train.cli import IndexTrain
from .tune.cli import IndexTune


class Index(BaseModel):
    """Tools for building, training, and tuning indexes from embeddings."""

    build_dir: NewPath | DirectoryPath = Field(
        Path("."),
        validation_alias=AliasChoices("B", "build-dir"),
        description="build directory for inputs/outputs",
    )
    use_cache: bool = Field(
        False,
        description="cache intermediate results. For index development only",
    )
    clean: CliSubCommand[IndexClean] = Field(
        description=extract_short_description(IndexClean)
    )
    train: CliSubCommand[IndexTrain] = Field(
        description=extract_short_description(IndexTrain)
    )
    tune: CliSubCommand[IndexTune] = Field(
        description=extract_short_description(IndexTune)
    )
    fill: CliSubCommand[IndexFill] = Field(
        description=extract_short_description(IndexFill)
    )

    def cli_cmd(self) -> None:
        # NOTE: `clean` acts on the caches themselves, so it must run without
        #       sealing them or creating the build directory.
        subcommand = get_subcommand(self, is_required=True)
        if isinstance(subcommand, IndexClean):
            CliApp.run_subcommand(self)
            return
        with index_scope(self.build_dir, self.use_cache):
            CliApp.run_subcommand(self)
