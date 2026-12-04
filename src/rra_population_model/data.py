from pathlib import Path
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterra as rt
import shapely
import yaml
from pydantic import BaseModel
from rra_tools.shell_tools import mkdir, touch

from rra_population_model import constants as pmc

if TYPE_CHECKING:
    from rra_population_model.model.modeling.datamodel import ModelSpecification
    from rra_population_model.model.modeling.model import PPSModel

# Type aliases
type Polygon = shapely.Polygon | shapely.MultiPolygon
type BBox = tuple[float, float, float, float]
type Bounds = BBox | Polygon

# Census parquets are written in bounded row groups so readers can skip data
# using row-group statistics. Rows are stored level-sorted (parents first), so
# small groups keep parent levels in groups of their own -- skippable on
# admin_level statistics -- and keep each group spatially compact for bbox
# pruning. With pyarrow's default (1M-row groups; most files a single group)
# every bbox read decoded nearly the whole file: CAN's parent outlines alone
# are ~1.5 GB of geometry (the national outline is one 266 MB value), which
# pushed each census_rf worker to ~4.5 GiB and the task past 24G. With
# 10k-row groups CAN's per-worker census scan fell from +3.2 to +0.1 GiB and
# the whole task to 17.3 GiB, with identical outputs (2026-10-03).
CENSUS_ROW_GROUP_ROWS = 10_000


class TileIndexInfo(BaseModel):
    tile_size: int
    tile_resolution: int
    block_size: int
    crs: str


class BuildingDensityData:
    """Read-only data loader for the building density model."""

    def __init__(self, root: str | Path = pmc.BUILDING_DENSITY_ROOT):
        self._root = Path(root)

    @property
    def root(self) -> Path:
        return self._root

    @property
    def tiles(self) -> Path:
        return self.root / "tiles"

    def load_tile_index(self, resolution: str) -> gpd.GeoDataFrame:
        self._check_resolution(resolution)
        path = self.tiles / f"{resolution}m" / "tile_index.parquet"
        return gpd.read_parquet(path)

    def load_tile_index_info(self, resolution: str) -> TileIndexInfo:
        self._check_resolution(resolution)
        path = self.tiles / f"{resolution}m" / "tile_index_info.yaml"
        with path.open() as f:
            info = yaml.safe_load(f)
        return TileIndexInfo(**info)

    def tile_path(
        self,
        resolution: str,
        provider: str,
        block_key: str,
        time_point: str,
        measure: str,
    ) -> Path:
        return (
            self.tiles
            / f"{resolution}m"
            / provider
            / time_point
            / f"{block_key}_{measure}.tif"
        )

    def load_tile(
        self,
        resolution: str,
        provider: str,
        block_key: str,
        time_point: str,
        measure: str,
        bounds: shapely.Polygon | None = None,
    ) -> rt.RasterArray:
        self._check_resolution(resolution)
        tile_path = self.tile_path(resolution, provider, block_key, time_point, measure)
        return rt.load_raster(tile_path, bounds=bounds)

    def _check_resolution(self, resolution: str) -> None:
        available_resolutions = [
            p.name for p in self.tiles.iterdir() if p.is_dir() and p.name.endswith("m")
        ]
        if f"{resolution}m" not in available_resolutions:
            msg = f"Resolution {resolution} not available. Available resolutions: {available_resolutions}"
            raise ValueError(msg)


class RRAPopulationData:
    """Read-only data loader for the population model."""

    def __init__(self, root: str | Path = pmc.POPULATION_DATA_ROOT):
        self._root = Path(root)

    @property
    def root(self) -> Path:
        return self._root

    @property
    def census(self) -> Path:
        return self.root / "census"

    def get_census_dir(
        self,
        iso3: str,
        year: str | int,
    ) -> Path:
        return self.census / iso3 / str(year)

    def list_census_years(self) -> list[tuple[str, str]]:
        """List all available census years by country."""
        return self._list_years(self.census)

    def load_census(
        self,
        census_measure: str,
        iso3: str,
        year: str | int,
    ) -> pd.DataFrame:
        """Load census data from a CSV file.

        Parameters
        ----------
        census_measure
            Census measure to load.
        iso3
            Country ISO3 code.
        year
            Census year.

        Returns
        -------
        pd.DataFrame
            Census data.
        """
        census_dir = self.get_census_dir(iso3, year)
        df = pd.read_csv(census_dir / f"{census_measure}.csv", low_memory=False)
        return df

    @property
    def shapefiles(self) -> Path:
        return self.root / "shapefiles"

    def get_shapefile_dir(
        self,
        iso3: str,
        year: str | int,
        state: str | None = None,
    ) -> Path:
        shapefile_dir = self.shapefiles / iso3 / str(year)
        if state:
            return shapefile_dir / state
        return shapefile_dir

    def list_shapefile_years(self) -> list[tuple[str, str]]:
        """List all available shapefile years by country."""
        return self._list_years(self.shapefiles)

    def load_shapefile(
        self,
        admin_level: int,
        iso3: str,
        year: str | int,
        state: str | None = None,
    ) -> gpd.GeoDataFrame:
        """Load administrative boundary data from a shapefile.

        Parameters
        ----------
        admin_level
            Administrative level to load.
        iso3
            Country ISO3 code.
        year
            The year represented by the shapefile boundaries.
        state
            State or province name. Optional.

        Returns
        -------
        gpd.GeoDataFrame
            Administrative boundary data.
        """
        shape_root = self.get_shapefile_dir(iso3, year, state)
        path = shape_root / f"admin{admin_level}.parquet"
        gdf = gpd.read_parquet(path)
        return gdf

    def list_admin_levels(self, iso3: str, year: str | int) -> list[int]:
        """List all available administrative levels for a country and year."""
        shapefile_dir = self.get_shapefile_dir(iso3, year)
        admin_levels = [
            admin_level
            for admin_level in range(10)
            if (shapefile_dir / f"admin{admin_level}.parquet").exists()
        ]
        return admin_levels

    @property
    def ihme_data(self) -> Path:
        return self.root / "ihme"

    def load_ihme_hierarchy(self) -> pd.DataFrame:
        """Load the global hierarchy data."""
        path = self.ihme_data / "gbd_hierarchy.parquet"
        df = pd.read_parquet(path)
        return df

    def load_ihme_populations(self) -> pd.DataFrame:
        """Load the global population data."""
        path = self.ihme_data / "gbd_population.parquet"
        df = pd.read_parquet(path)
        return df

    def load_ihme_shapes(self) -> gpd.GeoDataFrame:
        """Load the global admin shapefile."""
        path = self.ihme_data / "gbd_shapes.parquet"
        gdf = gpd.read_parquet(path).rename(columns={"loc_id": "location_id"})
        return gdf

    # Helpers

    @staticmethod
    def _list_years(root: Path) -> list[tuple[str, str]]:
        """List all available years by country."""
        years = []
        for iso3_dir in root.iterdir():
            if not iso3_dir.is_dir() or iso3_dir.name == "zzz_logs":
                continue

            for year_dir in iso3_dir.iterdir():
                years.append(  # noqa: PERF401
                    (iso3_dir.name, year_dir.name)
                )
        return years


class ModelFrameInfo(BaseModel):
    tile_size: int
    tile_resolution: int
    block_size: int
    crs: str


class PopulationModelData:
    """Data loader for the population model.

    This class defines a set of relative paths for the population model
    but allows a user to select a different root directory for the model (for
    testing, e.g., or if we need to move to Azure).
    """

    _modeling_frame_filename = "modeling_frame.parquet"
    _modeling_frame_info_filename = "modeling_frame_info.yaml"
    _validation_frame_filename = "validation_frame.parquet"

    def __init__(self, root: str | Path = pmc.MODEL_ROOT):
        self._root = Path(root)
        self._create_model_root()

    def _create_model_root(self) -> None:
        mkdir(self.root, exist_ok=True)
        mkdir(self.logs, exist_ok=True)

        mkdir(self.admin_inputs, exist_ok=True)
        mkdir(self.census, exist_ok=True)
        mkdir(self.itu_masks, exist_ok=True)
        mkdir(self.raking_inputs, exist_ok=True)
        mkdir(self.gbd_raking_inputs, exist_ok=True)

        mkdir(self.modeling, exist_ok=True)
        for resolution in pmc.RESOLUTIONS.to_list():
            mkdir(self.resolution_root(resolution), exist_ok=True)
            mkdir(self.features_root(resolution), exist_ok=True)
            mkdir(self.training_data_root(resolution), exist_ok=True)
            mkdir(self.tile_training_data_root(resolution), exist_ok=True)
            mkdir(self.model_root(resolution), exist_ok=True)

    @property
    def root(self) -> Path:
        return self._root

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    def log_dir(self, step_name: str) -> Path:
        return self.logs / step_name

    @property
    def admin_inputs(self) -> Path:
        return self.root / "admin-inputs"

    @property
    def census(self) -> Path:
        return self.admin_inputs / "census"

    def census_path(self, iso3: str, year: str) -> Path:
        return self.census / f"{iso3}_{year}.parquet"

    def list_census_data(self) -> list[tuple[str, str, str]]:
        census_data = []
        for path in self.census.glob("*.parquet"):
            # Some iso3 codes have underscores (e.g. GBR subnats)
            *iso3_parts, year = path.stem.split("_")
            iso3 = "_".join(iso3_parts)
            quarter = "1"
            census_data.append((iso3, year, quarter))
        return census_data

    def save_census_data(self, gdf: gpd.GeoDataFrame, iso3: str, year: str) -> None:
        path = self.census_path(iso3, year)
        touch(path, clobber=True)
        gdf.to_parquet(
            path, write_covering_bbox=True, row_group_size=CENSUS_ROW_GROUP_ROWS
        )

    def load_census_data(
        self,
        iso3: str,
        year: str,
        bounds: Bounds | None = None,
        admin_level: int | None = None,
        columns: list[str] | None = None,
    ) -> gpd.GeoDataFrame:
        bbox = bounds_to_bbox(bounds)
        path = self.census_path(iso3, year)
        kwargs = {"bbox": bbox}
        if admin_level is not None:
            kwargs["filters"] = [("admin_level", "==", admin_level)]  # type: ignore[assignment]
        if columns is not None:
            # Must include "geometry"; large censuses carry heavy per-row
            # string columns that bbox readers shouldn't pay for.
            kwargs["columns"] = columns  # type: ignore[assignment]

        return gpd.read_parquet(path, **kwargs)

    @property
    def comparison(self) -> Path:
        return self.root / "comparison-inputs"

    def comparison_data_path(
        self,
        source: str,
        iso3: str,
        year: str,
    ) -> Path:
        if not source.startswith("worldpop"):
            msg = "Expecting WorldPop"
            raise ValueError(msg)
        return self.comparison / source / year / f"{iso3}_constrained_CN.tif"

    def load_comparison_data(
        self,
        source: str,
        iso3: str,
        year: str,
    ) -> rt.RasterArray:
        path = self.comparison_data_path(source, iso3, year)
        return rt.load_raster(path)

    def comparison_validation_path(
        self,
        source: str,
        iso3: str,
        year: str,
    ) -> Path:
        return self.comparison / source / "validation" / f"{iso3}_{year}.parquet"

    def save_comparison_validation(
        self,
        data: pd.DataFrame,
        source: str,
        iso3: str,
        year: str,
    ) -> None:
        path = self.comparison_validation_path(source, iso3, year)
        data.to_parquet(path)

    def load_comparison_validation(
        self,
        source: str,
        iso3: str,
        year: str,
    ) -> pd.DataFrame:
        path = self.comparison_validation_path(source, iso3, year)
        return pd.read_parquet(path)

    @property
    def itu_masks(self) -> Path:
        return self.admin_inputs / "itu-masks"

    def itu_mask_path(self, iso3: str) -> Path:
        return self.itu_masks / f"{iso3}.tif"

    def list_itu_iso3s(self) -> list[str]:
        return [f.stem for f in self.itu_masks.glob("*.tif")]

    def load_itu_mask(self, iso3: str) -> rt.RasterArray:
        path = self.itu_mask_path(iso3)
        return rt.load_raster(path)

    @property
    def raking_inputs(self) -> Path:
        return self.admin_inputs / "raking"

    def raking_input_path(self, measure: str, version: str) -> Path:
        return self.raking_inputs / f"{measure}_{version}.parquet"

    def save_raking_data(
        self, population: pd.DataFrame, shapes: gpd.GeoDataFrame, version: str
    ) -> None:
        population_path = self.raking_input_path("population", version)
        touch(population_path, clobber=True)
        population.to_parquet(population_path)

        shapes_path = self.raking_input_path("shapes", version)
        touch(shapes_path, clobber=True)
        shapes.to_parquet(shapes_path, write_covering_bbox=True)

    def load_raking_population(self, version: str) -> pd.DataFrame:
        path = self.raking_input_path("population", version)
        return pd.read_parquet(path)

    def load_raking_shapes(
        self, version: str, bbox: shapely.Polygon | None = None
    ) -> gpd.GeoDataFrame:
        path = self.raking_input_path("shapes", version)
        return gpd.read_parquet(path, bbox=bbox)

    @property
    def gbd_raking_inputs(self) -> Path:
        return self.raking_inputs / "gbd-inputs"

    def gbd_raking_input_path(self, measure: str, version: str) -> Path:
        return self.gbd_raking_inputs / f"{measure}_{version}.parquet"

    def load_gbd_raking_input(
        self,
        measure: str,
        version: str,
        **kwargs: Any,
    ) -> pd.DataFrame | gpd.GeoDataFrame:
        path = self.gbd_raking_input_path(measure, version)
        if measure == "shapes":
            return gpd.read_parquet(path, **kwargs)
        return pd.read_parquet(path, **kwargs)

    @property
    def modeling(self) -> Path:
        return self.root / "modeling"

    def resolution_root(self, resolution: str) -> Path:
        return self.modeling / f"{resolution}m"

    def modeling_frame_path(self, resolution: str) -> Path:
        return self.resolution_root(resolution) / self._modeling_frame_filename

    def modeling_frame_info_path(self, resolution: str) -> Path:
        return self.resolution_root(resolution) / self._modeling_frame_info_filename

    def validation_frame_path(self, resolution: str) -> Path:
        return self.resolution_root(resolution) / self._validation_frame_filename

    def save_modeling_frame(
        self,
        resolution: str,
        model_frame: gpd.GeoDataFrame,
        modeling_frame_info: ModelFrameInfo,
    ) -> None:
        modeling_frame_path = self.modeling_frame_path(resolution)
        mkdir(modeling_frame_path.parent, exist_ok=True)
        touch(modeling_frame_path, clobber=True)
        model_frame.to_parquet(modeling_frame_path)

        modeling_frame_info_path = self.modeling_frame_info_path(resolution)
        touch(modeling_frame_info_path, clobber=True)
        with modeling_frame_info_path.open("w") as f:
            yaml.dump(modeling_frame_info.model_dump(), f)

    def load_modeling_frame(self, resolution: str) -> gpd.GeoDataFrame:
        path = self.modeling_frame_path(resolution)
        return gpd.read_parquet(path)

    def load_modeling_frame_info(self, resolution: str) -> ModelFrameInfo:
        path = self.modeling_frame_info_path(resolution)
        with path.open() as f:
            info = yaml.safe_load(f)
        return ModelFrameInfo(**info)

    def save_validation_frame(
        self,
        resolution: str,
        validation_frame: pd.DataFrame,
    ) -> None:
        path = self.validation_frame_path(resolution)
        touch(path, clobber=True)
        validation_frame.to_parquet(path)

    def load_validation_frame(self, resolution: str) -> pd.DataFrame:
        path = self.validation_frame_path(resolution)
        return pd.read_parquet(path)

    def features_root(self, resolution: str) -> Path:
        return self.resolution_root(resolution) / "features"

    def feature_path(
        self,
        resolution: str,
        block_key: str,
        feature_name: str,
        time_point: str,
    ) -> Path:
        return (
            self.features_root(resolution)
            / time_point
            / block_key
            / f"{feature_name}.tif"
        )

    def list_feature_time_points(self, resolution: str) -> list[str]:
        return [p.name for p in self.features_root(resolution).iterdir() if p.is_dir()]

    def link_feature(
        self,
        resolution: str,
        block_key: str,
        feature_name: str,
        time_point: str,
        source_path: Path,
    ) -> None:
        dest = self.feature_path(resolution, block_key, feature_name, time_point)
        mkdir(dest.parent, parents=True, exist_ok=True)
        # `exists` follows symlinks, so it misses a dangling link left behind by a
        # partial run and `symlink_to` would then raise FileExistsError.
        if dest.is_symlink() or dest.exists():
            dest.unlink()
        dest.symlink_to(source_path)

    def save_feature(
        self,
        feature_raster: rt.RasterArray,
        resolution: str,
        block_key: str,
        feature_name: str,
        time_point: str,
    ) -> None:
        out_path = self.feature_path(resolution, block_key, feature_name, time_point)
        mkdir(out_path.parent, parents=True, exist_ok=True)
        touch(out_path, clobber=True)
        save_raster(feature_raster, out_path)

    def feature_exists(
        self,
        resolution: str,
        block_key: str,
        feature_name: str,
        time_point: str,
    ) -> bool:
        path = self.feature_path(resolution, block_key, feature_name, time_point)
        return path.exists()

    def list_features(
        self, resolution: str, block_key: str, time_point: str
    ) -> list[str]:
        block_dir = self.feature_path(resolution, block_key, "", time_point).parent
        return [p.stem for p in block_dir.glob("*.tif")]

    def load_feature(
        self,
        resolution: str,
        block_key: str,
        feature_name: str,
        time_point: str,
        subset_bounds: shapely.Polygon | None = None,
    ) -> rt.RasterArray:
        load_name = feature_name[4:] if feature_name[:3] == "log" else feature_name
        path = self.feature_path(resolution, block_key, load_name, time_point)
        feature = rt.load_raster(path, subset_bounds)
        if feature_name[:3] == "log":
            feature = np.log(1 + feature)
        return feature

    def training_data_root(self, resolution: str) -> Path:
        return self.resolution_root(resolution) / "training-data"

    def tile_training_data_root(self, resolution: str) -> Path:
        return self.training_data_root(resolution) / "tiles"

    def save_tile_training_data(
        self,
        resolution: str,
        tile_key: str,
        tile_gdf: gpd.GeoDataFrame,
        tile_area_weights: gpd.GeoDataFrame,
        tile_rasters: dict[str, rt.RasterArray],
    ) -> None:
        root = self.tile_training_data_root(resolution) / tile_key
        mkdir(root, exist_ok=True)

        for measure, raster in tile_rasters.items():
            raster_path = root / f"{measure}.tif"
            touch(raster_path, clobber=True)
            save_raster(raster, raster_path)

        gdf_path = root / "people_per_structure.parquet"
        touch(gdf_path, clobber=True)
        tile_gdf.to_parquet(gdf_path)

        paw_path = root / "pixel_area_weights.parquet"
        touch(paw_path, clobber=True)
        tile_area_weights.to_parquet(paw_path)

    def save_summary_people_per_structure(
        self,
        data: pd.DataFrame,
        resolution: str,
    ) -> None:
        root = self.training_data_root(resolution)
        path = root / "people_per_structure.parquet"
        touch(path, clobber=True)
        data.to_parquet(path)

    def load_people_per_structure(
        self, resolution: str, tile_key: str | None = None
    ) -> gpd.GeoDataFrame:
        if tile_key:
            root = self.tile_training_data_root(resolution) / tile_key
        else:
            root = self.training_data_root(resolution)
        return gpd.read_parquet(root / "people_per_structure.parquet")

    def load_pixel_area_weights(
        self, resolution: str, tile_key: str | None = None
    ) -> gpd.GeoDataFrame:
        if tile_key:
            root = self.tile_training_data_root(resolution) / tile_key
        else:
            root = self.training_data_root(resolution)
        return pd.read_parquet(root / "pixel_area_weights.parquet")

    def list_tile_training_data(self, resolution: str) -> list[str]:
        return [
            p.stem
            for p in self.tile_training_data_root(resolution).glob("*")
            if p.is_dir()
        ]

    def load_tile_training_data(
        self,
        resolution: str,
        tile_key: str,
        measure: str,
    ) -> rt.RasterArray:
        path = self.tile_training_data_root(resolution) / tile_key / f"{measure}.tif"
        return rt.load_raster(path)

    def model_root(self, resolution: str) -> Path:
        return self.resolution_root(resolution) / "models"

    def model_version_root(self, resolution: str, version: str) -> Path:
        return self.model_root(resolution) / version

    def make_model_version_root(
        self, resolution: str, version: str, *, exist_ok: bool = False
    ) -> Path:
        dirs = [
            self.model_version_root(resolution, version),
            self.raw_predictions_root(resolution, version),
            self.raking_factors_root(resolution, version),
            self.raked_census_root(resolution, version),
            self.raked_predictions_root(resolution, version),
            self.compiled_predictions_root(resolution, version),
        ]
        for path in dirs:
            mkdir(path, exist_ok=exist_ok)

        return self.model_version_root(resolution, version)

    def maybe_copy_version(
        self,
        resolution: str,
        version: str,
        copy_from_version: str | None,
    ) -> None:
        if copy_from_version is None:
            # Nothing to do
            return

        version_root = self.model_version_root(resolution, version)
        version_spec_path = self.model_specification_path(resolution, version)
        version_ckpt_path = self.model_checkpoint_path(resolution, version)
        version_preds_root = self.raw_predictions_root(resolution, version)

        copy_from_root = self.model_version_root(resolution, copy_from_version)
        copy_spec_path = self.model_specification_path(resolution, copy_from_version)
        copy_ckpt_path = self.model_checkpoint_path(resolution, copy_from_version)
        copy_preds_root = self.raw_predictions_root(resolution, copy_from_version)

        #################
        # Preconditions #
        #################
        # Basic checks
        if copy_from_version >= version:
            msg = "Cannot copy from a version that is the same or newer."
            raise ValueError(msg)

        if not copy_from_root.exists():
            msg = f"Cannot copy from non-existent version {copy_from_version}"
            raise ValueError(msg)

        if copy_preds_root.is_symlink():
            msg = f"Cannot copy from symlinked raw predictions root {copy_preds_root}"
            raise ValueError(msg)

        if version_root.exists() and not version_spec_path.exists():
            msg = f"Version {version} exists but has no specification file. This is an invalid directory state."
            raise ValueError(msg)

        # Have we already copied this version?
        if version_spec_path.exists():
            model_matches = version_ckpt_path.exists() and version_ckpt_path.samefile(
                copy_ckpt_path
            )
            predictions_match = (
                version_preds_root.exists()
                and version_preds_root.samefile(copy_preds_root)
            )
            if model_matches and predictions_match:
                # We've already copied this version, we'll make this a no-op
                return
            else:
                msg = f"Version {version} already exists but does not match copy-from version {copy_from_version}"
                raise ValueError(msg)

        # If we're here, everything should be safe for copying
        # Generate the new version directory
        self.make_model_version_root(resolution, version)

        # Copy the model spec
        copy_spec = yaml.safe_load(copy_spec_path.read_text())
        copy_spec["model_version"] = version
        copy_spec["output_root"] = str(version_root)
        with version_spec_path.open("w") as f:
            yaml.safe_dump(copy_spec, f)

        # Symlink the model checkpoint.
        version_ckpt_path.symlink_to(copy_ckpt_path.resolve())

        # Symlink the raw predictions root
        version_preds_root.rmdir()  # We've just made this as an empty directory
        version_preds_root.symlink_to(copy_preds_root)

    def model_specification_path(self, resolution: str, version: str) -> Path:
        return self.model_version_root(resolution, version) / "specification.yaml"

    def save_model_specification(
        self,
        model_spec: "ModelSpecification",
    ) -> None:
        # The version directory is reserved at launch (train.utils.reserve_versions),
        # so it already exists here.
        self.make_model_version_root(
            model_spec.resolution, model_spec.model_version, exist_ok=True
        )
        path = self.model_specification_path(
            model_spec.resolution, model_spec.model_version
        )
        touch(path)
        with path.open("w") as f:
            yaml.safe_dump(model_spec.model_dump(mode="json"), f)

    def load_model_specification(
        self, resolution: str, version: str
    ) -> "ModelSpecification":
        from rra_population_model.model.modeling.datamodel import ModelSpecification

        path = self.model_specification_path(resolution, version)
        with path.open() as f:
            spec = yaml.safe_load(f)
        return ModelSpecification.model_validate(spec)

    def model_checkpoint_path(self, resolution: str, version: str) -> Path:
        return self.model_version_root(resolution, version) / "best_model.ckpt"

    def load_model(self, resolution: str, version: str) -> "PPSModel":
        from rra_population_model.model.modeling.model import PPSModel

        ckpt_path = self.model_checkpoint_path(resolution, version)
        return PPSModel.load_from_checkpoint(ckpt_path)

    def raw_predictions_root(self, resolution: str, version: str) -> Path:
        return self.model_version_root(resolution, version) / "raw_predictions"

    def raw_prediction_path(
        self,
        block_key: str,
        time_point: str,
        model_spec: "ModelSpecification",
    ) -> Path:
        resolution = model_spec.resolution
        version = model_spec.model_version
        return (
            self.raw_predictions_root(resolution, version)
            / time_point
            / f"{block_key}.tif"
        )

    def list_raw_prediction_time_points(
        self, resolution: str, version: str
    ) -> list[str]:
        return [
            p.name
            for p in self.raw_predictions_root(resolution, version).iterdir()
            if p.is_dir()
        ]

    def save_raw_prediction(
        self,
        raster: rt.RasterArray,
        block_key: str,
        time_point: str,
        model_spec: "ModelSpecification",
    ) -> None:
        path = self.raw_prediction_path(block_key, time_point, model_spec)
        mkdir(path.parent, exist_ok=True)
        save_raster(raster, path)

    def load_raw_prediction(
        self,
        block_key: str,
        time_point: str,
        model_spec: "ModelSpecification",
    ) -> rt.RasterArray:
        path = self.raw_prediction_path(block_key, time_point, model_spec)
        return rt.load_raster(path)

    def raked_census_root(self, resolution: str, version: str) -> Path:
        return self.model_version_root(resolution, version) / "raked_census"

    def raked_census_path(
        self,
        iso3: str,
        time_point: str,
        census_time_point: str,
        model_spec: "ModelSpecification",
    ) -> Path:
        resolution = model_spec.resolution
        version = model_spec.model_version
        return (
            self.raked_census_root(resolution, version)
            / time_point
            / iso3
            / census_time_point
        )

    def save_raked_census(
        self,
        raster: rt.RasterArray,
        iso3: str,
        shape_id: str,
        time_point: str,
        census_time_point: str,
        model_spec: "ModelSpecification",
    ) -> None:
        path = self.raked_census_path(iso3, time_point, census_time_point, model_spec)
        mkdir(path, parents=True, exist_ok=True)
        save_raster(raster, path / f"{shape_id}.tif")

    def load_raked_census(
        self,
        iso3: str,
        shape_id: str,
        time_point: str,
        census_time_point: str,
        model_spec: "ModelSpecification",
        bounds: tuple[float, float, float, float] | None = None,
    ) -> rt.RasterArray:
        # A single admin's raster can span a huge, mostly-nodata extent -- tiny on
        # disk but gigabytes decompressed. Callers that only need a block-sized slice
        # pass ``bounds`` to cap the read. We first intersect ``bounds`` with the
        # raster's OWN extent (a cheap header read) so the read is minimal in both
        # directions: a giant admin is capped at the block slice, and a small admin
        # reads just its own extent instead of being padded up to the full window
        # (rt.load_raster reads boundless, which would otherwise inflate every small
        # admin to block size and blow up dense blocks).
        path = (
            self.raked_census_path(iso3, time_point, census_time_point, model_spec)
            / f"{shape_id}.tif"
        )
        if bounds is not None:
            with rasterio.open(path) as f:
                fb = f.bounds
            overlap = (
                max(bounds[0], fb.left),
                max(bounds[1], fb.bottom),
                min(bounds[2], fb.right),
                min(bounds[3], fb.top),
            )
            if overlap[0] < overlap[2] and overlap[1] < overlap[3]:
                bounds = overlap
            # else: no overlap with the raster's data extent (rare -- only a nodata
            # sliver of the admin reaches the block). Fall through with the original
            # bounds; the boundless read is all-nodata over the block, which the
            # caller drops. Rare enough not to bother avoiding the padded read.
        return rt.load_raster(path, bounds=bounds)

    def save_census_raking_metadata(
        self,
        task_admins: gpd.GeoDataFrame,
        census_weights: pd.DataFrame,
        census_tasks: pd.DataFrame,
        model_spec: "ModelSpecification",
    ) -> None:
        resolution = model_spec.resolution
        version = model_spec.model_version
        root = self.raked_census_root(resolution, version)
        task_admins.to_parquet(root / "task_admins.parquet")
        census_weights.to_parquet(root / "weights.parquet")
        census_tasks.to_parquet(root / "tasks.parquet")

    def load_census_raking_inputs(
        self,
        model_spec: "ModelSpecification",
        *,
        iso3: str | None = None,
        census_time_point: str | None = None,
        task_parent_id: str | None = None,
    ) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
        """Load the census-raking task metadata.

        A single parallel task only needs its own row; pass ``iso3`` (and
        optionally ``census_time_point`` / ``task_parent_id``) to push those down
        as a read filter and avoid materializing the full ~1.6 GB task_admins
        parquet. With no filters the whole table is loaded (used by the rake stage,
        which needs every task_admin intersecting a block).
        """
        resolution = model_spec.resolution
        version = model_spec.model_version
        root = self.raked_census_root(resolution, version)
        filters = [
            (col, "==", val)
            for col, val in [
                ("iso3", iso3),
                ("census_time_point", census_time_point),
                ("task_parent_id", task_parent_id),
            ]
            if val is not None
        ]
        task_admins = gpd.read_parquet(
            root / "task_admins.parquet", filters=filters or None
        )
        weight_filters = [("iso3", "==", iso3)] if iso3 is not None else None
        census_weights = pd.read_parquet(
            root / "weights.parquet", filters=weight_filters
        )
        return task_admins, census_weights

    def load_census_raking_tasks(
        self,
        model_spec: "ModelSpecification",
    ) -> pd.DataFrame:
        resolution = model_spec.resolution
        version = model_spec.model_version
        root = self.raked_census_root(resolution, version)
        census_tasks = pd.read_parquet(root / "tasks.parquet")
        return census_tasks

    def census_rf_prior_path(
        self, iso3: str, census_time_point: str, model_spec: "ModelSpecification"
    ) -> Path:
        root = self.raked_census_root(model_spec.resolution, model_spec.model_version)
        return root / "rf_prior" / f"{iso3}_{census_time_point}.parquet"

    def save_census_rf_prior(
        self,
        rf_prior: pd.DataFrame,
        iso3: str,
        census_time_point: str,
        model_spec: "ModelSpecification",
    ) -> None:
        """Persist one census's RF pooling prior (written by the census_rf
        pre-stage): per task parent M_p at the census time point, plus the
        country aggregates and RF_country the census_rake tasks pool toward."""
        path = self.census_rf_prior_path(iso3, census_time_point, model_spec)
        mkdir(path.parent, parents=True, exist_ok=True)
        # Write-then-rename: the orchestrator skips this pre-stage when the
        # file exists, so a task killed mid-write must not leave a partial
        # parquet behind (it would be skipped over forever and fail every
        # census_rake task for this census).
        tmp_path = path.with_suffix(".parquet.tmp")
        rf_prior.to_parquet(tmp_path)
        tmp_path.replace(path)

    def load_census_rf_prior(
        self,
        iso3: str,
        census_time_point: str,
        model_spec: "ModelSpecification",
    ) -> pd.DataFrame:
        path = self.census_rf_prior_path(iso3, census_time_point, model_spec)
        if not path.exists():
            msg = (
                f"No RF prior for {iso3} {census_time_point} at {path}; run the "
                "census_rake orchestrator (its census_rf pre-stage writes it) "
                "before running census_rake tasks directly."
            )
            raise FileNotFoundError(msg)
        return pd.read_parquet(path)

    def raked_census_table_path(
        self,
        iso3: str,
        task_parent_id: str,
        census_time_point: str,
        model_spec: "ModelSpecification",
    ) -> Path:
        root = self.raked_census_root(model_spec.resolution, model_spec.model_version)
        return root / "tables" / iso3 / census_time_point / f"{task_parent_id}.parquet"

    def save_raked_census_table(
        self,
        shape_table: pd.DataFrame,
        iso3: str,
        task_parent_id: str,
        census_time_point: str,
        model_spec: "ModelSpecification",
    ) -> None:
        """Persist a census_rake task's per-shape table (census, base, and
        rf_parent, plus per written time point: predicted shape_population,
        built, raked totals, and on-pixel counts) -- the exact unit-level
        values behind the rasters, for validation and audits."""
        path = self.raked_census_table_path(
            iso3, task_parent_id, census_time_point, model_spec
        )
        mkdir(path.parent, parents=True, exist_ok=True)
        shape_table.to_parquet(path)

    def load_raked_census_table(
        self,
        iso3: str,
        task_parent_id: str,
        census_time_point: str,
        model_spec: "ModelSpecification",
    ) -> pd.DataFrame:
        path = self.raked_census_table_path(
            iso3, task_parent_id, census_time_point, model_spec
        )
        return pd.read_parquet(path)

    def raking_factors_root(self, resolution: str, version: str) -> Path:
        return self.model_version_root(resolution, version) / "raking_factors"

    def raking_factor_path(
        self,
        time_point: str,
        model_spec: "ModelSpecification",
        stage: str | None = None,
    ) -> Path:
        # ``stage`` selects the single-write pipeline layout: "initial" (factors
        # from raw predictions) or "final" (factors from the census-spliced field).
        # Left as None it reads the legacy top-level layout, where the flat file
        # holds whichever pass last wrote it -- so old code reading old versions
        # runs as-is, while code asking for a stage on a pre-stage version fails
        # loudly instead of silently getting the wrong pass (no fallback).
        root = self.raking_factors_root(model_spec.resolution, model_spec.model_version)
        if stage is not None:
            if stage not in ("initial", "final"):
                msg = f"Invalid raking factor stage: {stage}"
                raise ValueError(msg)
            root = root / stage
        return root / f"{time_point}.parquet"

    def list_raking_factor_time_points(
        self, resolution: str, version: str, stage: str | None = None
    ) -> list[str]:
        root = self.raking_factors_root(resolution, version)
        if stage is not None:
            root = root / stage
        return [
            p.stem for p in root.iterdir() if p.is_file() and p.suffix == ".parquet"
        ]

    def save_raking_factors(
        self,
        raking_factors: gpd.GeoDataFrame,
        time_point: str,
        model_spec: "ModelSpecification",
        stage: str | None = None,
    ) -> None:
        path = self.raking_factor_path(time_point, model_spec, stage)
        mkdir(path.parent, parents=True, exist_ok=True)
        touch(path, clobber=True)
        raking_factors.to_parquet(path)

    def load_raking_factors(
        self,
        time_point: str,
        model_spec: "ModelSpecification",
        *,
        stage: str | None = None,
        **kwargs: Any,
    ) -> gpd.GeoDataFrame:
        path = self.raking_factor_path(time_point, model_spec, stage)
        return gpd.read_parquet(path, **kwargs)

    def raked_predictions_root(self, resolution: str, version: str) -> Path:
        return self.model_version_root(resolution, version) / "raked_predictions"

    def raked_prediction_path(
        self, block_key: str, time_point: str, model_spec: "ModelSpecification"
    ) -> Path:
        resolution = model_spec.resolution
        version = model_spec.model_version
        return (
            self.raked_predictions_root(resolution, version)
            / time_point
            / f"{block_key}.tif"
        )

    def list_raked_prediction_time_points(
        self, resolution: str, version: str
    ) -> list[str]:
        return [
            p.name
            for p in self.raked_predictions_root(resolution, version).iterdir()
            if p.is_dir()
        ]

    def save_raked_prediction(
        self,
        raster: rt.RasterArray,
        block_key: str,
        time_point: str,
        model_spec: "ModelSpecification",
    ) -> None:
        path = self.raked_prediction_path(block_key, time_point, model_spec)
        mkdir(path.parent, exist_ok=True)
        save_raster(raster, path)

    def load_raked_prediction(
        self,
        block_key: str,
        time_point: str,
        model_spec: "ModelSpecification",
        subset_bounds: shapely.Polygon | None = None,
    ) -> rt.RasterArray:
        path = self.raked_prediction_path(block_key, time_point, model_spec)
        raster = rt.load_raster(path, subset_bounds)
        return raster

    def gbd_raked_predictions_root(self, resolution: str, version: str) -> Path:
        # On-demand product (raw x initial raking factor, no census splice) used by
        # the pseudo-OOS validation; the core pipeline never reads it, so a partial
        # set of time points is fine.
        return self.model_version_root(resolution, version) / "gbd_raked_predictions"

    def gbd_raked_prediction_path(
        self, block_key: str, time_point: str, model_spec: "ModelSpecification"
    ) -> Path:
        resolution = model_spec.resolution
        version = model_spec.model_version
        return (
            self.gbd_raked_predictions_root(resolution, version)
            / time_point
            / f"{block_key}.tif"
        )

    def list_gbd_raked_prediction_time_points(
        self, resolution: str, version: str
    ) -> list[str]:
        return [
            p.name
            for p in self.gbd_raked_predictions_root(resolution, version).iterdir()
            if p.is_dir()
        ]

    def save_gbd_raked_prediction(
        self,
        raster: rt.RasterArray,
        block_key: str,
        time_point: str,
        model_spec: "ModelSpecification",
    ) -> None:
        path = self.gbd_raked_prediction_path(block_key, time_point, model_spec)
        mkdir(path.parent, parents=True, exist_ok=True)
        save_raster(raster, path)

    def load_gbd_raked_prediction(
        self,
        block_key: str,
        time_point: str,
        model_spec: "ModelSpecification",
        subset_bounds: shapely.Polygon | None = None,
    ) -> rt.RasterArray:
        path = self.gbd_raked_prediction_path(block_key, time_point, model_spec)
        return rt.load_raster(path, subset_bounds)

    def compiled_predictions_root(
        self, resolution: str, version: str, measure: str = ""
    ) -> Path:
        return (
            self.model_version_root(resolution, version)
            / "compiled_predictions"
            / measure
        )

    def compiled_prediction_path(
        self,
        group_key: str,
        time_point: str,
        model_spec: "ModelSpecification",
        measure: str = "",
    ) -> Path:
        resolution = model_spec.resolution
        version = model_spec.model_version
        return (
            self.compiled_predictions_root(resolution, version, measure)
            / time_point
            / f"{group_key}.tif"
        )

    def compiled_prediction_vrt_path(
        self, time_point: str, model_spec: "ModelSpecification", measure: str = ""
    ) -> Path:
        resolution = model_spec.resolution
        version = model_spec.model_version
        return (
            self.compiled_predictions_root(resolution, version, measure)
            / time_point
            / "index.vrt"
        )

    def list_compiled_prediction_time_points(
        self, resolution: str, version: str, measure: str = ""
    ) -> list[str]:
        return [
            p.name
            for p in self.compiled_predictions_root(
                resolution, version, measure
            ).iterdir()
            if p.is_dir()
        ]

    def list_compiled_prediction_time_point_group_keys(
        self, resolution: str, version: str, time_point: str, measure: str = ""
    ) -> list[str]:
        return [
            p.name.replace(".tif", "")
            for p in (
                self.compiled_predictions_root(resolution, version, measure)
                / time_point
            ).glob("*.tif")
        ]

    def save_compiled_prediction(
        self,
        raster: rt.RasterArray,
        group_key: str,
        time_point: str,
        model_spec: "ModelSpecification",
        measure: str = "",
        **save_kwargs: Any,
    ) -> None:
        path = self.compiled_prediction_path(group_key, time_point, model_spec, measure)
        mkdir(path.parent, exist_ok=True, parents=True)
        save_raster_to_cog(raster, path, **save_kwargs)

    def load_compiled_prediction(
        self,
        group_key: str,
        time_point: str,
        model_spec: "ModelSpecification",
        measure: str = "",
    ) -> rt.RasterArray:
        path = self.compiled_prediction_path(group_key, time_point, model_spec, measure)
        return rt.load_raster(path)

    def validation_root(self, resolution: str, version: str) -> Path:
        return self.model_version_root(resolution, version) / "validation"

    def raw_validation_path(
        self, resolution: str, version: str, block_key: str, time_point: str
    ) -> Path:
        return (
            self.validation_root(resolution, version)
            / time_point
            / f"{block_key}.parquet"
        )

    def save_raw_validation_data(
        self,
        validation_data: pd.DataFrame,
        resolution: str,
        version: str,
        block_key: str,
        time_point: str,
    ) -> None:
        path = self.raw_validation_path(resolution, version, block_key, time_point)
        mkdir(path.parent, exist_ok=True, parents=True)
        save_parquet(validation_data, path)

    def load_raw_validation_data(
        self,
        resolution: str,
        version: str,
        block_key: str,
        time_point: str,
    ) -> pd.DataFrame:
        path = self.raw_validation_path(resolution, version, block_key, time_point)
        return pd.read_parquet(path)

    def compiled_validation_path(
        self, resolution: str, version: str, time_point: str
    ) -> Path:
        return (
            self.validation_root(resolution, version) / time_point / "compiled.parquet"
        )

    def save_compiled_validation_data(
        self,
        compiled_data: pd.DataFrame,
        resolution: str,
        version: str,
        time_point: str,
    ) -> None:
        path = self.compiled_validation_path(resolution, version, time_point)
        mkdir(path.parent, exist_ok=True, parents=True)
        save_parquet(compiled_data, path)

    def load_compiled_validation_data(
        self,
        resolution: str,
        version: str,
        time_point: str,
    ) -> pd.DataFrame:
        path = self.compiled_validation_path(resolution, version, time_point)
        return pd.read_parquet(path)

    @property
    def results(self) -> Path:
        return Path(self.root, "results")

    @property
    def figure_results(self) -> Path:
        return Path(self.root / "figure_results")

    def country_data_root(self, resolution: str, version: str) -> Path:
        return self.root / "country_data" / f"{resolution}m" / version

    def country_data_path(
        self, resolution: str, version: str, ihme_loc_id: str, time_point: str
    ) -> Path:
        return (
            self.country_data_root(resolution, version)
            / ihme_loc_id
            / f"{ihme_loc_id}_{time_point}.tif"
        )

    def save_country_data(
        self,
        raster: rt.RasterArray,
        resolution: str,
        version: str,
        ihme_loc_id: str,
        time_point: str,
    ) -> None:
        path = self.country_data_path(resolution, version, ihme_loc_id, time_point)
        mkdir(path.parent, exist_ok=True, parents=True)
        save_raster(raster, path)

    @property
    def itu(self) -> Path:
        return Path(self.root, "itu")

    @property
    def itu_results(self) -> Path:
        return self.itu / "results"

    def save_itu_results(
        self, raster: rt.RasterArray, iso3: str, model_spec: "ModelSpecification"
    ) -> None:
        resolution = model_spec.resolution
        model_name = model_spec.model_version
        out_path = self.itu_results / f"{resolution}m" / model_name / f"{iso3}.tif"
        mkdir(out_path.parent, exist_ok=True, parents=True)
        save_raster(raster, out_path)

    @property
    def population_covariates(self) -> Path:
        return pmc.POPULATION_COVARIATE_ROOT

    @property
    def overture_covariates(self) -> Path:
        return self.population_covariates / "overture"

    def list_overture_covariates(self) -> dict[str, list[str]]:
        covariates = {}
        for overture_class_dir in self.overture_covariates.iterdir():
            if overture_class_dir.is_dir():
                overture_class = overture_class_dir.name
                overture_types = [f.stem for f in overture_class_dir.glob("*.parquet")]
                covariates[overture_class] = sorted(overture_types)
        return covariates

    @property
    def open_building_map_covariates(self) -> Path:
        return self.population_covariates / "open_building_map" / pmc.OBM_VERSION

    def open_building_map_covariate_path(
        self,
        resolution: str,
        block_key: str,
        parent_building_type: str,
        measure: str,
    ) -> Path:
        return (
            self.open_building_map_covariates
            / f"{resolution}m"
            / block_key
            / f"{parent_building_type}_{measure}.tif"
        )

    def load_open_building_map_covariate(
        self,
        resolution: str,
        block_key: str,
        parent_building_type: str,
        measure: str,
    ) -> rt.RasterArray:
        path = self.open_building_map_covariate_path(
            resolution, block_key, parent_building_type, measure
        )
        return rt.load_raster(path)

    def list_open_building_map_blocks(self, resolution: str) -> list[str]:
        """List the blocks the OBM covariate covers.

        Only blocks with OBM coverage are written, so this is the right task list
        for the feature step; the modeling frame is a superset.
        """
        root = self.open_building_map_covariates / f"{resolution}m"
        return sorted(p.name for p in root.iterdir() if p.is_dir())

    @property
    def open_building_map_stats(self) -> Path:
        """Per-pixel OBM building statistics.

        Written by rra-population-covariates (`pcrun process open_building_map_stats`).
        """
        return self.population_covariates / "open_building_map_stats" / pmc.OBM_VERSION

    def open_building_map_stats_path(
        self,
        resolution: str,
        block_key: str,
        method: str,
        measure: str,
    ) -> Path:
        if method not in pmc.OBM_STATS_METHODS:
            msg = f"Unknown method {method!r}; expected one of {pmc.OBM_STATS_METHODS}."
            raise ValueError(msg)
        return (
            self.open_building_map_stats
            / f"{resolution}m"
            / block_key
            / method
            / f"{measure}.tif"
        )

    def load_open_building_map_stats(
        self,
        resolution: str,
        block_key: str,
        method: str,
        measure: str,
    ) -> rt.RasterArray:
        """Load one OBM building statistic for a block.

        `method` is "portion" (each pixel gets the piece of every building inside it)
        or "overlap" (each pixel gets every building it touches, whole). `measure` is
        a layer name such as "count", "area_mean" or "perimeter_sd".
        """
        path = self.open_building_map_stats_path(resolution, block_key, method, measure)
        return rt.load_raster(path)


def bounds_to_bbox(bounds: Bounds | None) -> BBox | None:
    if isinstance(bounds, shapely.Polygon | shapely.MultiPolygon):
        bbox = bounds.bounds
    elif isinstance(bounds, tuple):
        bbox = bounds
    elif bounds is None:
        bbox = None
    else:
        msg = f"Invalid bounds type: {type(bounds)}"
        raise TypeError(msg)
    return bbox  # type: ignore[no-any-return]


def save_parquet(
    data: pd.DataFrame | gpd.GeoDataFrame,
    output_path: str | Path,
) -> None:
    """Save a pandas DataFrame or GeoDataFrame to a parquet file."""
    touch(output_path, clobber=True)
    data.to_parquet(output_path)


def save_raster(
    raster: rt.RasterArray,
    output_path: str | Path,
    num_cores: int = 1,
    **kwargs: Any,
) -> None:
    """Save a raster to a file with standard parameters."""
    save_params = {
        "tiled": True,
        "blockxsize": 512,
        "blockysize": 512,
        "compress": "ZSTD",
        "predictor": 2,  # horizontal differencing
        "num_threads": num_cores,
        "bigtiff": "yes",
        **kwargs,
    }
    touch(output_path, clobber=True)
    raster.to_file(output_path, **save_params)


def save_raster_to_cog(
    raster: rt.RasterArray,
    output_path: str | Path,
    num_cores: int = 1,
    resampling: str = "nearest",
) -> None:
    """Save a raster to a COG file."""
    cog_save_params = {
        "driver": "COG",
        "overview_resampling": resampling,
    }
    save_raster(raster, output_path, num_cores, **cog_save_params)
