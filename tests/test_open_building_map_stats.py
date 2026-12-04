from pathlib import Path

import pytest

from rra_population_model import constants as pmc
from rra_population_model.data import PopulationModelData


def test_open_building_map_stats_path_matches_covariate_layout(tmp_path: Path) -> None:
    pm_data = PopulationModelData(tmp_path)

    path = pm_data.open_building_map_stats_path(
        "40", "B-0076X-0006Y", "portion", "area_mean"
    )

    assert path == (
        pmc.POPULATION_COVARIATE_ROOT
        / "open_building_map_stats"
        / pmc.OBM_VERSION
        / "40m"
        / "B-0076X-0006Y"
        / "portion"
        / "area_mean.tif"
    )


def test_open_building_map_stats_path_rejects_unknown_method(tmp_path: Path) -> None:
    pm_data = PopulationModelData(tmp_path)

    with pytest.raises(ValueError, match="Unknown method"):
        pm_data.open_building_map_stats_path("40", "B-0076X-0006Y", "centroid", "count")
