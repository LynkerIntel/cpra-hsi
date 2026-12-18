import logging
import time
import yaml
import subprocess
import xarray as xr
import numpy as np
import geopandas as gpd
import pandas as pd
import shutil
import re
import glob
import os
import gc
import copy
from typing import Optional
import rioxarray  # used for tif output
import rasterio.crs
from pathlib import Path

from datetime import datetime
import matplotlib.pyplot as plt

from output_vars import get_veg_variables

import veg_logic
import hydro_logic
import logging_setup
import plotting
import utils

from logging_setup import get_logger


class VegTransition:
    """The Vegetation Transition Model.

    Vegetation zones are calculated independently, then combined into single
    non-overlapping array for each timestep.

    Example usage found in `./run.ipynb`

    Notes: two dimensinal np.ndarray are used as default, with xr.Dataset for cases
    where time series awareness is needed (i.e. subsetting WSE data). vegetation numpy
    arrays are dtype float32 by default, because int types have limited interoperability
    with the np.nan type, which is needed.


    Attributes: (only state variables listed)
    -----------
        self.veg_type
        self.maturity
        self.pct_mast_hard
        self.pct_mast_soft
        self.pct_no_mast
        self.salinity

    Methods
    -------
    step():
        Advances the vegetation model by a single timestep.
    run():
        Run the vegetation model, using settings and data defined in `veg_config.yaml`
    """

    def __init__(self, config_file: str, log_level: int = logging.INFO):
        """
        Initialize by setting up logger, loading resource paths, and creating empty
        arrays for state variables. State variables are:

        Parameters:
        -----------
        config_file : str
            Path to configuration YAML
        log_level : int
            Level of vebosity for logging.
        """
        self.sim_start_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.config_path = config_file

        with open(config_file, "r") as file:
            self.config = yaml.safe_load(file)

        # fetch raster data paths
        self.dem_path = self.config["raster_data"].get("dem_path")
        self.wse_directory_path = self.config["raster_data"].get(
            "wse_directory_path"
        )
        self.hydro_domain_path = self.config["raster_data"].get(
            "hydro_domain_raster"
        )
        self.stage_input_path = self.config["raster_data"].get(
            "stage_input_path"
        )
        self.salinity_input_path = self.config["raster_data"].get(
            "salinity_input_path"
        )
        self.veg_base_path = self.config["raster_data"].get("veg_base_raster")
        self.veg_keys_path = self.config["raster_data"].get("veg_keys")
        self.wpu_grid_path = self.config["raster_data"].get("wpu_grid_path")
        self.initial_maturity_path = self.config["raster_data"].get(
            "initial_maturity"
        )

        # polygon data
        self.wpu_polygons = self.config["polygon_data"].get("wpu_polygons")

        # simulation
        self.water_year_start = self.config["simulation"].get(
            "water_year_start"
        )
        self.water_year_end = self.config["simulation"].get("water_year_end")
        self.netcdf_hydro = self.config["simulation"].get("daily_hydro")
        self.years_mapping = self.config["simulation"].get("years_mapping")

        # metadata
        self.metadata = self.config["metadata"]
        self.scenario_type = self.config["metadata"].get(
            "scenario", ""
        )  # empty str if missing

        # output
        self.output_base_dir = self.config["output"].get("output_base")

        # Pretty-print the configuration
        config_pretty = yaml.dump(
            self.config, default_flow_style=False, sort_keys=False
        )

        # NetCDF data output
        sim_length = self.water_year_end - self.water_year_start

        self.file_params = {
            "model": self.metadata.get(
                "model"
            ),  # which model to run: one of VEG or HSI
            "hydro_source_model": self.metadata.get(
                "hydro_source_model"
            ),  # one of: HEC, MIK, or D3D
            "hydro_source_model_versions": self.metadata.get(
                "hydro_source_model_versions"
            ),  # per-variable version map, e.g. {"STAGE": "V1", "WTEMP": "V2", ...}
            "water_year": "WY99",  # default for now, may be needed
            "sea_level_condition": self.metadata.get("sea_level_condition"),
            "flow_scenario": self.metadata.get("flow_scenario"),
            "input_group": self.metadata.get("input_group"),
            "output_group": self.metadata.get("output_group"),
            "wpu": "AB",
            "io_type": "O",
            "time_freq": "ANN",  # for annual output
            "year_range": (
                f"00_{str(sim_length + 1).zfill(2)}"
            ),  # 00 start (initial conditions)
            "output_version": self.metadata.get("output_version"),
        }

        # Generate filename early so it's available for logger and metadata files
        self.file_name = utils.generate_filename(
            params=self.file_params,
            hydro_source_model=self.file_params["hydro_source_model"],
        )

        self._create_output_dirs()
        self.current_timestep = None
        self._setup_logger(log_level)
        self.timestep_output_dir = None

        # load sequence mapping (used for daily hydro data input)
        self.sequence_mapping = utils.load_sequence_csvs("./sequences/")

        # Log the configuration
        self._logger.info("Loaded Configuration:\n%s", config_pretty)
        self._get_git_commit_hash()

        self.dem = self._load_dem()
        self.hydro_domain = self._load_hydro_domain_raster()

        self.initial_veg_type = self._load_veg_initial_raster()  # static
        self.veg_type = self._load_veg_initial_raster()  # dynamic
        self.static_veg = self._load_veg_initial_raster(
            return_static_veg_only=True
        )
        self.veg_keys = self._load_veg_keys()

        self.maturity = self._load_initial_maturity_raster()
        # self.wse = None
        self.water_depth = None
        self.veg_ts_out = None  # xarray output for timestep
        self.salinity_annual_mean = None

        self.dem_at_blr = utils.get_raster_value_at_point(
            self.dem_path, 626304.02, 3350717.43
        )

        self.flood_pulse = None
        self.flood_pulse_freq = 0
        self.pulse_freq_metric = []
        self.low_water_refuge = None

        # initialize partial update arrays as None
        # self.veg_type_update_1 = None
        # self.veg_type_update_2 = None
        # self.veg_type_update_3 = None
        # self.veg_type_update_4 = None
        # self.veg_type_update_5 = None
        # self.veg_type_update_6 = None
        # self.veg_type_update_7 = None
        # self.veg_type_update_8 = None
        # self.veg_type_update_9 = None
        # self.veg_type_update_10 = None

        # self.pct_mast_hard = template
        # self.pct_mast_soft = template
        # self.pct_no_mast = template

        self._create_output_file()

    def _setup_logger(self, log_level=logging.INFO):
        """Route this run's logging to its own output folder.

        Handlers belong to the run, not to the module: they are attached to
        the package root logger here and removed in `close`, so several
        runs sharing a process never write into each other's log files.
        """
        # `type(self).__module__` so an HSI run is tagged `vegprocessor.hsi`
        # rather than the module this method happens to be defined in
        self._logger = get_logger(type(self).__module__)

        # safety net: a previous run that was not closed (no `with`, or an
        # interpreter session that kept the instance alive) would otherwise
        # keep its file handler attached and receive this run's messages
        self.close()

        self._log_handlers = logging_setup.attach_run_handlers(
            output_dir=self.output_dir_path,
            file_name=self.file_name,
            log_level=log_level,
        )
        self._logger.info("Logger setup complete.")

    def close(self) -> None:
        """Detach this run's log handlers.

        Called automatically when the model is used as a context manager.
        Safe to call more than once.
        """
        handlers = getattr(self, "_log_handlers", None)
        if handlers:
            logging_setup.detach_run_handlers(handlers)
        self._log_handlers = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False

    @property
    def current_timestep(self):
        """Current model timestep, or None outside the run loop."""
        return self._current_timestep

    @current_timestep.setter
    def current_timestep(self, timestep):
        # keep the timestep tagged onto log records in sync with the model,
        # for records raised anywhere in the package
        self._current_timestep = timestep
        logging_setup.set_timestep(timestep)

    def _get_git_commit_hash(self):
        """Retrieve the current Git commit hash for the repository."""
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=os.path.dirname(
                    self.config_path
                ),  # Ensure it's run in the repo directory
                capture_output=True,
                text=True,
                check=True,
            )
            result = result.stdout.strip()
            self._logger.info(f"Model code version from git: {result}")

        except subprocess.CalledProcessError as e:
            self._logger.warning("Unable to fetch Git commit hash: %s", e)
            return "unknown"

    def step(self, timestep: pd.DatetimeTZDtype):
        """Advance the transition model by one step.

        Parameters:
        -----------
            timestep : pd.DatetimeTZDtype
                The current model timestep.
            counter : int
                Integer representation of timestep.
            simulation_period: int
                The length of the simulation. i.e. 25 years for a single
                scenario run.
        """
        self.current_timestep = timestep  # Set the current timestep
        self.wy = timestep.year

        self._logger.info("starting timestep: %s", timestep)
        self._create_timestep_dir(timestep)

        # copy existing veg types
        veg_type_in = self.veg_type.copy()
        self.water_depth = self._load_depth_general(self.wy)

        # quality of fisheries habitat metrics
        self.flood_pulse = self.calculate_flood_pulse()
        self.low_water_refuge = self.calculate_low_water_refuge()
        self.pulse_freq_metric.append(
            {
                "timestep": timestep,
                "flood_pulse_frequency": float(self.flood_pulse_freq),
            }
        )

        self._get_annual_avg_salinity()
        self.create_qc_arrays()

        # important: mask areas outside of domain before calculating transition:
        self._logger.info("Masking veg type array to domain.")
        self.veg_type = np.where(self.hydro_domain, self.veg_type, np.nan)

        # note: arrays are named for their starting veg type
        self.zone_v = veg_logic.zone_v(
            self.veg_type,
            self.water_depth,
            self.timestep_output_dir_figs,
            logger=self._logger,
        )
        self.zone_iv = veg_logic.zone_iv(
            self.veg_type,
            self.water_depth,
            self.timestep_output_dir_figs,
            logger=self._logger,
        )
        self.zone_iii = veg_logic.zone_iii(
            self.veg_type,
            self.water_depth,
            self.timestep_output_dir_figs,
            logger=self._logger,
        )
        self.zone_ii = veg_logic.zone_ii(
            self.veg_type,
            self.water_depth,
            self.timestep_output_dir_figs,
            logger=self._logger,
        )
        self.fresh_shrub = veg_logic.fresh_shrub(
            self.veg_type,
            self.water_depth,
            self.timestep_output_dir_figs,
            logger=self._logger,
        )
        self.fresh_marsh = veg_logic.fresh_marsh(
            self.veg_type,
            self.water_depth,
            self.timestep_output_dir_figs,
            self.salinity_annual_mean,
            logger=self._logger,
        )
        self.intermediate_marsh = veg_logic.intermediate_marsh(
            self.veg_type,
            self.water_depth,
            self.timestep_output_dir_figs,
            self.salinity_annual_mean,
            logger=self._logger,
        )
        self.brackish_marsh = veg_logic.brackish_marsh(
            self.veg_type,
            self.water_depth,
            self.timestep_output_dir_figs,
            self.salinity_annual_mean,
            logger=self._logger,
        )
        self.saline_marsh = veg_logic.saline_marsh(
            self.veg_type,
            self.water_depth,
            self.timestep_output_dir_figs,
            self.salinity_annual_mean,
            logger=self._logger,
        )
        self.water = veg_logic.water(
            self.veg_type,
            self.water_depth,
            self.timestep_output_dir_figs,
            self.salinity_annual_mean,
            logger=self._logger,
        )

        # stack partial update arrays for each zone
        # the final arrays is the static pixels that
        # are within the VegTransition domain, but
        # outside of the HEC-RAS domain.
        stacked_veg = np.stack(
            (
                self.zone_v["veg_type"],
                self.zone_iv["veg_type"],
                self.zone_iii["veg_type"],
                self.zone_ii["veg_type"],
                self.fresh_shrub["veg_type"],
                self.fresh_marsh["veg_type"],
                self.intermediate_marsh["veg_type"],
                self.brackish_marsh["veg_type"],
                self.saline_marsh["veg_type"],
                self.water["veg_type"],
            )
        )

        if utils.has_overlapping_non_nan(stacked_veg):
            raise ValueError(
                "New vegetation stacked arrays cannot have overlapping values."
            )

        # combine arrays while preserving NaN
        self._logger.info("Combining new vegetation types into full array.")
        self.veg_type = np.full_like(self.zone_v["veg_type"], np.nan)
        for layer in stacked_veg:
            self.veg_type = np.where(
                np.isnan(self.veg_type), layer, self.veg_type
            )

        self._calculate_maturity(veg_type_in)

        # serialize state variables: veg_type, maturity, mast %
        self._logger.info("saving state variables for timestep.")
        self._append_veg_vars_to_netcdf(timestep=self.current_timestep)

        self._logger.info("completed timestep: %s", timestep)
        self.current_timestep = None
        self.water_depth = None

        # clean up mpl objects
        plt.cla()
        plt.clf()
        plt.close("all")
        gc.collect()

    def run(self):
        """
        Run the vegetation transition model, with parameters defined in the configuration file.

        Start and end parameters are year, and handled as ints. No other frequency currently possible.
        """
        default_backend = plt.get_backend()

        try:
            # change to non-gui backend to prevent
            # memory leak if running in notebook
            plt.switch_backend("Agg")

            self._logger.info(
                "Starting simulation at %s. Period: %s - %s",
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                self.water_year_start,
                self.water_year_end,
            )

            # plus 1 to make inclusive
            simulation_period = range(
                self.water_year_start, self.water_year_end + 1
            )
            self._logger.info(
                "Running model for: %s timesteps", len(simulation_period)
            )

            for i, wy in enumerate(simulation_period):
                self.step(
                    timestep=pd.to_datetime(f"{wy}-10-01"),
                )

            self._logger.info("Simulation complete")
            del self.water_depth

        finally:
            plt.switch_backend(default_backend)

    def _load_dem(self, cell: bool = False) -> np.ndarray:
        """Load project domain DEM.

        Params
        ------
        cell : bool
            If DEM should be downscaled to 480m cell size, default False

        Return
        ------
        domain : np.ndarray
            model domain in 60m or 480m resolution.
        """
        ds = xr.open_dataset(self.dem_path)
        ds = ds.squeeze(drop="band_data")
        da = ds.to_dataarray(dim="band")
        self._logger.info("Loaded DEM")

        if cell:
            da = da.coarsen(y=8, x=8, boundary="pad").mean()

        return da[0].to_numpy()

    def _get_hydro_netcdf_path(
        self, water_year: int, hydro_variable: str = "STAGE"
    ) -> tuple[str, int]:
        """
        Generate the path to the hydro NetCDF file for a given water year.

        This method uses the sequence mapping and years mapping to determine
        the correct analog year, then constructs the file path following the
        AMP naming convention.

        Parameters
        -----------
        water_year : int
            Model timestep (as water year) used to select the correct analog year.
        hydro_variable : str, optional
            The hydro variable to load (e.g., "STAGE", "SALINITY"). Default is "STAGE".

        Returns
        --------
        tuple[str, int]
            A tuple containing:
            - nc_path: Full path to the NetCDF file
            - analog_year: The analog year as a 4-digit integer (e.g., 2020)
        """
        if hydro_variable == "STAGE":
            variable_base_path = self.stage_input_path
        elif hydro_variable == "SALINITY":
            variable_base_path = self.salinity_input_path
        elif hydro_variable == "WTEMP":
            variable_base_path = self.wtemp_input_path
        elif hydro_variable == "VELOCITY":
            variable_base_path = self.velocity_input_path
        elif hydro_variable == "FLOWEXCH":
            variable_base_path = self.flowexch_input_path
        elif hydro_variable == "SSC":
            variable_base_path = self.ssc_input_path
        elif hydro_variable == "DO":
            variable_base_path = self.do_input_path
        elif hydro_variable == "SEDFLUX":
            variable_base_path = self.sedflux_input_path
        elif hydro_variable == "BSS":
            variable_base_path = self.bss_input_path
        else:
            raise ValueError(
                "must be one of: STAGE, SALINITY, WTEMP, VELOCITY, FLOWEXCH, SSC, DO, BSS, SEDFLUX"
            )

        quintile = self.sequence_mapping[water_year]
        analog_year_str = self.years_mapping[quintile]
        # Convert 2-digit year string to 4-digit year integer (e.g., "20" -> 2020)
        # TODO: WARNING: This assumes model years are all > 2000... which should be fine
        # for this project. We probable should go back to using YYYY in the config,
        # and the truncating for this purpose.
        analog_year = int(f"20{analog_year_str}")

        model = (
            "XGB"
            if hydro_variable == "DO"
            else self.file_params["hydro_source_model"]
        )
        versions = self.file_params["hydro_source_model_versions"]
        if not isinstance(versions, dict) or hydro_variable not in versions:
            raise KeyError(
                f"No version specified for hydro variable '{hydro_variable}' in "
                f"metadata.hydro_source_model_versions "
                f"(available: {list(versions.keys()) if isinstance(versions, dict) else versions})"
            )
        variable_version = versions[hydro_variable]
        nc_path = os.path.join(
            variable_base_path,
            f"AMP_{model}_WY{analog_year_str}_"
            f"{self.metadata['sea_level_condition']}_FX_99_99_DLY_"
            f"{self.file_params['input_group']}_AB_O_{hydro_variable}_"
            f"{variable_version}.zarr",
        )

        return nc_path, analog_year

    def _load_depth_general(self, water_year: int) -> xr.Dataset:
        """
        Ingest stage data from hydro models, as a daily NetCDF, and return water depth.

        This function is called at the start of each timestep in the run loop.

        Stage must always be differenced with the DEM in order to get
        water level, and that both datasets must use the same vertical datum
        (the project datum is NAVD88). This step is included in this function,
        and occurs for all models.

        It is "general" because it is designed to work for all H&H model inputs:
        HECRAS, MIKE21, and Delf3D.

        Unlike `load_wse_wy()` it does not need a 25 year sequence generated by
        `utils.generate_combined_sequence()`, as it will load the correct analog year
        based on the sequence mappings. This method also includes the logic from
        `get_depth()` to correctly identify 0 depth and NaN, which are not distinguished
        in the raw model output for HEC. Finally, this data uses the `rio` `reproject_match()` method
        to ensure perfect overlap of the DEM and the hydro data.

        UNIT: Input stage is expected to be in meters. No unit conversion occurs.

        Parameters
        -----------
        water_year : int
            model timestep (as water year) used to select and load the
            correct analog year.

        Returns
        --------
        ds : xr.Dataset
            Dataset set of (time, x, y), with "height" var (i.e. depth), where
            time is a single analog year, with timestamps updated to match the
            model timestep.
        """
        self._logger.info(
            f"Loading stage data with universal daily stage method."
        )
        nc_path, analog_year = self._get_hydro_netcdf_path(
            water_year, hydro_variable="STAGE"
        )
        self._logger.info("Loading files: %s", nc_path)

        ds = xr.open_zarr(nc_path)

        ds = utils.analog_years_handler(analog_year, water_year, ds)

        # model specific var names: -----------------------------------------------
        # nc_to_zarr.py normalizes hydro stage variables to "stage", but older
        # zarrs still use the original per-model names — handle both.
        if self.file_params["hydro_source_model"] == "HEC":
            if "stage" in ds.data_vars:
                ds = ds.rename({"stage": "height"})
            else:
                ds = ds.rename({"Band1": "height"})
        if self.file_params["hydro_source_model"] == "D3D":
            if "waterlevel" in ds.data_vars:
                ds = ds.rename({"waterlevel": "height"})
            elif "stage" in ds.data_vars:
                ds = ds.rename({"stage": "height"})
        if self.file_params["hydro_source_model"] == "MIK":
            if "water_level" in ds.data_vars:
                ds = ds.rename({"water_level": "height"})
            elif "stage" in ds.data_vars:
                ds = ds.rename({"stage": "height"})
        # extract height var as da
        height_da = ds["height"]

        # handle varied CRS metadata locations between model files-----------------
        try:
            # D3D & MIKE: CRS from crs variable's crs_wkt attribute
            crs_wkt = ds["crs"].attrs.get("crs_wkt")
            height_da = height_da.rio.write_crs(crs_wkt)
        except Exception:
            # HEC-RAS: CRS from transverse_mercator variable's spatial_ref attribute
            try:
                crs_wkt = ds["transverse_mercator"].attrs.get("spatial_ref")
                height_da = height_da.rio.write_crs(crs_wkt)
            except Exception as exc:
                raise ValueError(
                    "Unable to parse CRS from hydrologic input"
                ) from exc

        height_da = self._reproject_match_to_dem(height_da)
        # height_da = height_da.chunk({"time": -1, "y": 1599, "x": 1276})
        ds = xr.Dataset({"height": height_da})

        # handle formatting & domain differences between models----------------------------
        # Create domain mask that works for both boolean (VegTransition) and float (HSI)
        if self.hydro_domain.dtype == bool:
            domain_mask = self.hydro_domain
        else:
            # For float arrays, NaN indicates outside domain
            domain_mask = ~np.isnan(self.hydro_domain)

        if self.file_params["hydro_source_model"] == "HEC":
            self._logger.info("Creating HEC-RAS hydro source...")
            # get depth (critical)
            ds = ds - self.dem
            # fill zeros. This step is necessary to get 0 water depth from DEM and missing
            # WSE pixels, where missing data indicates "no inundation"
            ds = ds.fillna(0)
            # after filling zeros for areas with no inundation, apply domain mask,
            # so that areas outside of hydro domain are not classified as
            # dry (na is 0-filled above) when in fact they are outside of the domain.
            ds = ds.where(domain_mask)
            # negative depths clipped to 0
            ds = ds.clip(min=0)
            return ds

        elif self.file_params["hydro_source_model"] == "D3D":
            self._logger.info("Creating Delft3D hydro source...")
            # Delft formatting opts:
            ds = ds - self.dem
            ds = ds.fillna(0)
            ds = ds.where(domain_mask)
            ds = ds.clip(min=0)
            return ds

        elif self.file_params["hydro_source_model"] == "MIK":
            self._logger.info("Creating MIKE21 hydro source...")
            # MIKE21 formatting opts:
            ds = ds - self.dem
            ds = ds.fillna(0)
            ds = ds.where(domain_mask)
            ds = ds.clip(min=0)
            return ds

    def _load_salinity_general(
        self,
        water_year: int,
        cell: bool = False,
    ) -> xr.Dataset | np.ndarray:
        """Load salinity data from either Delft3D or MIKE 21 models, or generate
        approximation.

        water_year : the model timestep year, which is mapped to simulation
            year and loaded from disk.

        cell : True is the vegetation-based salinity defaults should
            be coarsened to cell size. This ONLY applies to the defaults,
            modeled salinity is always return at 60m by this function.

        returns: an xr.Dataset of the data, or a np.ndarray with salinity
            approximated from the vegetation type array.
        """
        if self.salinity_input_path is not None:
            self._logger.info(
                "Loading salinity data with universal daily method."
            )
            nc_path, analog_year = self._get_hydro_netcdf_path(
                water_year, hydro_variable="SALINITY"
            )
            self._logger.info("Loading files: %s", nc_path)

            ds = xr.open_zarr(nc_path)

            ds = utils.analog_years_handler(analog_year, water_year, ds)

            # handle varied CRS metadata locations between model files-----------------
            try:
                # D3D & MIKE: CRS from crs variable's crs_wkt attribute
                crs_wkt = ds["crs"].attrs.get("crs_wkt")
                ds = ds.rio.write_crs(crs_wkt)

            except Exception as exc:
                raise ValueError(
                    "Unable to parse CRS from hydrologic input"
                ) from exc

            ds = self._reproject_match_to_dem(ds)
            return ds

        else:
            self._logger.info(
                "No salinity NetCDF path provided, using approximate"
                "salinity based on veg type."
            )

            salinity = hydro_logic.habitat_based_salinity(
                self.veg_type,
                domain=self.hydro_domain,
                cell=cell,
            )
            return salinity

    def _reproject_match_to_dem(
        self, ds: xr.Dataset | xr.DataArray
    ) -> xr.Dataset | xr.DataArray:
        """
        Temporary fix to match WSE model output to 60m DEM grid.
        TODO: use existing DEM to save time (no need to read every time)
        """
        ds_dem = xr.open_dataset(self.dem_path)
        da_dem = ds_dem.squeeze(drop="band_data").to_dataarray(dim="band")

        crs_match = ds.rio.crs == da_dem.rio.crs
        bounds_match = ds.rio.bounds() == da_dem.rio.bounds()
        res_match = ds.rio.resolution() == da_dem.rio.resolution()
        self._logger.info(
            "reproject_match check — CRS match: %s, bounds match: %s, resolution match: %s",
            crs_match,
            bounds_match,
            res_match,
        )
        self._logger.info(
            "input  — CRS: %s, bounds: %s, resolution: %s",
            ds.rio.crs,
            ds.rio.bounds(),
            ds.rio.resolution(),
        )
        self._logger.info(
            "DEM    — CRS: %s, bounds: %s, resolution: %s",
            da_dem.rio.crs,
            da_dem.rio.bounds(),
            da_dem.rio.resolution(),
        )

        if crs_match and bounds_match and res_match:
            self._logger.info("reproject_match skipped: already matches DEM")
            ds_dem.close()
            da_dem.close()
            return ds

        start = time.perf_counter()
        ds_reprojected = ds.rio.reproject_match(da_dem)
        elapsed = time.perf_counter() - start
        self._logger.info("reproject_match completed in %.2f seconds", elapsed)
        ds_dem.close()
        da_dem.close()
        return ds_reprojected

    # def _get_depth(self) -> xr.Dataset:
    #     """Calculate water depth from DEM and Water Surface Elevation and subset
    #     difference array to valid HECRAS domain. Results is subset to valid HECRAS
    #     pixels before being returned.

    #     NOTE: NaN values are changed to 0 after differencing, so that Null WSE becomes
    #     equivalent to 0 water depth. This is necessary so that inundation checks do
    #     not have NaN values for periods without inundation (logic relies
    #     on > or < comparison operators).

    #     TODO: make conditions for models other than HEC that natively
    #     differentiate between 0 and NaN.
    #     """
    #     self._logger.info("Creating depth")
    #     ds = self.wse - self.dem

    #     self._logger.info(
    #         "Replacing all NaN in depth array with 0 (assuming full domain coverage.)"
    #     )
    #     # fill zeros. This step is necessary to get 0 water depth from DEM and missing
    #     # WSE pixels, where missing data indicates "no inundation"
    #     ds = ds.fillna(0)

    #     # after filling zeros for areas with no inundation, apply domain mask,
    #     # so that areas outside of HECRAS domain are not classified as
    #     # dry (na is 0-filled above) when in fact that are outside of the domain.
    #     ds = ds.where(self.hydro_domain)
    #     return ds

    def _calculate_maturity(self, veg_type_in: np.ndarray):
        """
        +1 year maturity for forested pixels without vegetation changes.

        Forested pixels which changed type are reset to 5 years, rather than
        0. Trees which become dominant in a cell (> 50% coverage) are already
        established, not seedlings. This covers a change between forested
        types, and Fresh Shrub to Zone II, the only transition defined from a
        non-forested type into a forested type. Non-forested pixels are NaN.

        TODO: Should static veg pixel increment age? Or should only valid WSE pixels
        advance?

        Parameters
        ----------
        veg_type_in : np.ndarray
            veg_type array at start of timestep, before transition calculations.
        """
        # Ensure both arrays have the same shape
        if veg_type_in.shape != self.veg_type.shape:
            raise ValueError(
                "Timestep input and output array have different shapes!"
            )

        # create a boolean array where True indicates elements are different
        # Use np.isnan to handle NaN values specifically (they don't indicate
        # a veg transition has occurred)
        diff_mask = (veg_type_in != self.veg_type) & ~(
            np.isnan(veg_type_in) & np.isnan(self.veg_type)
        )

        # forested veg types
        values_to_mask = [15, 16, 17, 18]
        # Create mask where True corresponds to values in the list
        type_mask = np.isin(self.veg_type, values_to_mask)

        # Use logical AND to find locations where both arrays are True
        # i.e. pixel value has changed, and it is a forested veg type
        stacked_mask_change = np.stack((diff_mask, type_mask))
        combined_mask_change = np.logical_and.reduce(stacked_mask_change)

        # pixel value has NOT changed, and it is a forested veg type
        stacked_mask_no_change = np.stack((~diff_mask, type_mask))
        combined_mask_no_change = np.logical_and.reduce(stacked_mask_no_change)

        if not combined_mask_no_change.any():
            self._logger.warning(
                "No forested pixels had maturity increment increase."
            )

        if not combined_mask_change.any():
            self._logger.warning(
                "No forested pixels changed in prior timestep."
            )

        if utils.common_true_locations(
            np.stack((combined_mask_change, combined_mask_no_change))
        ):
            raise ValueError(
                "Forested types have overlapping True location(s)"
            )

        # if forested pixels change, reset age to 5, because trees which become
        # dominant in a cell are already established, rather than seedlings
        self.maturity[combined_mask_change] = 5
        self._logger.info("Maturity reset for changed veg type (forested)")
        # if forested pixels are the same, add one year
        self.maturity[combined_mask_no_change] += 1
        self._logger.info(
            "Maturity incremented for unchanged veg types (forested)"
        )

        # all other types (non-forested, non-handled) to np.nan
        self.maturity[~type_mask] = np.nan

    def _load_veg_initial_raster(
        self,
        xarray: bool = False,
        all_types: bool = False,
        return_static_veg_only: bool = False,
    ) -> np.ndarray | xr.Dataset:
        """This method will load the base veg raster, from which the model will iterate forwards,
        according to the transition logic. The veg types are subset to the DEM boundary before
        being returned.

        Parameters
        ----------
        xarray : bool
            True if xarray output format is needed. Default is False.
        all_types : bool
            True if all veg types are required, False if only transitioning veg types
            are needed. Default is False.

        Returns
        -------
        xr.Dataarray or np.ndarray
            An array with the intial vegetation types, subset to types with transition rules
            and with NaN applied to pixels outside of the DEM valid bounds.
        """
        da = xr.open_dataarray(self.veg_base_path)
        da = da.squeeze(drop="band")

        da = self._reproject_match_to_dem(da)
        self._logger.info("Loaded initial vegetation raster")
        veg_type = da.to_numpy()

        # allowed veg types
        if not all_types:
            self._logger.info(
                "Subsetting initial vegetation raster to allowed types"
            )
            values = [15, 16, 17, 18, 19, 20, 21, 22, 23, 26]
            # Create mask where True corresponds to values in the list
            type_mask = np.isin(veg_type, values)
            veg_type = np.where(type_mask, veg_type, np.nan)

        # Mask the vegetation raster to only include valid DEM pixels
        self._logger.info("Masking vegetation raster to valid DEM pixels.")
        dem_valid_mask = ~np.isnan(self.dem)

        if return_static_veg_only:
            self._logger.info(
                "Returning array of static vegetation pixels only."
            )
            # combine DEM valid mask and inverse of HEC-RAS domain valid mask
            veg_type = np.where(
                dem_valid_mask & ~self.hydro_domain, veg_type, np.nan
            )

        else:
            # only apply valid DEM mask
            veg_type = np.where(dem_valid_mask, veg_type, np.nan)

        if xarray:
            # Reassign np.array to origina DataArray. This ensure
            # the data is identical for either output type.
            da["veg_type_subset"] = (("y", "x"), veg_type)
            return da["veg_type_subset"]

        return veg_type

    def _load_veg_keys(self) -> pd.DataFrame:
        """load vegetation class names from database file"""
        dbf = gpd.read_file(self.veg_keys_path)
        # fix dtype
        dbf["Value"] = dbf["Value"].astype(int)
        self._logger.info("Loaded Vegetation Keys")
        return dbf

    def _load_wpu_grid(self) -> xr.DataArray:
        """Load the WPU (Water Planning Unit) zone grid as a single-band DataArray.

        Shared loader for the WPU zonal-ID raster (``wpu_grid_path``), used by
        the post-processing summaries in both VegTransition and HSI. Opens the
        raster, drops the singleton band dim, and masks the zone-0 sentinel
        (pixels outside all WPU polygons) to NaN.
        """
        wpu = xr.open_dataarray(self.wpu_grid_path, engine="rasterio").isel(
            band=0
        )
        return xr.where(wpu != 0, wpu, np.nan)

    def _load_initial_maturity_raster(self) -> np.ndarray:
        """Load initial conditions for vegetation maturity."""
        self._logger.info("Loading initial maturity raster.")
        da = xr.open_dataarray(self.initial_maturity_path)
        da = da.isel(band=0)
        da = self._reproject_match_to_dem(da)
        return da.to_numpy()

    def _load_hydro_domain_raster(
        self, cell: bool = False, as_float: bool = False
    ) -> np.ndarray:
        """Load raster file specifying the boundary of the hydrologic domain.

        Params
        -------
        cell : bool
            True if array should be downscaled to 480m "cell" resolution.
        as_float : bool
            True if array should be returned as float with NaN (for HSI).
            False if array should be returned as boolean (for VegTransition).
            Ignored when cell=True (always returns float with NaN for 480m).

        Returns
        --------
        da : np.ndarray
            - If cell=True: float array at 480m with NaN outside domain
            - If cell=False and as_float=True: float array at 60m with NaN outside domain
            - If cell=False and as_float=False: boolean array at 60m
        """
        self._logger.info("Loading hydro domain extent raster.")
        da = xr.open_dataarray(self.hydro_domain_path)
        da = da.squeeze(drop="band")
        # reproject match to DEM
        da = self._reproject_match_to_dem(da)

        if cell:
            da = da.coarsen(y=8, x=8, boundary="pad").mean()
            return da.to_numpy()

        if as_float:
            # return as float with NaN for HSI at 60m
            return da.to_numpy()

        # return as boolean for VegTransition at 60m
        da = da.fillna(0)  # fill 0 so that .astype(bool) does not fail
        da = da.astype(bool)
        return da.to_numpy()

    def _get_annual_avg_salinity(self):
        """Load salinity raster data if available, otherwise
        use defaults based on the vegetation type.
        """
        salinity = self._load_salinity_general(water_year=self.wy)

        if isinstance(salinity, xr.Dataset):
            # if a dataset is returned, netcdf data has been loaded
            # and it must be resampled
            self.salinity_annual_mean = (
                salinity["salinity"].mean(dim="time").compute().to_numpy()
            )
            salinity.close()
            del (
                salinity
            )  # del the dataset because this is the only salinity var

        else:
            # if salinity is a numpy array, it is the veg-based
            # approximation, and it is already an "annual avg".
            self.salinity_annual_mean = salinity

    def _create_output_dirs(self):
        """Create an output location for state variables, model config,
        input data, and QC plots. And copy config file into output
        location.

        (No logging because logger needs output location for log file first.)
        """
        naming_convention = utils.generate_filename(
            params=self.file_params,
            hydro_source_model=self.file_params["hydro_source_model"],
        )
        output_dir_name = naming_convention

        # Combine base directory and new directory name
        self.output_dir_path = os.path.join(
            self.output_base_dir, output_dir_name
        )
        # Create the directory if it does not exist
        os.makedirs(self.output_dir_path, exist_ok=True)

        # create the 'run-metadata' subdirectory
        self.run_metadata_dir = os.path.join(
            self.output_dir_path, "run-metadata"
        )
        os.makedirs(self.run_metadata_dir, exist_ok=True)

        # create the 'figs' subdirectory
        self.run_figs_dir = os.path.join(self.run_metadata_dir, "figs")
        os.makedirs(self.run_figs_dir, exist_ok=True)

        if os.path.exists(self.config_path):
            config_filename = os.path.basename(self.config_path)
            config_name, config_ext = os.path.splitext(config_filename)
            new_config_path = os.path.join(
                self.run_metadata_dir,
                f"{self.file_name}_{config_name}{config_ext}",
            )
            shutil.copy(self.config_path, new_config_path)
        else:
            print("Config file not found at %s", self.config_path)

    def _create_output_file(self):
        """VegTransition: Create NetCDF file for data output.

        Returns
        -------
        None
        """

        self.netcdf_filepath = os.path.join(
            self.output_dir_path, f"{self.file_name}.nc"
        )

        # load DEM, use coords
        da = xr.open_dataarray(self.dem_path)
        da = da.isel(band=0)
        x = da.coords["x"].values
        y = da.coords["y"].values

        # Define the new time coordinate
        time_range = pd.date_range(
            # start year minus 1 for initial conditions year
            start=f"{self.water_year_start - 1}-10-01",
            end=f"{self.water_year_end}-10-01",
            freq="YS-OCT",
        )  # Annual start

        # encoding defined here and at append
        encoding = {
            "time": {
                "units": "days since 1850-01-01T00:00:00",
                "calendar": "gregorian",
                "dtype": "float64",
            }
        }

        ds = xr.Dataset(
            {  # init with arrays that have t=0 values
                "veg_type": (
                    ["time", "y", "x"],
                    np.full(
                        (len(time_range), *self.dem.shape),
                        np.nan,
                        dtype=np.float32,
                    ),
                    {
                        "grid_mapping": "spatial_ref",  # Link CRS variable
                        "units": "unitless",
                        "long_name": "veg type",
                    },
                ),
                "maturity": (
                    ["time", "y", "x"],
                    np.full(
                        (len(time_range), *self.dem.shape),
                        np.nan,
                        dtype=np.float32,
                    ),
                    {
                        "grid_mapping": "spatial_ref",
                        "units": "years",
                        "long_name": "forested vegetation age",
                    },
                ),
            },
            coords={
                "x": (
                    "x",
                    x,
                    {
                        "units": "m",
                        "long_name": "Easting",
                        "standard_name": "projection_x_coordinate",
                    },
                ),
                "y": (
                    "y",
                    y,
                    {
                        "units": "m",
                        "long_name": "Northing",
                        "standard_name": "projection_y_coordinate",
                    },
                ),
                "time": (
                    "time",
                    time_range,
                    {
                        "long_name": "time",
                        "standard_name": "time",
                    },
                ),
            },
            attrs={"title": "VEG"},
        )

        # add initial conditions to first timestep
        self._logger.info(
            "Adding initial vegetation conditions to timestep zero."
        )
        ds["veg_type"].loc[{"time": time_range[0]}] = np.where(
            self.hydro_domain, self.initial_veg_type, np.nan
        ).astype(np.float32)

        self._logger.info(
            "Adding initial maturity conditions to timestep zero."
        )
        ds["maturity"].loc[{"time": time_range[0]}] = np.where(
            self.hydro_domain, self.maturity, np.nan
        ).astype(np.float32)

        ds = ds.rio.write_crs("EPSG:6344")
        ds["veg_type"].encoding = {"zlib": True, "complevel": 4}
        ds["maturity"].encoding = {"zlib": True, "complevel": 4}
        # Save dataset to NetCDF with explicit encoding
        ds.to_netcdf(self.netcdf_filepath, encoding=encoding)
        ds.close()
        da.close()
        self._logger.info("Initialized NetCDF file: %s", self.netcdf_filepath)

    def _append_veg_vars_to_netcdf(
        self, timestep: pd.DatetimeTZDtype, variables_to_append=None
    ):
        """
        Append timestep data to the NetCDF file for all vegetation variables.

        This method opens the NetCDF file, updates or initializes the following variables
        for the current timestep, and writes the changes back to disk.

        Vegetation variables are stored in a dictionary `veg_variables` with the following structure:

            {
                <variable_name>: [<data_array>, <data_type>, <nc_attributes_dict>],
                ...
            }

        Where:
            <variable_name>: a string representing the name of the variable (e.g., "veg_type", "maturity",
                "qc_annual_mean_salinity", etc.).
            <data_array>: the corresponding data array for the variable at the current timestep.
            <data_type>: the NumPy data type (e.g., np.float32 or bool).
            <nc_attributes_dict>: a dictionary containing attributes for the NetCDF variable, typically including:
                - "grid_mapping": a string linking the variable to its coordinate reference system (e.g., "crs"),
                - "units": a string indicating the measurement units (e.g., "unitless", "years", "meters", etc.),
                - "long_name": a descriptive name for the variable,
                - "description": (optional) additional details about the variable.

        Parameters
        ----------
        timestep : pd.DatetimeTZDtype
            Pandas datetime object representing the current timestep.

        variables_to_append : list
            list of arrays to save. Necessary to save intermediate output
            during a timestep.

        Returns
        -------
        None

        Notes
        -----
        - The method assumes that the time coordinate in the NetCDF file is formatted as YYYY-MM-DD.
        - If a variable does not exist in the file, it is initialized with a default value (NaN for floats and False for booleans).
        - Boolean data arrays are converted to boolean type after replacing NaN with False.
        - The dataset is saved in append mode before closing it.
        """
        encoding = {
            "time": {
                "units": "days since 1850-01-01T00:00:00",
                "calendar": "gregorian",
                "dtype": "float64",
            }
        }

        timestep_str = timestep.strftime("%Y-%m-%d")

        # Set default variables to append if not supplied, excluding all QC variables
        if variables_to_append is None:
            variables_to_append = [
                "veg_type",
                "maturity",
                "salinity_annual_mean",
            ]

        with xr.open_dataset(self.netcdf_filepath, cache=False) as ds:
            ds_loaded = ds.load()  # loads into memory and closes file

        # with xr.open_dataset(self.netcdf_filepath, cache=False) as ds:
        veg_variables = get_veg_variables(self)

        for var_name, (data, dtype, nc_attrs) in veg_variables.items():
            if var_name not in variables_to_append:
                continue
            # Check if the variable exists in the dataset, if not, initialize it
            if var_name not in ds_loaded:
                shape = (
                    len(ds_loaded.time),
                    len(ds_loaded.y),
                    len(ds_loaded.x),
                )
                default_value = False if dtype == bool else np.nan
                ds_loaded[var_name] = (
                    ["time", "y", "x"],
                    np.full(shape, default_value, dtype=dtype),
                    nc_attrs,
                )
                ds_loaded[var_name].encoding = {"zlib": True, "complevel": 4}

            # Handle 'condition' variables (booleans)
            if dtype == bool:
                data = np.nan_to_num(data, nan=False).astype(bool)

            # Assign the data to the dataset for the specific time step
            ds_loaded[var_name].loc[{"time": timestep}] = data.astype(
                ds_loaded[var_name].dtype
            )

        # ds.close()
        ds_loaded.to_netcdf(
            self.netcdf_filepath,
            mode="a",
            engine="h5netcdf",
            encoding=encoding,
        )
        ds_loaded.close()
        self._logger.info("Appended timestep %s to NetCDF file.", timestep_str)

    def _create_timestep_dir(self, date: pd.DatetimeTZDtype):
        """Create output directory for the current timestamp, where
        figures and output rasters will be saved.

        Parameters
        ----------
        timestep : pd.DatetimeTZDtype
            Pandas datetime object of current timestep.

        Returns
        -------
        None
        """
        self.timestep_output_dir_figs = os.path.join(
            self.run_figs_dir, f"{date.strftime('%Y%m%d')}"
        )
        os.makedirs(self.timestep_output_dir_figs, exist_ok=True)

    # def save_water_depth(self, params: dict):
    #     """
    #     Output water depth (calculated from difference of DEM and WSE).
    #     This method us unique from `save_state_vars` as water depth is
    #     (1) a model input (not state var), and (2) an xr.Dataset. This
    #     method is designed to work for either monthly or daily frequency.
    #     """
    #     # create dir for monthly or daily water depth files

    #     # create filenames
    #     dates = self.water_depth.time.values

    #     filenames = []
    #     for d in dates:
    #         fn = utils.generate_filename(
    #             params=params,
    #             base_path=self.timestep_output_dir,
    #             parameter="WATER_DEPTH",
    #         )
    #         filenames.append(fn)

    #     # for each timestep, output TIF? or do they want a figure?

    def generate_year_0_wva_extents_netcdf(
        self,
        output_path: str = None,
    ) -> xr.Dataset:
        """
        Generates a standalone Year 0 (initial condition) 480m NetCDF file
        for BLH and Swamp extent metrics from the initial 60m vegetation raster.
        """
        self._logger.info("Exporting Year 0 WVA extent metrics NetCDF...")

        if output_path is None:
            output_path = os.path.join(
                self.output_dir_path,
                f"{self.file_name}_wva_extents_y0_480m.nc",
            )

        from rasterio.enums import Resampling

        da = xr.open_dataarray(self.dem_path)
        da = da.squeeze(drop="band")
        da = da.rio.write_crs("EPSG:6344")

        da_480 = da.rio.reproject(
            da.rio.crs,
            resolution=480,
            resampling=Resampling.average,
        )
        x_480 = da_480.coords["x"].values
        y_480 = da_480.coords["y"].values

        veg_da = xr.DataArray(
            self.initial_veg_type,
            dims=("y", "x"),
            coords={"y": da.coords["y"], "x": da.coords["x"]},
        )

        # Coarsen 60m pixels to 480m cells
        pct_ii = (
            utils.generate_pct_cover_custom(
                veg_da, veg_types=[18], y=8, x=8, boundary="pad"
            )
            .to_numpy()
            .astype(np.float32)
        )
        pct_iii = (
            utils.generate_pct_cover_custom(
                veg_da, veg_types=[17], y=8, x=8, boundary="pad"
            )
            .to_numpy()
            .astype(np.float32)
        )
        pct_iv = (
            utils.generate_pct_cover_custom(
                veg_da, veg_types=[16], y=8, x=8, boundary="pad"
            )
            .to_numpy()
            .astype(np.float32)
        )
        pct_v = (
            utils.generate_pct_cover_custom(
                veg_da, veg_types=[15], y=8, x=8, boundary="pad"
            )
            .to_numpy()
            .astype(np.float32)
        )

        hydro_domain_480 = self._load_hydro_domain_raster(cell=True)
        domain_mask_480 = ~np.isnan(hydro_domain_480)

        # Mask the 480m arrays to match the model domain
        pct_ii = np.where(domain_mask_480, pct_ii, np.nan)
        pct_iii = np.where(domain_mask_480, pct_iii, np.nan)
        pct_iv = np.where(domain_mask_480, pct_iv, np.nan)
        pct_v = np.where(domain_mask_480, pct_v, np.nan)

        ds_y0 = xr.Dataset(
            data_vars={
                "pct_zone_ii_y0": (
                    ["y", "x"],
                    pct_ii,
                    {
                        "grid_mapping": "spatial_ref",
                        "coordinates": "spatial_ref",
                        "units": "percent",
                        "long_name": (
                            "Year 0 Percentage Cover of Swamp (Zone II)"
                        ),
                    },
                ),
                "pct_zone_iii_y0": (
                    ["y", "x"],
                    pct_iii,
                    {
                        "grid_mapping": "spatial_ref",
                        "coordinates": "spatial_ref",
                        "units": "percent",
                        "long_name": (
                            "Year 0 Percentage Cover of Lower Bottomland Hardwood (Zone III)"
                        ),
                    },
                ),
                "pct_zone_iv_y0": (
                    ["y", "x"],
                    pct_iv,
                    {
                        "grid_mapping": "spatial_ref",
                        "coordinates": "spatial_ref",
                        "units": "percent",
                        "long_name": (
                            "Year 0 Percentage Cover of Middle Bottomland Hardwood (Zone IV)"
                        ),
                    },
                ),
                "pct_zone_v_y0": (
                    ["y", "x"],
                    pct_v,
                    {
                        "grid_mapping": "spatial_ref",
                        "coordinates": "spatial_ref",
                        "units": "percent",
                        "long_name": (
                            "Year 0 Percentage Cover of Upper Bottomland Hardwood (Zone V)"
                        ),
                    },
                ),
            },
            coords={
                "x": (
                    "x",
                    x_480,
                    {
                        "units": "m",
                        "long_name": "Easting",
                        "standard_name": "projection_x_coordinate",
                    },
                ),
                "y": (
                    "y",
                    y_480,
                    {
                        "units": "m",
                        "long_name": "Northing",
                        "standard_name": "projection_y_coordinate",
                    },
                ),
            },
            attrs={
                "title": "WVA Extent Metrics Year 0 (480m)",
                "description": (
                    "Initial condition extent percentages for BLH (Zones III-V) and Swamp (Zone II)"
                ),
            },
        )

        ds_y0 = ds_y0.rio.set_spatial_dims(x_dim="x", y_dim="y")
        ds_y0 = ds_y0.rio.write_crs("EPSG:6344")

        ds_y0 = ds_y0.rio.write_coordinate_system()

        for var in ds_y0.data_vars:
            ds_y0[var].encoding.update({"zlib": True, "complevel": 4})

        ds_y0["x"].encoding["_FillValue"] = None
        ds_y0["y"].encoding["_FillValue"] = None
        if "spatial_ref" in ds_y0:
            ds_y0["spatial_ref"].encoding["_FillValue"] = None

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        ds_y0.to_netcdf(output_path)
        ds_y0.close()

        return ds_y0

    def post_process(self):
        """After a run has been executed, this method generates a summary
        timeseries, and saves it as CSV in the "run-metadata" directory.

        TODO: `utils.pixel_sums_full_domain` is very slow. It takes nearly
            8 minutes. Speeding this up would nearly half the total
            exection time.
        """
        logging.info("Running post-processing routine.")
        wpu = self._load_wpu_grid()

        logging.info("Calculating WPU veg type sums.")
        ds = xr.open_dataset(self.netcdf_filepath)
        df = utils.wpu_sums(ds_veg=ds[["veg_type", "maturity"]], zones=wpu)
        veg_outpath = os.path.join(
            self.run_metadata_dir,
            f"{self.file_name}_wpu_vegtype_timeseries.csv",
        )
        df.to_csv(veg_outpath)

        # -------- Full Domain Vegetation Type CSV Summaries --------

        logging.info("Calculating full-domain veg type sums.")
        df_full_domain = utils.pixel_sums_full_domain(
            ds=ds[["veg_type", "maturity"]]
        )
        outpath = os.path.join(
            self.run_metadata_dir, f"{self.file_name}_vegtype_timeseries.csv"
        )
        df_full_domain.to_csv(outpath)

        logging.info("Creating variable name text file")
        outpath = os.path.join(
            self.run_metadata_dir, f"{self.file_name}_veg_netcdf_variables.csv"
        )
        attrs_df = utils.dataset_attrs_to_df(
            ds,
            selected_attrs=[
                "long_name",
                "description",
                "units",
            ],
        )
        attrs_df.to_csv(outpath, index=False)

        logging.info("Converting NetCDF output to COGs.")
        cog_output_dir = os.path.join(self.output_dir_path, "cogs")
        utils.process_netcdf_folder(
            input_folder=self.output_dir_path,
            output_base_dir=cog_output_dir,
            overwrite=True,
        )

        logging.info("Collecting COGs into shared directory.")
        utils.collect_cogs_to_shared_dir(
            run_output_dir=self.output_dir_path,
            output_base_dir=self.output_base_dir,
        )

        logging.info("Post-processing complete.")

    # --- Quality of Fisheries Habitat Metrics ---

    def calculate_flood_pulse(
        self, stage_thresh: float = 3.6, depth_thresh: float = 0.05
    ) -> np.ndarray:
        """
        Flood Pulse Metric: Dec-May window.
        Extent is generated only if BLR Gage Stage (WSE) > 3.6m for 121-157 days.
        """
        self._logger.info("Calculating Flood Pulse Inundation.")

        hydro_mask = ~np.isnan(self.hydro_domain) & (self.hydro_domain > 0)

        # Define the Butte LaRose (BLR) gage coordinates and analysis months
        blr_gage_x, blr_gage_y = 626304.02, 3350717.43
        pulse_months = [12, 1, 2, 3, 4, 5]

        # Depth from Dec-May
        dec_may_pulse = self.water_depth["height"].sel(
            time=self.water_depth.time.dt.month.isin(pulse_months)
        )

        # Extract gage depth at gage for Dec-May
        blr_depth = dec_may_pulse.sel(
            x=blr_gage_x,
            y=blr_gage_y,
            method="nearest",
        )

        # Characterize the BLR gage sample for cross-model comparison and
        # so the gate decision (count of days WSE > stage_thresh) is auditable.
        blr_depth_vals = blr_depth.compute().values
        blr_wse_vals = blr_depth_vals + self.dem_at_blr
        n_total = int(blr_depth_vals.size)
        n_nan = int(np.isnan(blr_depth_vals).sum())
        n_above = int(np.nansum(blr_wse_vals > stage_thresh))
        sampled_x = float(blr_depth["x"].values)
        sampled_y = float(blr_depth["y"].values)
        self._logger.info(
            "Flood Pulse BLR | model=%s | dem_at_blr=%.3fm | "
            "sampled cell=(x=%.2f, y=%.2f) | nearest offset=(dx=%.2f, dy=%.2f) | "
            "Dec-May days=%d | NaN days=%d | days WSE>%.2fm=%d",
            self.file_params.get("hydro_source_model"),
            float(self.dem_at_blr),
            sampled_x,
            sampled_y,
            sampled_x - blr_gage_x,
            sampled_y - blr_gage_y,
            n_total,
            n_nan,
            stage_thresh,
            n_above,
        )
        if n_nan < n_total:
            self._logger.info(
                "Flood Pulse BLR | BLR depth (m): min=%.3f mean=%.3f max=%.3f | "
                "BLR WSE (m): min=%.3f mean=%.3f max=%.3f",
                float(np.nanmin(blr_depth_vals)),
                float(np.nanmean(blr_depth_vals)),
                float(np.nanmax(blr_depth_vals)),
                float(np.nanmin(blr_wse_vals)),
                float(np.nanmean(blr_wse_vals)),
                float(np.nanmax(blr_wse_vals)),
            )
        else:
            # Gage point outside this model's hydro domain — gate will never trip.
            self._logger.warning(
                "Flood Pulse BLR | BLR sample is ALL NaN — gage point likely "
                "outside hydro domain for this model."
            )

        # Reconstruct Stage (WSE = Depth + self.dem_at_blr) — count of days
        # above stage_thresh is the gate value used below.
        self.flood_pulse_freq = n_above

        pulse_extent = np.full(
            self.hydro_domain.shape, np.nan, dtype=np.float32
        )
        pulse_extent[hydro_mask] = 0.0

        # Map flood pulse extent only if the gage trigger is satisfied
        if 121 <= self.flood_pulse_freq <= 157:
            self._logger.info(
                f"Flood Pulse Criteria Met: {self.flood_pulse_freq} days."
            )

            # Flooded > 5cm on any day from Dec - May
            is_flooded = (
                (dec_may_pulse > depth_thresh).any(dim="time").compute().values
            )

            # Only include veg clasess we model (16-24)
            habitat_mask = (self.veg_type >= 16) & (self.veg_type <= 24)
            valid_mask = hydro_mask & habitat_mask

            # Flooded and not Open Water
            pulse_extent[valid_mask & is_flooded] = 1.0

        else:
            self._logger.info(
                f"Flood Pulse Criteria not Met: {self.flood_pulse_freq} days."
            )

        return pulse_extent

    def calculate_low_water_refuge(self, depth_thresh=1.0, persistence=0.9):
        """
        Determines which 60m grid cells are flooded with at least 1m
        of water between October 1 and January 31. Areas which meet this criteria
        for 90% of the days are designated as areas of potential low water refuge.
        """
        self._logger.info("Calculating Low Water Refuge (Oct - Jan).")

        winter_depth = self.water_depth.sel(
            time=self.water_depth.time.dt.month.isin([10, 11, 12, 1])
        )

        # Calculate persistence
        persistence_map = (winter_depth.height >= depth_thresh).mean(
            dim="time"
        )

        # Create Binary Mask (1.0 for True, 0.0 for False)
        lwr_extent = xr.where(persistence_map >= persistence, 1.0, 0.0)
        lwr_extent = lwr_extent.where(self.hydro_domain, np.nan)

        return lwr_extent.to_numpy().astype(np.float32)

    def create_qc_arrays(self):
        """
        Create QC arrays with variables defined by JV, used to ensure
        vegetation transition ruleset is working as intended. Arrays are serialized
        to NetCDF then deleted and no longer accessible to the class instance.
        """
        self._logger.info("Creating QA/QC arrays.")
        self.qc_annual_mean_salinity = utils.qc_annual_mean_salinity(
            self.salinity_annual_mean,
        )
        self.qc_annual_inundation_depth = utils.qc_annual_inundation_depth(
            self.water_depth
        )
        self.qc_annual_inundation_duration = (
            utils.qc_annual_inundation_duration(self.water_depth)
        )
        self.qc_growing_season_depth = utils.qc_growing_season_depth(
            self.water_depth,
        )
        self.qc_growing_season_inundation = utils.qc_growing_season_inundation(
            self.water_depth
        )
        self.qc_tree_establishment_bool = utils.qc_tree_establishment_bool(
            self.water_depth
        )
        (
            self.qc_march_water_depth,
            self.qc_april_water_depth,
            self.qc_may_water_depth,
            self.qc_june_water_depth,
        ) = utils.qc_tree_establishment_info(self.water_depth)

        self._logger.info("Saving QC arrays to NetCDF.")
        self._append_veg_vars_to_netcdf(
            timestep=self.current_timestep,
            variables_to_append=[
                "qc_annual_mean_salinity",
                "qc_annual_inundation_depth",
                "qc_annual_inundation_duration",
                "qc_growing_season_depth",
                "qc_growing_season_inundation",
                "qc_tree_establishment_bool",
                "qc_march_water_depth",
                "qc_april_water_depth",
                "qc_may_water_depth",
                "qc_june_water_depth",
            ],
        )
        # Delete QC arrays after saving to reduce memory usage
        self.qc_annual_mean_salinity = None
        self.qc_annual_inundation_depth = None
        self.qc_annual_inundation_duration = None
        self.qc_growing_season_depth = None
        self.qc_growing_season_inundation = None
        self.qc_march_water_depth = None
        self.qc_april_water_depth = None
        self.qc_may_water_depth = None
        self.qc_june_water_depth = None
        gc.collect()
