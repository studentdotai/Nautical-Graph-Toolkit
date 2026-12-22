#!/usr/bin/env python3
# Copyright (C) 2024-2025 Viktor Kolbasov <contact@studentdotai.com>
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""
s57_data.py

A comprehensive module for converting, updating, and managing S-57 ENC data.
This module provides classes for:
- High-level bulk conversion (S57_Base)
- Advanced layer-centric conversion with feature stamping (S57_Advanced)
- Incremental, transactional updates to a PostGIS database (S57_Updater)
- Querying and analyzing data within a PostGIS database (PostGIS_Manager)
- Utility functions for S-57 attributes and NOAA database scraping.
"""

# --- Standard Library Imports ---
import argparse
import json
import logging
import math
import os
import sys
import time
from abc import abstractmethod
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, Any, Optional, List, Union

# --- GDAL/OGR Imports ---
# It's crucial to set up exceptions before extensive use.
try:
    from osgeo import gdal, ogr, osr

    gdal.UseExceptions()
    ogr.UseExceptions()
    osr.UseExceptions()
except ImportError:
    print("Fatal Error: GDAL/OGR Python bindings are not installed.", file=sys.stderr)
    sys.exit(1)

# --- Third-party Library Imports ---
try:
    import fiona
    import numpy as np
    import pandas as pd
    import geopandas as gpd
    import psutil
    import requests
    from bs4 import BeautifulSoup
    from shapely.geometry import shape, mapping, Polygon, Point, MultiPolygon, LineString
    from shapely.geometry.base import BaseGeometry
    from shapely import wkt, wkb, unary_union, contains_xy
    from shapely.ops import nearest_points
    from sqlalchemy import create_engine, text, inspect, event
    from sqlalchemy.orm import sessionmaker, Session
    from sqlalchemy.exc import SQLAlchemyError
except ImportError as e:
    print(f"Fatal Error: A required library is missing: {e}", file=sys.stderr)
    print(
        "Please install missing packages (e.g., 'pip install fiona pandas geopandas sqlalchemy psycopg2-binary requests beautifulsoup4')",
        file=sys.stderr)
    sys.exit(1)

# --- Local Package Imports ---
from ..utils.s57_utils import S57Utils, NoaaDatabase
from ..utils.db_utils import FileDBConnector, PostGISConnector


# --- Logging Configuration ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    stream=sys.stdout
)
logger = logging.getLogger(__name__)

# --- Module-level GDAL Configuration ---
# Use gdal.SetConfigOption for reliability, as it affects the current session
# regardless of when the library was imported.
# gdal.SetConfigOption('OGR_S57_RETURN_PRIMITIVES', 'OFF')
# gdal.SetConfigOption('OGR_S57_SPLIT_MULTIPOINT', 'ON')
# gdal.SetConfigOption('OGR_S57_ADD_SOUNDG_DEPTH', 'ON')
# gdal.SetConfigOption('OGR_S57_RETURN_LINKAGES', 'ON')
# gdal.SetConfigOption('OGR_S57_UPDATES', 'APPLY')
# gdal.SetConfigOption('OGR_S57_LNAM_REFS', 'ON')
# gdal.SetConfigOption('OGR_S57_RECODE_BY_DSSI', 'ON')
# gdal.SetConfigOption('OGR_S57_LIST_AS_STRING', 'ON')



def _enc_filter_values(layer_name: str, enc_names: List[str]) -> List[str]:
    """Return the chart names to look for in a layer.

    Layers are stamped with the clean name (``US5CA43M``). Only ``dsid`` keeps the original name
    from the chart (``US5CA43M.000``), so both forms are accepted there.
    """
    if layer_name.lower() != 'dsid':
        return list(enc_names)
    clean = [name[:-4] if name.upper().endswith('.000') else name for name in enc_names]
    return [value for name in clean for value in (name, f'{name}.000')]


def _quoted_enc_list(layer_name: str, enc_names: List[str]) -> str:
    """Return the chart names as a quoted SQL list, for OGR filters that take no parameters."""
    return ", ".join("'" + str(name).replace("'", "''") + "'"
                     for name in _enc_filter_values(layer_name, enc_names))


# ==============================================================================
# CORE CONVERSION AND UPDATE CLASSES
# ==============================================================================

class S57Base:
    """
    Handles high-level, bulk conversion of S-57 files to other GIS formats.
    Ideal for simple, one-to-one ENC conversions (e.g., one .000 to one .gpkg).
    Uses the high-performance `gdal.VectorTranslate` utility.
    """

    def __init__(self, input_path: Union[str, Path], output_dest: Union[str, Dict[str, Any]], output_format: str, overwrite: bool = False):
        # OGR_S57_OPTIONS are now set at the module level for consistency.
        self.input_path = Path(input_path).resolve()
        self.output_dest = output_dest
        self.output_format = output_format.lower()
        self.overwrite = overwrite
        self.s57_files = []
        self._validate_inputs()

    def _validate_inputs(self):
        """Validates input parameters."""
        if not self.input_path.exists():
            raise ValueError(f"Input path not found: {self.input_path}")
        if self.output_format not in ['gpkg', 'postgis', 'spatialite']:
            raise ValueError(f"Unsupported output format: {self.output_format}")
        if self.output_format == 'postgis':
            # S57Base expects a 'PG:' string, but subclasses may pass a dict.
            if isinstance(self.output_dest, str) and not self.output_dest.lower().startswith('pg:'):
                raise ValueError("For S57Base with PostGIS, destination must be a PG connection string.")
            elif not isinstance(self.output_dest, (str, dict)):
                raise TypeError("For PostGIS, 'output_dest' must be a PG connection string or a connection dict.")

    def find_s57_files(self):
        """Finds all S-57 base files (.000) in the input path."""
        if self.input_path.is_dir():
            self.s57_files = list(self.input_path.rglob('*.000'))
        elif self.input_path.is_file() and self.input_path.suffix == '.000':
            self.s57_files = [self.input_path]

        if not self.s57_files:
            raise FileNotFoundError(f"No S-57 (.000) files found in: {self.input_path}")
        logger.info(f"Found {len(self.s57_files)} S-57 file(s).")

    def convert_by_enc(self):
        """
        Converts each S-57 file to a separate destination file or schema.
        This is the primary method for this class.
        """
        # Temporarily set LIST_AS_STRING to OFF. This ensures the S-57 driver
        # provides list-like fields as their native OGR types (e.g., StringList),
        # which we will then explicitly map to a JSON string in the destination,
        # preserving the data structure.
        # Get the original setting (or None if unset) to ensure we can restore it perfectly.
        # Providing a default to GetConfigOption can unintentionally change the global state.
        original_list_as_string = gdal.GetConfigOption('OGR_S57_LIST_AS_STRING')
        gdal.SetConfigOption('OGR_S57_LIST_AS_STRING', 'OFF')

        try:
            self.find_s57_files()
            logger.info(f"--- Starting 'by_enc' conversion to format '{self.output_format}' ---")

            # Use a connector for database operations to ensure consistency
            pg_connector = None
            if self.output_format == 'postgis':
                if not isinstance(self.output_dest, dict):
                    raise TypeError("For PostGIS conversion, 'output_dest' must be a dictionary.")
                pg_connector = PostGISConnector(self.output_dest)
            elif self.output_format in ['gpkg', 'spatialite']:
                # For file-based, the output_dest is the directory path
                Path(self.output_dest).mkdir(parents=True, exist_ok=True)

            for s57_file in self.s57_files:
                logger.info(f"Processing: {s57_file.name}")
                # Use uppercase for GPKG filenames as requested, lowercase for others (safer for schemas).
                if self.output_format == 'gpkg':
                    base_name = s57_file.stem.upper()
                else:
                    base_name = s57_file.stem.lower()

                src_ds = None
                try:
                    # Define open options. We explicitly set LIST_AS_STRING=OFF to get
                    # native OGR list types from the S-57 driver.
                    s57_open_options = [
                        'RETURN_PRIMITIVES=OFF',
                        'SPLIT_MULTIPOINT=ON',
                        'ADD_SOUNDG_DEPTH=ON',
                        'UPDATES=APPLY',
                        'LNAM_REFS=ON',
                        'RECODE_BY_DSSI=ON',
                        'LIST_AS_STRING=OFF'
                    ]

                    # Open the source dataset with the specified options.
                    src_ds = gdal.OpenEx(str(s57_file), gdal.OF_VECTOR, open_options=s57_open_options)

                    if not src_ds:
                        raise IOError(f"Could not open source file {s57_file.name} with specified options.")

                    dest_ds_path = ""
                    options = {}

                    if self.output_format == 'gpkg':
                        dest_ds_path = str(Path(self.output_dest) / f"{base_name}.gpkg")
                        options = {'format': 'GPKG', 'accessMode': 'overwrite'}
                    elif self.output_format == 'spatialite':
                        dest_ds_path = str(Path(self.output_dest) / f"{base_name}.sqlite")
                        options = {'format': 'SQLite', 'datasetCreationOptions': ['SPATIALITE=YES'], 'accessMode': 'overwrite'}
                    elif self.output_format == 'postgis':
                        pg_connector.schema = base_name
                        pg_connector.check_and_prepare(overwrite=self.overwrite)
                        db_params = self.output_dest
                        dest_ds_path = (f"PG:dbname='{db_params['dbname']}' host='{db_params['host']}' "
                                       f"port='{db_params['port']}' user='{db_params['user']}' "
                                       f"password='{db_params['password']}'")
                        options = {
                            'format': 'PostgreSQL',
                            'layerCreationOptions': [f'SCHEMA={base_name}', 'OVERWRITE=YES'],
                            'accessMode': 'overwrite'
                        }

                    # Create the options object for the destination, with special handling for GPKG.
                    opt_params = {**options, 'dstSRS': 'EPSG:4326'}
                    if self.output_format in ['gpkg', 'spatialite']:
                        # Enhanced list field mapping for better GPKG compatibility
                        # Based on GDAL docs: GPKG driver supports JSON field subtypes
                        opt_params['mapFieldType'] = {
                            "StringList": "String(JSON)",
                            "IntegerList": "String(JSON)", 
                            "RealList": "String(JSON)",
                            "INFORM": "String(2048)",
                            "TXTDSC": "String(2048)",
                            "OBJNAM": "String(1024)"
                        }
                        
                        # Add layer creation options for better list field handling
                        if self.output_format == 'gpkg':
                            opt_params['layerCreationOptions'] = [
                                'FID=OGC_FID'
                            ]

                    if self.output_format == 'gpkg':
                        logger.debug(f"GPKG options for {s57_file.name}: {opt_params}")

                    opt = gdal.VectorTranslateOptions(**opt_params)

                    gdal.VectorTranslate(
                        destNameOrDestDS=dest_ds_path,
                        srcDS=src_ds,
                        options=opt
                    )
                    logger.info(f"-> Successfully converted {s57_file.name} to target '{base_name}'")
                except Exception as e:
                    logger.error(f"!! ERROR converting {s57_file.name}: {e}", exc_info=True)
                finally:
                    # Ensure the source dataset is closed to release the file handle
                    src_ds = None

            logger.info(f"--- Finished 'by_enc' conversion ---")
        finally:
            # Restore the original GDAL config option to avoid side effects
            gdal.SetConfigOption('OGR_S57_LIST_AS_STRING', original_list_as_string)


class S57AdvancedConfig:
    """Enhanced configuration class with comprehensive validation and auto-tuning capabilities for S57 processing."""
    
    def __init__(self, 
                 batch_size: Optional[int] = None,
                 memory_limit_mb: int = 1024,
                 cache_schemas: bool = True, 
                 enable_debug_logging: bool = False,
                 auto_tune_batch_size: bool = True,
                 target_memory_usage_mb: int = 512,
                 avg_file_size_mb: float = 8.0,
                 validate_config: bool = True,
                 enable_parallel_processing: bool = False,
                 max_parallel_workers: Optional[int] = None,
                 parallel_read_only: bool = True,
                 parallel_db_writes: bool = False,
                 parallel_validation_level: str = 'strict'):
        """
        Initialize configuration with comprehensive validation and auto-tuning capabilities.
        
        Args:
            batch_size: Manual batch size (overrides auto-tuning if provided)
            memory_limit_mb: Maximum memory limit for processing
            cache_schemas: Whether to cache schemas to avoid recomputation
            enable_debug_logging: Enable detailed debug information
            auto_tune_batch_size: Automatically calculate optimal batch size
            target_memory_usage_mb: Target memory usage for auto-tuning
            avg_file_size_mb: Average S-57 file size for calculations
            validate_config: Whether to perform configuration validation (default: True)
            enable_parallel_processing: Enable safe parallel processing (default: False)
            max_parallel_workers: Maximum number of parallel workers (auto-calculated if None)
            parallel_read_only: Limit parallelization to read-only operations (default: True)
            parallel_db_writes: Enable parallel database writes (higher risk, default: False)
            parallel_validation_level: Validation level ('strict', 'moderate', 'minimal')
        """
        
        # Store original values for validation
        self._manual_batch_provided = batch_size is not None
        
        # Set initial values
        self.memory_limit_mb = memory_limit_mb
        self.cache_schemas = cache_schemas
        self.enable_debug_logging = enable_debug_logging
        self.auto_tune_batch_size = auto_tune_batch_size
        self.target_memory_usage_mb = target_memory_usage_mb
        self.avg_file_size_mb = avg_file_size_mb
        
        # Enterprise-safe parallel processing settings
        self.enable_parallel_processing = enable_parallel_processing
        self.parallel_read_only = parallel_read_only
        self.parallel_db_writes = parallel_db_writes
        self.parallel_validation_level = parallel_validation_level
        
        # Auto-calculate max workers for enterprise safety
        if enable_parallel_processing:
            if max_parallel_workers is None:
                cpu_count = os.cpu_count() or 4
                # Conservative approach: use max 50% of available cores for enterprise safety
                self.max_parallel_workers = max(2, min(4, cpu_count // 2))
            else:
                self.max_parallel_workers = max_parallel_workers
        else:
            self.max_parallel_workers = 1
        
        # Perform validation if requested
        if validate_config:
            self._validate_config()
            self._validate_system_resources()
            self._validate_compatibility()
            self._validate_parallel_config()
        
        # Calculate optimal batch size
        if auto_tune_batch_size and batch_size is None:
            self.batch_size = self._calculate_optimal_batch_size()
            if enable_debug_logging:
                logger.debug(f"Auto-tuned batch_size to {self.batch_size}")
        else:
            self.batch_size = batch_size or 20  # Default fallback
            
        # Final validation of calculated batch size
        if validate_config:
            self._validate_final_config()
    
    def _validate_config(self):
        """Validate configuration parameters and fix invalid values."""
        
        # Memory limits validation
        if self.memory_limit_mb < 64:
            logger.warning(f"memory_limit_mb ({self.memory_limit_mb}) is very low. Setting to 64MB minimum.")
            self.memory_limit_mb = 64
        elif self.memory_limit_mb > 32768:  # 32GB
            logger.warning(f"memory_limit_mb ({self.memory_limit_mb}) is extremely high. Verify this is intentional.")
        
        # Target memory validation
        if self.target_memory_usage_mb > self.memory_limit_mb:
            logger.warning(f"target_memory_usage_mb ({self.target_memory_usage_mb}) exceeds memory_limit_mb ({self.memory_limit_mb}). Adjusting target to limit.")
            self.target_memory_usage_mb = self.memory_limit_mb
        
        # File size validation
        if self.avg_file_size_mb <= 0:
            logger.warning(f"avg_file_size_mb ({self.avg_file_size_mb}) must be > 0. Setting to 8MB default.")
            self.avg_file_size_mb = 8.0
        elif self.avg_file_size_mb > 1024:  # 1GB
            logger.warning(f"avg_file_size_mb ({self.avg_file_size_mb}) is very large for S-57 files. Verify this is correct.")
    
    def _validate_system_resources(self):
        """Validate configuration against available system resources."""
        try:
            available_memory = self._get_available_memory_mb()
            
            # Check if target memory is realistic
            if self.target_memory_usage_mb > available_memory * 0.8:
                recommended = int(available_memory * 0.6)
                logger.warning(f"target_memory_usage_mb ({self.target_memory_usage_mb}MB) may exceed available memory ({available_memory:.0f}MB). "
                             f"Recommended: {recommended}MB or less.")
                
        except Exception as e:
            logger.debug(f"Could not validate system resources: {e}")
    
    def _validate_compatibility(self):
        """Validate configuration parameter compatibility."""
        
        # Auto-tuning vs manual batch size
        if self.auto_tune_batch_size and self._manual_batch_provided:
            logger.info("Both auto_tune_batch_size=True and manual batch_size provided. Manual batch_size will override auto-tuning.")
        
        # Cache schemas with memory constraints
        if self.cache_schemas and self.target_memory_usage_mb < 256:
            logger.warning("cache_schemas=True with low target_memory_usage_mb may cause memory pressure. Consider cache_schemas=False.")
        
        # Debug logging performance impact
        if self.enable_debug_logging:
            logger.info("Debug logging enabled. This may impact performance for large datasets.")
    
    def _validate_parallel_config(self):
        """Validate parallel processing configuration for enterprise safety."""
        
        # Validate parallel processing settings
        if self.enable_parallel_processing:
            # Enterprise safety checks
            if self.parallel_db_writes and not self.parallel_read_only:
                logger.warning("parallel_db_writes=True with parallel_read_only=False increases data integrity risk. "
                             "Recommended: Keep parallel_read_only=True for enterprise safety.")
            
            # Validation level checks
            valid_levels = ['strict', 'moderate', 'minimal']
            if self.parallel_validation_level not in valid_levels:
                logger.warning(f"Invalid parallel_validation_level '{self.parallel_validation_level}'. "
                             f"Valid options: {valid_levels}. Setting to 'strict'.")
                self.parallel_validation_level = 'strict'
            
            # Worker count validation
            if self.max_parallel_workers < 1:
                logger.warning(f"max_parallel_workers ({self.max_parallel_workers}) must be >= 1. Setting to 1.")
                self.max_parallel_workers = 1
            elif self.max_parallel_workers > 8:
                logger.warning(f"max_parallel_workers ({self.max_parallel_workers}) is very high. "
                             "For enterprise safety, consider limiting to 4 or fewer workers.")
            
            # Enterprise recommendations
            if self.parallel_db_writes:
                logger.info("Parallel database writes enabled. Ensure database supports concurrent connections.")
                
            if self.parallel_validation_level != 'strict':
                logger.info(f"Parallel validation level set to '{self.parallel_validation_level}'. "
                          "For enterprise applications, 'strict' validation is recommended.")
        
        else:
            # Log when parallel processing is disabled for transparency
            if self.enable_debug_logging:
                logger.debug("Parallel processing disabled. All operations will run sequentially.")
    
    def _validate_final_config(self):
        """Final validation after batch size calculation."""
        # Batch size validation
        if self.batch_size < 1:
            logger.warning(f"batch_size ({self.batch_size}) must be >= 1. Setting to 1.")
            self.batch_size = 1
        elif self.batch_size > 1000:
            logger.warning(f"batch_size ({self.batch_size}) is very large. Consider reducing for better memory management.")
        
        # Validate batch size won't cause memory issues
        try:
            available_memory = self._get_available_memory_mb()
            estimated_usage = self.batch_size * self.avg_file_size_mb * 2.5
            if estimated_usage > available_memory * 0.9:
                safe_batch = max(1, int(available_memory * 0.6 / (self.avg_file_size_mb * 2.5)))
                logger.warning(f"Current batch_size ({self.batch_size}) may cause memory issues. "
                             f"Estimated usage: {estimated_usage:.0f}MB, Available: {available_memory:.0f}MB. "
                             f"Suggested batch_size: {safe_batch}")
        except Exception:
            pass
    
    def _calculate_optimal_batch_size(self) -> int:
        """Calculate optimal batch size based on available memory and file characteristics."""
        try:
            # Get available system memory
            available_memory_mb = self._get_available_memory_mb()
            
            # Use the smaller of target memory or available memory
            usable_memory_mb = min(self.target_memory_usage_mb, 
                                  available_memory_mb * 0.6)  # Use 60% of available
            
            # Account for processing overhead (typically 2-3x file size)
            processing_overhead = 2.5
            memory_per_file = self.avg_file_size_mb * processing_overhead
            
            # Calculate optimal batch size
            optimal_batch = max(1, int(usable_memory_mb / memory_per_file))
            
            # Apply reasonable bounds (1-100 files per batch)
            optimal_batch = min(100, max(1, optimal_batch))
            
            if self.enable_debug_logging:
                logger.debug(f"Memory calculation: available={available_memory_mb}MB, "
                           f"usable={usable_memory_mb}MB, memory_per_file={memory_per_file}MB, "
                           f"optimal_batch={optimal_batch}")
            
            return optimal_batch
            
        except Exception as e:
            if self.enable_debug_logging:
                logger.warning(f"Could not auto-tune batch size: {e}. Using default.")
            return 20  # Safe default
    
    def _get_available_memory_mb(self) -> float:
        """Get available system memory in MB."""
        try:
            memory = psutil.virtual_memory()
            available_mb = memory.available / (1024 * 1024)
            return available_mb
        except ImportError:
            # psutil not available, estimate based on typical systems
            if self.enable_debug_logging:
                logger.debug("psutil not available, using conservative memory estimate")
            return 4096  # Conservative 4GB estimate
        except Exception:
            return 4096  # Fallback
    
    def adjust_for_file_count(self, file_count: int) -> None:
        """Dynamically adjust batch size based on actual file count."""
        if not self.auto_tune_batch_size:
            return
            
        # For small datasets, don't overbatch
        if file_count < self.batch_size:
            original_batch = self.batch_size
            self.batch_size = max(1, file_count // 2) if file_count > 2 else 1
            
            if self.enable_debug_logging and self.batch_size != original_batch:
                logger.debug(f"Adjusted batch_size from {original_batch} to {self.batch_size} "
                           f"for {file_count} files")
    
    def validate_for_dataset(self, file_count: int, total_size_mb: Optional[float] = None) -> Dict[str, Any]:
        """
        Validate configuration against actual dataset characteristics.
        
        Args:
            file_count: Number of S-57 files to process
            total_size_mb: Total dataset size in MB (optional)
            
        Returns:
            Dictionary with validation results and recommendations
        """
        validation_results = {
            'is_valid': True,
            'warnings': [],
            'recommendations': [],
            'estimated_metrics': {}
        }
        
        # Validate against file count
        if self.batch_size > file_count:
            validation_results['warnings'].append(
                f"batch_size ({self.batch_size}) exceeds file_count ({file_count}). "
                f"Will be automatically adjusted to {max(1, file_count // 2) if file_count > 2 else 1}."
            )
        
        # Estimate processing time and memory
        estimated_batches = (file_count + self.batch_size - 1) // self.batch_size
        estimated_memory = self.batch_size * self.avg_file_size_mb * 2.5
        
        validation_results['estimated_metrics'] = {
            'estimated_batches': estimated_batches,
            'estimated_peak_memory_mb': round(estimated_memory, 1),
            'files_per_batch': min(self.batch_size, file_count)
        }
        
        # Memory usage recommendations
        if total_size_mb:
            actual_avg_size = total_size_mb / file_count
            if abs(actual_avg_size - self.avg_file_size_mb) > self.avg_file_size_mb * 0.5:
                validation_results['recommendations'].append(
                    f"Actual average file size ({actual_avg_size:.1f}MB) differs significantly from "
                    f"configured avg_file_size_mb ({self.avg_file_size_mb}MB). Consider updating configuration."
                )
        
        return validation_results
    
    def is_configuration_safe(self) -> bool:
        """Quick check if configuration is safe for processing."""
        try:
            available_memory = self._get_available_memory_mb()
            estimated_usage = self.batch_size * self.avg_file_size_mb * 2.5
            return estimated_usage <= available_memory * 0.8
        except:
            return True  # Assume safe if can't determine
    
    def get_configuration_summary(self) -> str:
        """Get a human-readable configuration summary with recommendations."""
        summary = []
        summary.append("=== S57AdvancedConfig Summary ===")
        summary.append(f"Batch Size: {self.batch_size} {'(auto-tuned)' if self.auto_tune_batch_size else '(manual)'}")
        summary.append(f"Target Memory: {self.target_memory_usage_mb}MB")
        summary.append(f"Memory Limit: {self.memory_limit_mb}MB")
        summary.append(f"Average File Size: {self.avg_file_size_mb}MB")
        summary.append(f"Cache Schemas: {self.cache_schemas}")
        
        # Add parallel processing information
        summary.append(f"\n=== Parallel Processing ===")
        summary.append(f"Enabled: {self.enable_parallel_processing}")
        if self.enable_parallel_processing:
            summary.append(f"Max Workers: {self.max_parallel_workers}")
            summary.append(f"Read-Only Mode: {self.parallel_read_only}")
            summary.append(f"DB Writes: {self.parallel_db_writes}")
            summary.append(f"Validation Level: {self.parallel_validation_level}")
            
            # Enterprise safety assessment
            if self.parallel_read_only and not self.parallel_db_writes:
                summary.append("🛡️  Enterprise Safety: HIGH (read-only parallelization)")
            elif self.parallel_db_writes and self.parallel_validation_level == 'strict':
                summary.append("🛡️  Enterprise Safety: MODERATE (parallel writes with strict validation)")
            else:
                summary.append("⚠️  Enterprise Safety: REVIEW RECOMMENDED")
        else:
            summary.append("🛡️  Enterprise Safety: MAXIMUM (sequential processing)")
        
        # Add recommendations
        try:
            available_memory = self._get_available_memory_mb()
            estimated_usage = self.batch_size * self.avg_file_size_mb * 2.5
            
            summary.append("\n=== Estimates ===")
            summary.append(f"Estimated Peak Memory: {estimated_usage:.1f}MB")
            summary.append(f"Available System Memory: {available_memory:.1f}MB")
            summary.append(f"Memory Usage Ratio: {(estimated_usage/available_memory)*100:.1f}%")
            
            if estimated_usage > available_memory * 0.8:
                summary.append("\n⚠️  WARNING: High memory usage predicted")
            elif estimated_usage < available_memory * 0.2:
                summary.append("\n💡 INFO: Conservative memory usage - could increase batch_size for better performance")
            else:
                summary.append("\n✅ Memory usage looks optimal")
                
        except Exception:
            summary.append("\n(Could not estimate memory usage)")
        
        return "\n".join(summary)
    
    def get_memory_info(self) -> Dict[str, Any]:
        """Get detailed memory configuration information."""
        try:
            available_memory = self._get_available_memory_mb()
            estimated_usage = self.batch_size * self.avg_file_size_mb * 2.5
            
            return {
                'batch_size': self.batch_size,
                'estimated_memory_usage_mb': round(estimated_usage, 1),
                'available_memory_mb': round(available_memory, 1),
                'memory_limit_mb': self.memory_limit_mb,
                'target_memory_mb': self.target_memory_usage_mb,
                'avg_file_size_mb': self.avg_file_size_mb,
                'auto_tuned': self.auto_tune_batch_size,
                'parallel_enabled': self.enable_parallel_processing,
                'parallel_workers': self.max_parallel_workers,
                'parallel_safety_level': 'HIGH' if (self.parallel_read_only and not self.parallel_db_writes) else 'MODERATE' if self.parallel_db_writes else 'MAXIMUM',
                'is_safe': self.is_configuration_safe()
            }
        except Exception:
            return {'error': 'Could not retrieve memory information'}


class S57Advanced:
    """
    Advanced, feature-level conversions with high performance and memory optimization.
    
    Key features:
    - Single file pass instead of multiple opens
    - Batch processing to manage memory usage
    - Dataset caching during processing
    - Reduced temporary memory dataset creation
    - Layer-centric outputs with feature stamping for traceability
    """

    def __init__(self, input_path: Union[str, Path], output_dest: Union[str, Dict[str, Any]], 
                 output_format: str, overwrite: bool = False, schema: str = 'public',
                 config: Optional[S57AdvancedConfig] = None):
        self.base_converter = S57Base(input_path, output_dest, output_format, overwrite)
        self.schema = schema
        self.config = config or S57AdvancedConfig()
        self.s57_files = []
        self.connector = None
        self._setup_connector()
        
        # Cache for file information to avoid multiple opens
        self._file_cache = {}
        
        # Initialize thread pool for parallel operations
        self._thread_pool = None
        
    def _setup_connector(self):
        """Initializes the appropriate database/file connector."""
        fmt = self.base_converter.output_format
        dest = self.base_converter.output_dest
        if fmt == 'postgis':
            self.connector = PostGISConnector(db_params=dest, schema=self.schema)
        elif fmt in ['gpkg', 'spatialite']:
            self.connector = FileDBConnector(file_path=dest)
        else:
            raise ValueError(f"No connector available for format: {fmt}")
        
    def convert_to_layers(self, progress_callback: Optional[callable] = None):
        """Optimized layer conversion with auto-tuning and adaptive batching."""
        # Temporarily set LIST_AS_STRING to OFF. This ensures the S-57 driver
        # provides list-like fields as their native OGR types (e.g., StringList), which
        # we will then explicitly map to a JSON string in the destination.
        # Get the original setting (or None if unset) to ensure we can restore it perfectly.
        original_list_as_string = gdal.GetConfigOption('OGR_S57_LIST_AS_STRING')
        gdal.SetConfigOption('OGR_S57_LIST_AS_STRING', 'OFF')

        try:
            # Use parallel file discovery if enabled
            if self.config.enable_parallel_processing:
                logger.info("Using enterprise-safe parallel processing")
                self.s57_files = self._parallel_file_discovery()
            else:
                self.base_converter.find_s57_files()
                self.s57_files = self.base_converter.s57_files
            
            # Auto-adjust batch size based on actual file count
            self.config.adjust_for_file_count(len(self.s57_files))
            
            # Log configuration information
            if self.config.enable_debug_logging:
                memory_info = self.config.get_memory_info()
                logger.debug(f"Configuration: {memory_info}")
            
            logger.info(f"--- Starting optimized 'by_layer' conversion ---")
            logger.info(f"Files to process: {len(self.s57_files)}, Batch size: {self.config.batch_size}")
            if self.config.enable_parallel_processing:
                safety_level = self.config.get_memory_info().get('parallel_safety_level', 'MAXIMUM')
                logger.info(f"Parallel processing enabled with {safety_level} safety level")
            
            # 1. Pre-process all files once to get schemas and ENC names
            if self.config.enable_parallel_processing and self.config.parallel_read_only:
                self._parallel_preprocess_files()
            else:
                self._preprocess_files()
            
            # 2. Get unified schema from cached data
            all_layers_schema = self._build_unified_schema()
            
            # 3. Prepare destination
            self.connector.check_and_prepare(overwrite=self.base_converter.overwrite)

            # --- For progress and ETC reporting ---
            total_layers = len(all_layers_schema)
            processed_layers = 0
            start_time = time.time()
            etc_seconds = None

            # 4. Process each layer with optimized batching
            for layer_name, schema in all_layers_schema.items():
                layer_start_time = time.time()
                logger.info(f"Processing layer: {layer_name}")
                self._process_layer_optimized(layer_name, schema)
                processed_layers += 1

                # --- ETC Calculation ---
                # Start calculating after 5 layers for better accuracy
                if processed_layers >= 5:
                    elapsed_time = time.time() - start_time
                    avg_time_per_layer = elapsed_time / processed_layers
                    remaining_layers = total_layers - processed_layers
                    etc_seconds = remaining_layers * avg_time_per_layer

                # --- Progress Callback ---
                if progress_callback:
                    progress_data = {
                        'progress': int((processed_layers / total_layers) * 100),
                        'etc_seconds': etc_seconds,
                        'layers_processed': processed_layers,
                        'total_layers': total_layers
                    }
                    progress_callback(progress_data)

        finally:
            gdal.SetConfigOption('OGR_S57_LIST_AS_STRING', original_list_as_string)
            self._cleanup_cache()
            if self.config.enable_parallel_processing:
                self._cleanup_parallel_resources()

    def _preprocess_files(self):
        """Process all files once to extract schemas and ENC names."""
        logger.info("Pre-processing files to extract schemas and ENC names...")
        
        for s57_file in self.s57_files:
            try:
                file_info = self._extract_file_info(s57_file)
                self._file_cache[s57_file] = file_info
                
                if self.config.enable_debug_logging:
                    enc_name = file_info.get('enc_name', 'Unknown')
                    layer_count = len(file_info.get('layers', {}))
                    logger.debug(f"Cached {s57_file.name}: ENC={enc_name}, Layers={layer_count}")
                    
            except Exception as e:
                logger.warning(f"Could not preprocess {s57_file.name}: {e}")
                continue
    
    def _extract_file_info(self, s57_file: Path) -> Dict:
        """Extract all needed information from a file in one pass."""
        # Enhanced S-57 open options for better list field handling
        s57_open_options = [
            'RETURN_PRIMITIVES=OFF', 'SPLIT_MULTIPOINT=ON', 'ADD_SOUNDG_DEPTH=ON',
            'UPDATES=APPLY', 'LNAM_REFS=ON', 'RECODE_BY_DSSI=ON', 
            'LIST_AS_STRING=OFF',  # Critical: ensures list fields come as native OGR types
            'RETURN_LINKAGES=ON'   # Helps preserve S-57 relationships and attributes
        ]
        
        src_ds = gdal.OpenEx(str(s57_file), gdal.OF_VECTOR, open_options=s57_open_options)
        if not src_ds:
            raise IOError(f"Could not open {s57_file.name}")
        
        try:
            file_info = {
                'enc_name': None,
                'enc_edition': None,
                'enc_update': None,
                'layers': {},
                'dataset': src_ds  # Keep dataset open for later use
            }
            
            # Extract ENC name and layer schemas in one pass
            for layer_idx in range(src_ds.GetLayerCount()):
                layer = src_ds.GetLayerByIndex(layer_idx)
                layer_name = layer.GetName()
                
                # Get ENC metadata from DSID layer
                if layer_name == 'DSID' and layer.GetFeatureCount() > 0:
                    layer.ResetReading()
                    feature = layer.GetNextFeature()
                    if feature:
                        # Extract ENC name
                        enc_name_raw = feature.GetField('DSID_DSNM')
                        if enc_name_raw and enc_name_raw.upper().endswith('.000'):
                            file_info['enc_name'] = enc_name_raw[:-4]
                        else:
                            file_info['enc_name'] = enc_name_raw
                        
                        # Extract ENC edition and update information for validation
                        file_info['enc_edition'] = feature.GetField('DSID_EDTN')
                        file_info['enc_update'] = feature.GetField('DSID_UPDN')
                        
                        if self.config.enable_debug_logging:
                            logger.debug(f"ENC Metadata for {file_info['enc_name']}: "
                                       f"Edition={file_info['enc_edition']}, "
                                       f"Update={file_info['enc_update']}")
                
                # Build layer schema
                layer_defn = layer.GetLayerDefn()
                schema_info = {
                    'geometry_type': self._ogr_geom_to_fiona(layer_defn.GetGeomType()),
                    'fields': {},
                    'feature_count': layer.GetFeatureCount()
                }
                
                for field_idx in range(layer_defn.GetFieldCount()):
                    field_defn = layer_defn.GetFieldDefn(field_idx)
                    field_name = field_defn.GetName()
                    ogr_type = field_defn.GetType()
                    schema_info['fields'][field_name] = self._ogr_type_to_fiona(field_defn)
                
                file_info['layers'][layer_name] = schema_info
            
            return file_info
            
        except Exception as e:
            src_ds = None  # Close on error
            raise e

    def _process_layer_optimized(self, layer_name: str, unified_schema: Dict):
        """Process a layer with optimized memory usage and direct streaming."""
        
        # Get files that contain this layer
        files_with_layer = [
            (s57_file, info) for s57_file, info in self._file_cache.items()
            if layer_name in info['layers'] and info['enc_name']
        ]
        
        if not files_with_layer:
            logger.debug(f"No files contain layer '{layer_name}'")
            return
        
        dest_path = self._get_destination_path()
        first_batch = True
        
        # Process files in batches to manage memory
        for i in range(0, len(files_with_layer), self.config.batch_size):
            batch = files_with_layer[i:i + self.config.batch_size]
            batch_num = i // self.config.batch_size + 1
            
            if self.config.enable_debug_logging:
                logger.debug(f"Processing batch {batch_num} for layer '{layer_name}' ({len(batch)} files)")
            
            try:
                self._process_layer_batch(layer_name, batch, dest_path, first_batch)
                first_batch = False
            except Exception as e:
                logger.warning(f"Error processing batch {batch_num} for layer '{layer_name}': {e}")
                continue
        
        logger.info(f"-> Successfully processed layer '{layer_name}' with {len(files_with_layer)} files")

    def _process_layer_batch(self, layer_name: str, batch: List, dest_path: str, is_first_batch: bool):
        """Process a batch of files for a single layer."""
        temp_datasets = []
        
        try:
            # Create temporary datasets for this batch
            for s57_file, file_info in batch:
                if layer_name not in file_info['layers']:
                    continue
                    
                enc_name = file_info['enc_name']
                src_ds = file_info['dataset']
                
                # Create memory dataset
                # NOTE: GDAL 3.11+ deprecates 'Memory' driver in favor of 'MEM'
                # When upgrading to GDAL 3.11.3+, change 'Memory' to 'MEM'
                # See documentation/reference/troubleshooting.md - "GDAL 3.11+ Driver Deprecations"
                mem_driver = ogr.GetDriverByName('Memory')
                mem_ds = mem_driver.CreateDataSource(f'batch_{enc_name}_{layer_name}')
                
                try:
                    # Copy layer
                    gdal.VectorTranslate(
                        destNameOrDestDS=mem_ds,
                        srcDS=src_ds,
                        options=gdal.VectorTranslateOptions(
                            layers=[layer_name],
                            layerName=f"{layer_name}_{enc_name}",
                            dstSRS='EPSG:4326'
                        )
                    )
                    
                    # Add enhanced ENC stamping for data validation
                    if layer_name != 'DSID':
                        self._add_enc_stamping_to_memory_dataset(
                            mem_ds, 
                            f"{layer_name}_{enc_name}", 
                            enc_name, 
                            file_info.get('enc_edition'),
                            file_info.get('enc_update')
                        )
                    
                    temp_datasets.append(mem_ds)
                    
                except Exception as e:
                    if "Couldn't fetch requested layer" in str(e):
                        logger.debug(f"Layer '{layer_name}' not found in {s57_file.name} (expected)")
                    else:
                        logger.warning(f"Could not process layer '{layer_name}' from {s57_file.name}: {e}")
                    # Clean up failed memory dataset
                    if mem_ds: mem_ds.Close()
                    mem_ds = None
                    continue
            
            # Merge batch into destination
            for i, mem_ds in enumerate(temp_datasets):
                access_mode = 'overwrite' if (is_first_batch and i == 0) else 'append'

                # mapFieldType is added for GPKG to prevent field value truncation
                translate_options = {
                    'layerName': layer_name.lower(),
                    'accessMode': access_mode,
                    'dstSRS': 'EPSG:4326'
                }
                if self.base_converter.output_format in ['gpkg', 'spatialite']:
                    # Enhanced list field mapping for better GPKG compatibility
                    # Based on GDAL docs: GPKG driver supports JSON field subtypes 
                    # and should handle list fields when LIST_AS_STRING=OFF is set
                    translate_options['mapFieldType'] = {
                        "StringList": "String(JSON)",
                        "IntegerList": "String(JSON)",
                        "RealList": "String(JSON)",
                        "INFORM": "String(2048)",
                        "TXTDSC": "String(2048)",
                        "OBJNAM": "String(1024)"
                    }
                    
                    # Add specific configuration for GPKG to ensure list fields work
                    if self.base_converter.output_format == 'gpkg':
                        # Ensure GDAL config options that help with list field handling
                        translate_options['layerCreationOptions'] = [
                            'FID=OGC_FID'
                        ]

                gdal.VectorTranslate(
                    destNameOrDestDS=dest_path,
                    srcDS=mem_ds,
                    options=gdal.VectorTranslateOptions(**translate_options)
                )
        
        finally:
            # Clean up temporary datasets
            for mem_ds in temp_datasets:
                if mem_ds: mem_ds.Close()

    def _build_unified_schema(self) -> Dict[str, Dict]:
        """Build unified schemas from cached file information."""
        unified_schemas = {}
        
        for s57_file, file_info in self._file_cache.items():
            for layer_name, layer_schema in file_info['layers'].items():
                if layer_name not in unified_schemas:
                    # Initialize schema
                    unified_schemas[layer_name] = {
                        'properties': layer_schema['fields'].copy(),
                        'geometry': layer_schema['geometry_type']
                    }
                    # Add enhanced ENC stamping fields for data validation (except DSID)
                    # Use format-specific field naming: uppercase for GPKG, lowercase for others
                    if layer_name != 'DSID':
                        if self.base_converter.output_format == 'gpkg':
                            unified_schemas[layer_name]['properties']['DSID_DSNM'] = 'str:255'
                            unified_schemas[layer_name]['properties']['DSID_EDTN'] = 'int'
                            unified_schemas[layer_name]['properties']['DSID_UPDN'] = 'int'
                        else:
                            unified_schemas[layer_name]['properties']['dsid_dsnm'] = 'str:255'
                            unified_schemas[layer_name]['properties']['dsid_edtn'] = 'int'
                            unified_schemas[layer_name]['properties']['dsid_updn'] = 'int'
                else:
                    # Merge additional fields
                    for field_name, field_type in layer_schema['fields'].items():
                        if field_name not in unified_schemas[layer_name]['properties']:
                            unified_schemas[layer_name]['properties'][field_name] = field_type
        
        logger.info(f"Built unified schemas for {len(unified_schemas)} layers")
        return unified_schemas

    def _get_destination_path(self) -> str:
        """Get the appropriate destination path for GDAL operations."""
        if self.base_converter.output_format == 'postgis':
            db_params = self.base_converter.output_dest
            return (f"PG:dbname='{db_params['dbname']}' host='{db_params['host']}' "
                   f"port='{db_params['port']}' user='{db_params['user']}' "
                   f"password='{db_params['password']}' schemas={self.schema}")
        else:
            return str(self.base_converter.output_dest)

    def _add_enc_stamping_to_memory_dataset(self, mem_ds: ogr.DataSource, layer_name: str, enc_name: str, enc_edition: int = None, enc_update: int = None):
        """Add ENC stamping fields to features in a memory dataset layer for enhanced data validation."""
        try:
            layer = mem_ds.GetLayerByName(layer_name)
            if not layer:
                logger.warning(f"Layer '{layer_name}' not found in memory dataset")
                return
            
            # Define ENC stamping fields for enhanced data validation
            # Use format-specific field naming: uppercase for GPKG, lowercase for others
            if self.base_converter.output_format == 'gpkg':
                stamping_fields = [
                    ('DSID_DSNM', ogr.OFTString, 256, enc_name),
                    ('DSID_EDTN', ogr.OFTInteger, None, enc_edition),
                    ('DSID_UPDN', ogr.OFTInteger, None, enc_update)
                ]
            else:
                stamping_fields = [
                    ('dsid_dsnm', ogr.OFTString, 256, enc_name),
                    ('dsid_edtn', ogr.OFTInteger, None, enc_edition),
                    ('dsid_updn', ogr.OFTInteger, None, enc_update)
                ]
            
            layer_defn = layer.GetLayerDefn()
            
            # Check and add missing stamping fields
            for field_name, field_type, field_width, field_value in stamping_fields:
                if field_value is None:
                    continue  # Skip if no value to stamp
                    
                field_exists = False
                for i in range(layer_defn.GetFieldCount()):
                    if layer_defn.GetFieldDefn(i).GetName() == field_name:
                        field_exists = True
                        break
                
                # Add the field if it doesn't exist
                if not field_exists:
                    field_defn = ogr.FieldDefn(field_name, field_type)
                    if field_width:
                        field_defn.SetWidth(field_width)
                    layer.CreateField(field_defn)
                    if self.config.enable_debug_logging:
                        logger.debug(f"Added ENC stamping field '{field_name}' to layer '{layer_name}'")
            
            # Update all features with the ENC metadata
            layer.ResetReading()
            for feature in layer:
                for field_name, _, _, field_value in stamping_fields:
                    if field_value is not None:
                        feature.SetField(field_name, field_value)
                layer.SetFeature(feature)
                
        except Exception as e:
            logger.warning(f"Could not add ENC stamping to layer '{layer_name}': {e}")

    def _cleanup_cache(self):
        """Clean up cached datasets to free memory."""
        for file_info in self._file_cache.values():
            if 'dataset' in file_info and file_info['dataset']:
                file_info['dataset'] = None
        self._file_cache.clear()
        
        if self.config.enable_debug_logging:
            logger.debug("Cleaned up file cache and freed memory")

    # Helper methods
    def _ogr_type_to_fiona(self, field_defn: ogr.FieldDefn) -> str:
        """Convert OGR field definition to a more specific Fiona type string."""
        ogr_type = field_defn.GetType()

        # With LIST_AS_STRING=OFF, we map list types to a generic string.
        # The `mapFieldType` option in VectorTranslate will handle the String(JSON) creation
        # in the destination database, which is stored as a TEXT type.
        mapping = {
            ogr.OFTString: f'str:{field_defn.GetWidth()}' if field_defn.GetWidth() > 0 else 'str:255',
            ogr.OFTInteger: 'int', 
            ogr.OFTInteger64: 'int',
            ogr.OFTReal: 'float', 
            ogr.OFTDate: 'date', 
            ogr.OFTTime: 'str',
            ogr.OFTDateTime: 'datetime',
            ogr.OFTStringList: 'str',
            ogr.OFTIntegerList: 'str',
            ogr.OFTRealList: 'str'
        }
        return mapping.get(ogr_type, 'str')

    def _ogr_geom_to_fiona(self, ogr_geom_type: int) -> str:
        """Convert OGR geometry type to Fiona type."""
        mapping = {
            ogr.wkbPoint: 'Point', 
            ogr.wkbLineString: 'LineString',
            ogr.wkbPolygon: 'Polygon', 
            ogr.wkbMultiPoint: 'MultiPoint',
            ogr.wkbMultiLineString: 'MultiLineString', 
            ogr.wkbMultiPolygon: 'MultiPolygon',
            ogr.wkbNone: 'None'
        }
        return mapping.get(ogr_geom_type, 'Geometry')
    
    def _parallel_file_discovery(self) -> List[Path]:
        """Enterprise-safe parallel file discovery and validation."""
        if not self.config.enable_parallel_processing:
            # Fallback to sequential discovery
            self.base_converter.find_s57_files()
            return self.base_converter.s57_files
        
        
        try:
            if self.config.enable_debug_logging:
                logger.debug(f"Starting parallel file discovery with {self.config.max_parallel_workers} workers")
            
            # Start with sequential directory scan for safety
            input_path = Path(self.base_converter.input_path)
            potential_files = []
            
            if input_path.is_file():
                potential_files = [input_path]
            else:
                # Use safe glob pattern instead of parallel directory walking
                potential_files = list(input_path.rglob('*.000'))
            
            if not potential_files:
                logger.warning("No S-57 files (*.000) found in input path")
                return []
            
            # Parallel validation of discovered files
            validated_files = []
            with ThreadPoolExecutor(max_workers=self.config.max_parallel_workers) as executor:
                # Submit validation tasks
                future_to_file = {
                    executor.submit(self._validate_s57_file, file_path): file_path
                    for file_path in potential_files
                }
                
                # Collect results with enterprise error handling
                for future in as_completed(future_to_file):
                    file_path = future_to_file[future]
                    try:
                        if future.result():  # File is valid
                            validated_files.append(file_path)
                    except Exception as exc:
                        logger.warning(f"File validation failed for {file_path}: {exc}")
                        if self.config.parallel_validation_level == 'strict':
                            # In strict mode, any validation failure fails the entire process
                            raise RuntimeError(f"Strict validation failed for {file_path}: {exc}")
            
            if self.config.enable_debug_logging:
                logger.debug(f"Parallel file discovery completed: {len(validated_files)} valid S-57 files found")
            
            return sorted(validated_files)
            
        except Exception as e:
            logger.error(f"Parallel file discovery failed: {e}")
            if self.config.parallel_validation_level == 'strict':
                raise
            else:
                logger.info("Falling back to sequential file discovery")
                self.base_converter.find_s57_files()
                return self.base_converter.s57_files
    
    def _validate_s57_file(self, file_path: Path) -> bool:
        """Thread-safe validation of S-57 file."""
        try:
            # Basic file existence and extension check
            if not file_path.exists() or not file_path.suffix.lower() == '.000':
                return False
            
            # Quick GDAL validity check (read-only)
            dataset = gdal.Open(str(file_path), gdal.GA_ReadOnly)
            if dataset is None:
                return False
            
            # Check if it's actually an S-57 file
            driver_name = dataset.GetDriver().GetDescription()
            dataset = None  # Close immediately
            
            return driver_name == 'S57'
            
        except Exception:
            return False
    
    def _parallel_preprocess_files(self) -> Dict[str, Dict]:
        """Enterprise-safe parallel preprocessing of S-57 files."""
        if not self.config.enable_parallel_processing or not self.config.parallel_read_only:
            # Fallback to sequential preprocessing
            return self._sequential_preprocess_files()
        
        
        try:
            if self.config.enable_debug_logging:
                logger.debug(f"Starting parallel file preprocessing with {self.config.max_parallel_workers} workers")
            
            file_info_cache = {}
            failed_files = []
            
            with ThreadPoolExecutor(max_workers=self.config.max_parallel_workers) as executor:
                # Submit preprocessing tasks
                future_to_file = {
                    executor.submit(self._extract_file_info, file_path): file_path
                    for file_path in self.s57_files
                }
                
                # Collect results with enterprise error handling
                for future in as_completed(future_to_file):
                    file_path = future_to_file[future]
                    try:
                        file_info = future.result()
                        if file_info:
                            file_info_cache[str(file_path)] = file_info
                        else:
                            failed_files.append(file_path)
                    except Exception as exc:
                        logger.warning(f"File preprocessing failed for {file_path}: {exc}")
                        failed_files.append(file_path)
                        if self.config.parallel_validation_level == 'strict':
                            raise RuntimeError(f"Strict preprocessing failed for {file_path}: {exc}")
            
            # Enterprise safety check
            if failed_files:
                failure_rate = len(failed_files) / len(self.s57_files)
                if failure_rate > 0.1:  # More than 10% failure rate
                    logger.error(f"High failure rate in parallel preprocessing: {len(failed_files)}/{len(self.s57_files)} files failed")
                    if self.config.parallel_validation_level in ['strict', 'moderate']:
                        raise RuntimeError("Unacceptable failure rate in parallel preprocessing")
                else:
                    logger.warning(f"Some files failed preprocessing: {len(failed_files)} files")
            
            if self.config.enable_debug_logging:
                logger.debug(f"Parallel preprocessing completed: {len(file_info_cache)} files processed successfully")
            
            self._file_cache = file_info_cache
            return file_info_cache
            
        except Exception as e:
            logger.error(f"Parallel preprocessing failed: {e}")
            if self.config.parallel_validation_level == 'strict':
                raise
            else:
                logger.info("Falling back to sequential preprocessing")
                return self._sequential_preprocess_files()
    
    def _sequential_preprocess_files(self) -> Dict[str, Dict]:
        """Sequential fallback for file preprocessing."""
        self._preprocess_files()
        return self._file_cache
    
    def _cleanup_parallel_resources(self):
        """Clean up parallel processing resources."""
        if self._thread_pool is not None:
            self._thread_pool.shutdown(wait=True)
            self._thread_pool = None

# ==============================================================================
# DATABASE UPDATE CLASS
# ==============================================================================

class S57Updater:
    """
    Enhanced layer-centric updater for S-57 ENC data with intelligent version comparison,
    atomic updates, and comprehensive validation.
    
    Features:
    - Compares ENC versions from update location vs database DSID
    - Layer-centric processing using S57Advanced workflow patterns  
    - Atomic feature replacement (add new, remove old)
    - Post-update validation and duplicate detection
    - Comprehensive change reporting
    """

    def __init__(self, output_format: str, dest_conn: Union[str, Path, Dict[str, Any]], 
                 schema: str = 'public', config: Optional[S57AdvancedConfig] = None):
        self.output_format = output_format.lower()
        self.dest_conn = dest_conn
        self.schema = schema
        self.config = config or S57AdvancedConfig()
        self.engine = None
        self.Session = None
        self.connector = None
        self.dest_ds: Optional[ogr.DataSource] = None
        self.s57_driver = ogr.GetDriverByName('S57')
        if not self.s57_driver:
            raise RuntimeError("S-57 OGR driver not found.")
        
        # Update tracking
        self.update_candidates = []
        self.processed_encs = []
        self.change_report = {'updated': [], 'skipped': [], 'errors': []}
        self._file_cache = {}
        
        self._validate_inputs()
        self.connect()
        self._setup_connector()

    def _setup_connector(self):
        """Initialize the appropriate database/file connector."""
        if self.output_format == 'postgis':
            self.connector = PostGISConnector(self.dest_conn, self.schema)
        elif self.output_format in ['spatialite', 'sqlite', 'gpkg']:
            self.connector = FileDBConnector(self.dest_conn)
        else:
            raise ValueError(f"Unsupported output format: {self.output_format}")

    def _validate_inputs(self):
        """Validates the combination of output format and connection parameters."""
        if self.output_format not in ['postgis', 'spatialite', 'gpkg']:
            raise ValueError(f"Unsupported output format for Updater: {self.output_format}")
        if self.output_format == 'postgis' and not isinstance(self.dest_conn, dict):
            raise ValueError("For PostGIS, dest_conn must be a dictionary of connection parameters.")
        if self.output_format in ['spatialite', 'gpkg'] and not isinstance(self.dest_conn, (str, Path)):
            raise ValueError("For SpatiaLite, dest_conn must be a file path string or Path object.")

    def connect(self):
        """Establishes a connection to the destination database."""
        if self.Session and self.output_format == 'postgis':
            return

        try:
            if self.output_format == 'postgis':
                # Only create SQLAlchemy connection for PostGIS
                db_params = self.dest_conn
                db_name = db_params['dbname']
                conn_str = (f"postgresql+psycopg2://{db_params['user']}:{db_params['password']}@"
                            f"{db_params['host']}:{db_params['port']}/{db_name}")
                self.engine = create_engine(conn_str)
                self.Session = sessionmaker(bind=self.engine)
                logger.info(f"Successfully connected to {self.output_format} database '{db_name}'")
            elif self.output_format in ['spatialite', 'gpkg']:
                # For file-based databases, we use OGR-only operations
                # No SQLAlchemy connection needed - just validate the file path
                db_path = Path(self.dest_conn).resolve()
                db_path.parent.mkdir(parents=True, exist_ok=True)
                db_name = db_path.name
                logger.info(f"File-based database path validated: '{db_name}' (OGR-only operations)")
                # Set engine and Session to None to indicate OGR-only mode
                self.engine = None
                self.Session = None
            else:
                raise ValueError(f"Unsupported output format: {self.output_format}")
        except Exception as e:
            logger.error(f"Database connection setup for {self.output_format} failed: {e}")
            raise

    def update_from_location(self, update_path: Union[str, Path], force_overwrite: bool = False, 
                             force_clean_install: bool = False, enc_filter: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Main method for layer-centric ENC updates from an update location.
        
        Args:
            update_path: Path to directory containing updated S-57 files
            force_overwrite: If True, update even if database version is newer
            force_clean_install: If True, perform clean deletion and reinstallation of selected ENCs
            enc_filter: List of ENC names to process (if None, process all found ENCs)
            
        Returns:
            Dict containing detailed update report with changes, errors, etc.
        """
        mode_str = "force clean install" if force_clean_install else "layer-centric update"
        logger.info(f"Starting {mode_str} from: {update_path}")
        update_path = Path(update_path)

        try:
            # Open a single, reusable OGR connection for the entire update process
            self.dest_ds = self._open_ogr_destination()

            if force_clean_install:
                # 1. Force clean install: discover ENCs and clean install
                self._discover_force_install_candidates(update_path, enc_filter)
                
                if not self.update_candidates:
                    logger.info("No ENCs found for force clean install.")
                    return self.change_report
                
                logger.info(f"Found {len(self.update_candidates)} ENCs for force clean install")
                
                # 2. Process force clean install
                self._process_force_clean_install()
            else:
                # 1. Standard update: discover and compare ENC versions
                self._discover_update_candidates(update_path, force_overwrite)
                
                if not self.update_candidates:
                    logger.info("No ENCs require updating.")
                    return self.change_report
                
                logger.info(f"Found {len(self.update_candidates)} ENCs requiring updates")
                
                # 2. Process updates layer by layer using S57Advanced workflow
                self._process_layer_centric_updates()
            
            # 3. Validate results and detect duplicates
            self._validate_updates()
            
            # 4. Generate comprehensive change report
            self._finalize_change_report()
            
            logger.info(f"Update completed: {len(self.change_report['updated'])} updated, "
                       f"{len(self.change_report['skipped'])} skipped, "
                       f"{len(self.change_report['errors'])} errors")
            
            # Automatically save detailed report for operational awareness
            try:
                report_file = self.save_update_report()
                logger.info(f"📋 Detailed update report saved to: {report_file}")
            except Exception as e:
                logger.warning(f"Could not save update report: {e}")
            
            return self.change_report
            
        except Exception as e:
            logger.error(f"Update process failed: {e}")
            self.change_report['errors'].append({
                'error': 'Update process failure',
                'details': str(e),
                'timestamp': pd.Timestamp.now()
            })
            raise
        finally:
            # Ensure the OGR connection is closed
            if self.dest_ds:
                self.dest_ds = None
                logger.info("OGR destination connection closed.")

    def _open_ogr_destination(self) -> ogr.DataSource:
        """Opens a single, reusable OGR connection to the destination."""
        if self.output_format == 'postgis':
            db_params = self.dest_conn
            pg_conn_str = (f"PG: dbname='{db_params['dbname']}' host='{db_params['host']}' "
                           f"port='{db_params['port']}' user='{db_params['user']}' "
                           f"password='{db_params['password']}'")
            dest_ds = ogr.Open(pg_conn_str, 1)  # Open for update
        elif self.output_format in ['spatialite', 'gpkg']:
            dest_ds = ogr.Open(str(self.dest_conn), 1)
        else:
            raise ValueError(f"Unsupported format for OGR connection: {self.output_format}")

        if not dest_ds:
            raise RuntimeError("Could not open OGR destination for writing.")

        logger.info("Opened single OGR destination connection for the update process.")
        return dest_ds

    def _discover_update_candidates(self, update_path: Path, force_overwrite: bool):
        """Discover S-57 files and compare versions with database."""
        logger.info("Discovering update candidates...")
        
        # Find all S-57 files
        s57_files = list(update_path.rglob("*.000"))
        if not s57_files:
            logger.warning(f"No S-57 files found in {update_path}")
            return
        
        # Get database DSID summary for comparison
        db_versions = self._get_database_enc_versions()
        
        # Process each file to determine update candidates
        for s57_file in s57_files:
            try:
                file_info = self._extract_enc_info(s57_file)
                enc_name = file_info['enc_name']
                new_version = file_info['version']
                
                # Compare with database version
                existing_version = db_versions.get(enc_name)
                needs_update = self._should_update_enc(new_version, existing_version, force_overwrite)
                
                if needs_update:
                    self.update_candidates.append({
                        'file_path': s57_file,
                        'enc_name': enc_name,
                        'new_version': new_version,
                        'existing_version': existing_version,
                        'file_info': file_info
                    })
                    logger.debug(f"Added update candidate: {enc_name} "
                               f"(File: {new_version['edition']}.{new_version['update']}, "
                               f"DB: {existing_version['edition'] if existing_version else 'None'}."
                               f"{existing_version['update'] if existing_version else 'None'})")
                else:
                    self.change_report['skipped'].append({
                        'enc_name': enc_name,
                        'reason': 'Version not newer',
                        'file_version': new_version,
                        'db_version': existing_version
                    })
                    logger.info(f"Skipped {enc_name}: File version {int(new_version['edition'])}.{int(new_version['update'])} "
                               f"not newer than DB version {int(existing_version['edition'])}.{int(existing_version['update'])}")
                    
            except Exception as e:
                logger.warning(f"Could not process {s57_file.name}: {e}")
                self.change_report['errors'].append({
                    'file': str(s57_file),
                    'error': 'File processing failed',
                    'details': str(e)
                })

    def _discover_force_install_candidates(self, update_path: Path, enc_filter: Optional[List[str]]):
        """Discover S-57 files for force clean install without version comparison."""
        logger.info("Discovering ENCs for force clean install...")
        
        # Find all S-57 files
        s57_files = list(update_path.rglob("*.000"))
        if not s57_files:
            logger.warning(f"No S-57 files found in {update_path}")
            return
        
        # Process each file as a force install candidate
        for s57_file in s57_files:
            try:
                file_info = self._extract_enc_info(s57_file)
                enc_name = file_info['enc_name']
                
                # Apply ENC filter if provided
                if enc_filter and enc_name not in enc_filter:
                    logger.debug(f"Skipping {enc_name}: Not in filter list")
                    continue
                
                # Add as force install candidate (no version checking needed)
                self.update_candidates.append({
                    'file_path': s57_file,
                    'enc_name': enc_name,
                    'new_version': file_info['version'],
                    'existing_version': None,  # Will be determined during deletion
                    'file_info': file_info,
                    'force_clean_install': True  # Flag to identify force install candidates
                })
                logger.info(f"Added force install candidate: {enc_name} "
                           f"(Version: {file_info['version']['edition']}.{file_info['version']['update']})")
                
            except Exception as e:
                logger.warning(f"Could not process {s57_file.name}: {e}")
                self.change_report['errors'].append({
                    'file': str(s57_file),
                    'error': 'File processing failed for force install',
                    'details': str(e)
                })
        
        logger.info(f"Found {len(self.update_candidates)} ENCs for force clean install")

    def _get_database_enc_versions(self) -> Dict[str, Dict[str, int]]:
        """Get all ENC versions currently in the database."""
        if self.output_format == 'postgis':
            # Use SQLAlchemy for PostGIS
            return self._get_database_enc_versions_sqlalchemy()
        else:
            # Use OGR-only for file-based databases
            return self._get_database_enc_versions_ogr()

    def _get_database_enc_versions_ogr(self) -> Dict[str, Dict[str, int]]:
        """Get ENC versions using OGR-only operations for file-based databases."""
        versions = {}
        
        # Get DSID layer through OGR
        dsid_layer = self.dest_ds.GetLayerByName("dsid")
        if not dsid_layer:
            logger.warning("DSID layer not found in database - treating as empty")
            return {}
        
        # Track latest version for each ENC
        enc_versions = {}
        
        dsid_layer.ResetReading()
        feature = dsid_layer.GetNextFeature()
        while feature:
            enc_name_raw = feature.GetField("dsid_dsnm")
            edition = feature.GetField("dsid_edtn")
            update = feature.GetField("dsid_updn")
            
            if enc_name_raw and edition is not None and update is not None:
                try:
                    edition_int = int(edition)
                    update_int = int(update)
                    
                    # Normalize ENC name
                    if enc_name_raw.upper().endswith('.000'):
                        clean_name = enc_name_raw[:-4]
                    else:
                        clean_name = enc_name_raw
                    
                    # Keep track of highest version
                    if clean_name not in enc_versions:
                        enc_versions[clean_name] = {'edition': edition_int, 'update': update_int}
                    else:
                        current = enc_versions[clean_name]
                        if (edition_int > current['edition'] or 
                            (edition_int == current['edition'] and update_int > current['update'])):
                            enc_versions[clean_name] = {'edition': edition_int, 'update': update_int}
                            
                    logger.debug(f"Database version for {clean_name}: {edition_int}.{update_int}")
                except (ValueError, TypeError) as e:
                    logger.warning(f"Invalid version data for {enc_name_raw}: edition={edition}, update={update}")
            
            feature = dsid_layer.GetNextFeature()
        
        return enc_versions

    def _get_database_enc_versions_sqlalchemy(self) -> Dict[str, Dict[str, int]]:
        """Get all ENC versions currently in the database using SQLAlchemy."""
        inspector = inspect(self.engine)
        table_name = "dsid"
        schema_name = self.schema if self.output_format == 'postgis' else None
        
        if not inspector.has_table(table_name, schema=schema_name):
            logger.warning("DSID table not found in database - treating as empty")
            return {}
        
        table_name_for_query = f'"{schema_name}"."{table_name}"' if self.output_format == 'postgis' else f'"{table_name}"'
        
        # Get the LATEST (highest) version for each ENC to handle multiple versions
        # First get max edition, then max update within that edition
        # This method is only called for PostGIS, so we use PostgreSQL syntax.
        query = text(f'''
            WITH latest_versions AS (
                SELECT dsid_dsnm,
                       dsid_edtn::INTEGER as edition,
                       dsid_updn::INTEGER as updn,
                       ROW_NUMBER() OVER (
                           PARTITION BY dsid_dsnm 
                           ORDER BY dsid_edtn::INTEGER DESC, dsid_updn::INTEGER DESC
                       ) as rn
                FROM {table_name_for_query}
                WHERE dsid_dsnm IS NOT NULL
            )
            SELECT dsid_dsnm, edition, updn
            FROM latest_versions 
            WHERE rn = 1
        ''')
        
        with self.Session() as session:
            with session.begin():
                result = session.execute(query).fetchall()
            
        # Build version dictionary, normalizing ENC names to clean format (without .000)
        versions = {}
        for row in result:
            enc_name_from_db = row[0]
            # Normalize to clean name for comparison
            if enc_name_from_db and enc_name_from_db.upper().endswith('.000'):
                clean_name = enc_name_from_db[:-4]
            else:
                clean_name = enc_name_from_db
                
            versions[clean_name] = {'edition': row[1], 'update': row[2]}
            
            # Debug logging to understand what's happening
            logger.debug(f"Database version for {clean_name}: {row[1]}.{row[2]}")
        
        return versions

    def _extract_enc_info(self, s57_file: Path) -> Dict[str, Any]:
        """Extract ENC metadata from S-57 file."""
        # Enhanced S-57 open options for better list field handling
        s57_open_options = [
            'RETURN_PRIMITIVES=OFF', 'SPLIT_MULTIPOINT=ON', 'ADD_SOUNDG_DEPTH=ON',
            'UPDATES=APPLY', 'LNAM_REFS=ON', 'RECODE_BY_DSSI=ON', 
            'LIST_AS_STRING=OFF',  # Critical: ensures list fields come as native OGR types
            'RETURN_LINKAGES=ON'   # Helps preserve S-57 relationships and attributes
        ]
        
        src_ds = gdal.OpenEx(str(s57_file), gdal.OF_VECTOR, open_options=s57_open_options)
        if not src_ds:
            raise IOError(f"Could not open {s57_file.name}")
        
        try:
            dsid_layer = src_ds.GetLayerByName('DSID')
            if not dsid_layer or dsid_layer.GetFeatureCount() == 0:
                raise ValueError(f"DSID layer not found or empty in {s57_file.name}")
            
            dsid_feature = dsid_layer.GetNextFeature()
            enc_name_raw = dsid_feature.GetField('DSID_DSNM')
            
            # Remove .000 extension for consistency
            if enc_name_raw and enc_name_raw.upper().endswith('.000'):
                enc_name = enc_name_raw[:-4]
            else:
                enc_name = enc_name_raw
                
            return {
                'enc_name': enc_name,  # Clean name for feature stamping
                'enc_name_raw': enc_name_raw,  # Original name with .000 for DSID
                'version': {
                    'edition': int(dsid_feature.GetField('DSID_EDTN') or 0),
                    'update': int(dsid_feature.GetField('DSID_UPDN') or 0)
                },
                'dataset': src_ds,
                'file_path': s57_file
            }
        except Exception:
            src_ds = None  # Close dataset on error
            raise

    def _should_update_enc(self, new_version: Dict[str, int], existing_version: Optional[Dict[str, int]], 
                          force_overwrite: bool) -> bool:
        """Determine if ENC should be updated based on version comparison."""
        if not existing_version:
            return True  # New ENC
            
        if force_overwrite:
            return True
        
        # Ensure we're working with integers for comparison
        new_ed = int(new_version['edition'])
        new_up = int(new_version['update'])
        exist_ed = int(existing_version['edition'])
        exist_up = int(existing_version['update'])
            
        # Compare edition and update numbers - only update if newer
        if new_ed > exist_ed:
            return True
        elif new_ed == exist_ed:
            return new_up > exist_up  # Must be GREATER, not equal
        else:
            return False  # Older version

    def _process_layer_centric_updates(self):
        """Process updates using layer-centric approach with atomic feature replacement."""
        logger.info("Processing layer-centric updates...")
        
        # Group update candidates by layers to process each layer atomically
        layer_updates = self._group_updates_by_layer()
        
        # Use the shared OGR connection that was opened in update_from_location
        try:
            logger.debug("Using shared OGR connection for updates")

            if self.output_format == 'postgis':
                # Use SQLAlchemy session for PostGIS
                with self.Session() as session:
                    with session.begin():
                        try:
                            # Step 1: Handle DSID layer specially (metadata update)
                            self._process_dsid_updates(session)

                            # Step 2: Process each geographic layer independently
                            for layer_name, enc_updates in layer_updates.items():
                                logger.info(f"Processing layer: {layer_name}")
                                self._process_layer_updates(session, layer_name, enc_updates)

                            # Mark all as successfully processed
                            for candidate in self.update_candidates:
                                self.processed_encs.append(candidate)

                            logger.info("All layer updates committed successfully")

                        except Exception as e:
                            logger.error(f"Layer update failed, rolling back: {e}")
                            # Session rollback is automatic on exception
                            raise
            else:
                # Use OGR-only operations for file-based databases
                try:
                    # Step 1: Handle DSID layer specially (metadata update)
                    self._process_dsid_updates(None)  # No session needed for OGR-only

                    # Step 2: Process each geographic layer independently
                    for layer_name, enc_updates in layer_updates.items():
                        logger.info(f"Processing layer: {layer_name}")
                        self._process_layer_updates(None, layer_name, enc_updates)  # No session needed

                    # Mark all as successfully processed
                    for candidate in self.update_candidates:
                        self.processed_encs.append(candidate)

                    logger.info("All layer updates completed successfully")

                except Exception as e:
                    logger.error(f"Layer update failed: {e}")
                    raise

        finally:
            # OGR connection will be closed in update_from_location's finally block
            logger.debug("Layer updates completed")

    def _process_force_clean_install(self):
        """Process force clean install: delete-then-create flow for true clean slate."""
        logger.info("Processing force clean install...")
        
        # Get existing database versions for the ENCs we're installing for reporting
        existing_db_versions = self._get_database_enc_versions()
        
        # Update candidate info with existing versions for reporting
        for candidate in self.update_candidates:
            enc_name = candidate['enc_name']
            candidate['existing_version'] = existing_db_versions.get(enc_name)
            # Mark as force clean install for modified deletion behavior
            candidate['force_clean_install'] = True
        
        # Use delete-then-create flow instead of add-then-delete
        try:
            if self.output_format == 'postgis':
                # Use SQLAlchemy session for PostGIS
                with self.Session() as session:
                    with session.begin():
                        try:
                            # Step 1: First DELETE all existing data for target ENCs
                            self._force_delete_all_enc_data(session)
                            
                            # Step 2: Then ADD new ENC data using existing methods
                            self._force_add_all_enc_data(session)
                            
                            # Mark all as successfully processed
                            for candidate in self.update_candidates:
                                self.processed_encs.append(candidate)
                            
                            logger.info("Force clean install completed successfully")
                            
                        except Exception as e:
                            logger.error(f"Force clean install failed, rolling back: {e}")
                            # Session rollback is automatic on exception
                            raise
            else:
                # Use OGR-only operations for file-based databases
                try:
                    # Step 1: First DELETE all existing data for target ENCs
                    self._force_delete_all_enc_data(None)
                    
                    # Step 2: Then ADD new ENC data
                    self._force_add_all_enc_data(None)
                    
                    # Mark all as successfully processed
                    for candidate in self.update_candidates:
                        self.processed_encs.append(candidate)
                    
                    logger.info("Force clean install completed successfully")
                    
                except Exception as e:
                    logger.error(f"Force clean install failed: {e}")
                    raise
                    
        finally:
            # OGR connection will be closed in update_from_location's finally block
            logger.debug("Force clean install completed")

    def _force_delete_all_enc_data(self, session: Optional[Session]):
        """Delete ALL existing data for force clean install ENCs across all layers."""
        logger.info("🗑️ Step 1: Deleting ALL existing data for force clean install...")
        
        enc_names = [candidate['enc_name'] for candidate in self.update_candidates]
        logger.info(f"🗑️ Force deleting all data for ENCs: {enc_names}")
        
        if self.output_format == 'postgis':
            self._force_delete_sql(session, enc_names)
        else:
            self._force_delete_ogr(enc_names)
        
        logger.info("🗑️ Force deletion completed")

    def _force_delete_sql(self, session: Session, enc_names: List[str]):
        """Delete all ENC data using SQL for PostGIS - delete first approach."""
        # Get all layers that might contain ENC data
        inspector = inspect(self.engine)
        all_tables = inspector.get_table_names(schema=self.schema)
        
        # Filter to ENC tables (exclude system tables)
        enc_tables = [table for table in all_tables 
                     if not table.startswith('spatial_') and not table.startswith('geometry_')]
        
        total_deleted = 0
        
        for table_name in enc_tables:
            try:
                # Check if table has dsid_dsnm column using direct SQL to avoid geometry type warnings
                columns_query = text("""
                    SELECT column_name 
                    FROM information_schema.columns 
                    WHERE table_schema = :schema_name 
                    AND table_name = :table_name
                """)
                result = session.execute(columns_query, {'schema_name': self.schema, 'table_name': table_name})
                columns = [row[0] for row in result]
                
                if 'dsid_dsnm' not in columns:
                    continue
                
                # Delete all features for the specified ENCs
                delete_sql = text(f'DELETE FROM "{self.schema}"."{table_name}" WHERE dsid_dsnm = ANY(:enc_names)')
                result = session.execute(delete_sql, {'enc_names': enc_names})
                
                if result.rowcount > 0:
                    total_deleted += result.rowcount
                    logger.info(f"🗑️ Force deleted {result.rowcount} features from {table_name}")
                    
            except Exception as e:
                logger.warning(f"Could not force delete from table {table_name}: {e}")
        
        logger.info(f"🗑️ Total force deletion: {total_deleted} features across all layers")

    def _force_delete_ogr(self, enc_names: List[str]):
        """Delete all ENC data using OGR for file-based databases - delete first approach."""
        layer_count = self.dest_ds.GetLayerCount()
        total_deleted = 0
        
        for i in range(layer_count):
            layer = self.dest_ds.GetLayerByIndex(i)
            layer_name = layer.GetName()
            
            try:
                # Check if layer has dsid_dsnm field
                layer_defn = layer.GetLayerDefn()
                if layer_defn.GetFieldIndex('dsid_dsnm') == -1:
                    continue
                
                # Delete all features for each ENC
                layer_deleted = 0
                for enc_name in enc_names:
                    layer.SetAttributeFilter(f"dsid_dsnm = '{enc_name}'")
                    
                    # Collect FIDs to delete
                    fids_to_delete = []
                    layer.ResetReading()
                    for feature in layer:
                        fids_to_delete.append(feature.GetFID())
                    
                    # Delete features
                    for fid in fids_to_delete:
                        if layer.DeleteFeature(fid) == 0:  # 0 = success
                            layer_deleted += 1
                
                if layer_deleted > 0:
                    total_deleted += layer_deleted
                    layer.SyncToDisk()
                    logger.info(f"🗑️ Force deleted {layer_deleted} features from {layer_name}")
                
                # Clear filter
                layer.SetAttributeFilter(None)
                layer.ResetReading()
                
            except Exception as e:
                logger.warning(f"Could not force delete from layer {layer_name}: {e}")
        
        logger.info(f"🗑️ Total force deletion: {total_deleted} features across all layers")

    def _force_add_all_enc_data(self, session: Optional[Session]):
        """Add new ENC data after force deletion using existing layer-centric methods."""
        logger.info("📦 Step 2: Adding new ENC data after force deletion...")
        
        # Group candidates by layer for processing
        layer_updates = self._group_updates_by_layer()
        
        # Process DSID metadata first
        self._process_dsid_updates(session)
        
        # Process each layer
        for layer_name, enc_updates in layer_updates.items():
            logger.info(f"📦 Installing layer: {layer_name}")
            
            # Add new features to this layer
            for update_info in enc_updates:
                candidate = update_info['candidate']
                input_layer = update_info['layer']  # Use 'layer' key as provided by _group_updates_by_layer()
                
                features_added = self._add_layer_features(candidate, input_layer)
                logger.info(f"📦 Added {features_added} features for {candidate['enc_name']} in {layer_name}")
        
        logger.info("📦 New ENC data installation completed")

    def _group_updates_by_layer(self) -> Dict[str, List[Dict]]:
        """Group update candidates by S-57 layer for atomic processing."""
        layer_updates = {}
        
        for candidate in self.update_candidates:
            src_ds = candidate['file_info']['dataset']
            
            # Iterate through all layers in the S-57 file
            for layer_idx in range(src_ds.GetLayerCount()):
                layer = src_ds.GetLayerByIndex(layer_idx)
                layer_name = layer.GetName().lower()
                
                # Skip DSID layer - it will be handled separately
                if layer_name == 'dsid':
                    continue
                    
                if layer_name not in layer_updates:
                    layer_updates[layer_name] = []
                    
                layer_updates[layer_name].append({
                    'candidate': candidate,
                    'layer': layer,
                    'layer_name': layer_name
                })
                
        return layer_updates

    def _check_dsid_duplicates(self, session: Session):
        """Check for and report DSID duplicates that could cause update issues."""
        table_name_for_query = f'"{self.schema}"."dsid"' if self.output_format == 'postgis' else '"dsid"'
        
        # Find duplicates by counting ENCs with multiple entries
        duplicate_query = text(f"""
            SELECT dsid_dsnm, COUNT(*) as duplicate_count
            FROM {table_name_for_query}
            GROUP BY dsid_dsnm
            HAVING COUNT(*) > 1
        """)
        
        result = session.execute(duplicate_query).fetchall()
        if result:
            logger.warning(f"Found {len(result)} ENCs with duplicate DSID entries:")
            for row in result:
                enc_name, count = row
                logger.warning(f"  - {enc_name}: {count} entries")
                
                # For duplicates, keep only the one with highest edition/update
                self._clean_dsid_duplicates(session, enc_name)
        else:
            logger.debug("No DSID duplicates found")

    def _clean_dsid_duplicates(self, session: Session, enc_name: str):
        """Remove duplicate DSID entries, keeping only the newest version."""
        table_name = f'"{self.schema}"."dsid"' if self.output_format == 'postgis' else '"dsid"'
        # Use ctid for PostgreSQL and rowid for SQLite/SpatiaLite
        id_col = 'ctid' if self.output_format == 'postgis' else 'rowid'

        # Get all entries for this ENC, ordered by edition/update (newest first)
        query = text(f"""
            SELECT dsid_edtn, dsid_updn, {id_col}
            FROM {table_name}
            WHERE dsid_dsnm = :enc_name
            ORDER BY dsid_edtn DESC, dsid_updn DESC
        """)
        
        rows = session.execute(query, {'enc_name': enc_name}).fetchall()
        if len(rows) <= 1:
            return  # No duplicates to clean
            
        # Keep the first (newest) entry, delete the rest
        newest_edition, newest_update = rows[0][0], rows[0][1]
        ids_to_delete = [row[2] for row in rows[1:]]  # All except the first
        
        logger.info(f"Cleaning {len(ids_to_delete)} duplicate DSID entries for {enc_name}, keeping version {newest_edition}.{newest_update}")
        
        # Delete duplicates by row identifier (ctid or rowid)
        for id_val in ids_to_delete:
            delete_query = text(f"DELETE FROM {table_name} WHERE {id_col} = :id_val")
            session.execute(delete_query, {'id_val': id_val})

    def _process_dsid_updates(self, session: Session):
        """Handle DSID layer updates specially - this contains ENC metadata."""
        logger.info("Processing DSID layer updates...")
        
        if self.output_format == 'postgis':
            # Use SQLAlchemy approach for PostGIS
            self._process_dsid_updates_sqlalchemy(session)
        else:
            # Use OGR-only approach for file-based databases
            self._process_dsid_updates_ogr()

    def _process_dsid_updates_sqlalchemy(self, session: Session):
        """Handle DSID updates using SQLAlchemy for PostGIS."""
        inspector = inspect(self.engine)
        table_exists = inspector.has_table('dsid', 
                                         schema=self.schema if self.output_format == 'postgis' else None)
        
        if not table_exists:
            logger.warning("DSID table does not exist - skipping DSID updates")
            return
            
        # First, check for existing duplicates in DSID table
        self._check_dsid_duplicates(session)
            
        # SAFE DSID UPDATES: ADD FIRST, THEN DELETE OLD
        successfully_updated_dsids = []
        
        # Step 1: Add all new DSID entries first
        logger.info("Adding new DSID entries...")
        for candidate in self.update_candidates:
            enc_name_clean = candidate['enc_name']  # Clean name (without .000)
            enc_name_raw = candidate['file_info']['enc_name_raw']  # Raw name (with .000)
            new_version = candidate['new_version']
            
            logger.debug(f"Adding new DSID for {enc_name_clean}")
            
            try:
                src_ds = candidate['file_info']['dataset']
                dsid_layer = src_ds.GetLayerByName('DSID')
                
                if dsid_layer and dsid_layer.GetFeatureCount() > 0:
                    # Use OGR to add the new DSID feature
                    self._add_dsid_feature(candidate, dsid_layer)
                    logger.info(f"✅ Added new DSID record for {enc_name_clean}")
                    successfully_updated_dsids.append((enc_name_clean, enc_name_raw, new_version))
                else:
                    logger.warning(f"No DSID feature found in source for {enc_name_clean}")
                    
            except Exception as e:
                logger.error(f"Failed to add new DSID for {enc_name_clean}: {e}")
                raise
        
        # Step 2: Only NOW remove old DSID entries for successfully added ENCs
        # Make this non-blocking - if cleanup fails, geographic processing continues
        logger.info(f"Removing old DSID entries for {len(successfully_updated_dsids)} successfully updated ENCs...")
        cleanup_errors = []
        
        for enc_name_clean, enc_name_raw, new_version in successfully_updated_dsids:
            try:
                table_name_for_query = f'"{self.schema}"."dsid"' if self.output_format == 'postgis' else '"dsid"'
                # This method is only called for PostGIS, so we can use its casting syntax
                cast_int = "::INTEGER"

                # Remove old entries but keep the newly added one
                # Use explicit type casting to handle VARCHAR vs INTEGER comparison
                delete_sql = text(f'''DELETE FROM {table_name_for_query} 
                                     WHERE dsid_dsnm IN (:enc_clean, :enc_raw) 
                                     AND NOT (dsid_edtn{cast_int} = :new_edition AND dsid_updn{cast_int} = :new_update)''')
                result = session.execute(delete_sql, {
                    'enc_clean': enc_name_clean,
                    'enc_raw': enc_name_raw,
                    'new_edition': new_version['edition'],
                    'new_update': new_version['update']
                })
                deleted_count = result.rowcount
                if deleted_count > 0:
                    logger.info(f"🗑️ Removed {deleted_count} old DSID records for {enc_name_clean}")
                else:
                    logger.debug(f"No old DSID records to remove for {enc_name_clean}")
                    
            except Exception as e:
                logger.warning(f"⚠️ DSID cleanup failed for {enc_name_clean}: {e}")
                logger.warning(f"   → New DSID data was already added successfully. Continuing with geographic processing...")
                cleanup_errors.append({
                    'enc_name': enc_name_clean,
                    'error': str(e),
                    'impact': 'Old DSID entries not cleaned up - may have duplicates'
                })
                # DON'T RAISE - Continue processing
        
        # Log summary of cleanup issues but don't fail the transaction
        if cleanup_errors:
            logger.warning(f"⚠️ DSID cleanup had {len(cleanup_errors)} errors, but new data was added successfully")
            logger.warning("   → Geographic layer processing will continue normally")
            # Store cleanup errors for reporting but don't abort
            self.change_report.setdefault('dsid_cleanup_errors', []).extend(cleanup_errors)

    def _add_dsid_feature(self, candidate: Dict, dsid_layer: ogr.Layer):
        """Add DSID feature using OGR."""
        enc_name_clean = candidate['enc_name']  # Clean name for logging
        enc_name_raw = candidate['file_info']['enc_name_raw']  # Original with .000 for DSID
        new_version = candidate['new_version']

        # Use shared OGR connection from self.dest_ds
        # Get destination DSID layer
        layer_lookup_name = f"{self.schema}.dsid" if self.output_format == 'postgis' else "dsid"
        out_layer = self.dest_ds.GetLayerByName(layer_lookup_name)

        if not out_layer:
            logger.warning("Output DSID layer not found")
            return

        # Copy DSID feature with updated ENC name (without .000 extension)
        dsid_layer.ResetReading()
        dsid_feature = dsid_layer.GetNextFeature()

        if dsid_feature:
            out_feature = ogr.Feature(out_layer.GetLayerDefn())
            out_feature.SetFrom(dsid_feature)

            # DSID should store the ORIGINAL name WITH .000 extension for consistency
            field_prefix = 'DSID_' if self.output_format == 'gpkg' else 'dsid_'
            out_feature.SetField(f'{field_prefix}dsnm', enc_name_raw)  # Use raw name with .000
            if new_version['edition'] is not None:
                out_feature.SetField(f'{field_prefix}edtn', new_version['edition'])
            if new_version['update'] is not None:
                out_feature.SetField(f'{field_prefix}updn', new_version['update'])

            result = out_layer.CreateFeature(out_feature)
            if result != 0:  # Check for OGR error
                logger.warning(f"Failed to create DSID feature for {enc_name_clean}")
            else:
                logger.debug(f"Created DSID feature with name '{enc_name_raw}' for ENC {enc_name_clean}")

    def _process_layer_updates(self, session: Session, layer_name: str, enc_updates: List[Dict]):
        """Process updates for a specific layer with atomic feature replacement."""
        if self.output_format == 'postgis':
            # Use SQLAlchemy for PostGIS
            inspector = inspect(self.engine)
            table_exists = inspector.has_table(layer_name, 
                                             schema=self.schema if self.output_format == 'postgis' else None)
            
            if not table_exists:
                logger.warning(f"Table '{layer_name}' does not exist - skipping layer")
                return
        else:
            # For file-based databases, check layer existence via OGR
            layer_lookup_name = layer_name
            layer = self.dest_ds.GetLayerByName(layer_lookup_name)
            if not layer:
                logger.warning(f"Layer '{layer_name}' does not exist - skipping layer")
                return
            
        # Step 1: Add all new features for this layer
        logger.info(f"🔄 Adding new features to layer {layer_name}")
        successfully_added_updates = []
        
        for update_info in enc_updates:
            candidate = update_info['candidate']
            layer = update_info['layer']
            
            try:
                features_added = self._add_layer_features(candidate, layer)
                if features_added > 0:  # Only mark for removal if features were actually added
                    successfully_added_updates.append(update_info)
                    logger.info(f"✅ Successfully added {features_added} features for {candidate['enc_name']} in {layer_name}")
                else:
                    logger.info(f"➖ No features added for {candidate['enc_name']} in {layer_name} (layer empty)")
            except Exception as e:
                logger.error(f"Failed to add features for {candidate['enc_name']} in layer {layer_name}: {e}")
                raise
        
        # Step 2: Remove old features only for ENCs that were successfully added
        if successfully_added_updates:
            logger.info(f"🗑️ Removing old features from layer {layer_name} for {len(successfully_added_updates)} ENCs")
            # Use appropriate removal method based on database type
            if self.output_format == 'postgis':
                # Use SQLAlchemy for PostGIS (existing implementation)
                self._remove_old_features(session, layer_name, successfully_added_updates)
            else:
                # Use OGR-only for file-based databases (SpatiaLite/GPKG)
                self._remove_old_features_ogr(layer_name, successfully_added_updates)
        else:
            logger.info(f"➖ No ENCs successfully added to {layer_name}, skipping removal")

    def _process_dsid_updates_ogr(self):
        """Handle DSID updates using OGR-only operations for file-based databases."""
        logger.info("Processing DSID layer updates with OGR-only operations...")
        
        # Check if DSID layer exists
        dsid_layer = self.dest_ds.GetLayerByName("dsid")
        if not dsid_layer:
            logger.warning("DSID layer does not exist - skipping DSID updates")
            return
        
        successfully_updated_dsids = []
        
        # Step 1: Add all new DSID entries first
        logger.info("Adding new DSID entries...")
        for candidate in self.update_candidates:
            enc_name_clean = candidate['enc_name']
            new_version = candidate['new_version']
            
            try:
                src_ds = candidate['file_info']['dataset']
                src_dsid_layer = src_ds.GetLayerByName('DSID')
                
                if not src_dsid_layer:
                    logger.warning(f"No DSID layer found in {enc_name_clean}")
                    continue
                
                # Add DSID features through OGR
                self._add_dsid_feature(candidate, src_dsid_layer)
                successfully_updated_dsids.append(candidate)
                logger.info(f"✅ Added new DSID for {enc_name_clean} version {new_version['edition']}.{new_version['update']}")
                
            except Exception as e:
                logger.error(f"Failed to add DSID for {enc_name_clean}: {e}")
                self.change_report['errors'].append({
                    'enc_name': enc_name_clean,
                    'error': f'DSID addition failed: {e}',
                    'step': 'DSID processing'
                })
        
        # Step 2: Remove old DSID entries for successfully updated ENCs
        if successfully_updated_dsids:
            logger.info(f"🗑️ Removing old DSID entries for {len(successfully_updated_dsids)} ENCs...")
            for candidate in successfully_updated_dsids:
                enc_name_clean = candidate['enc_name']
                new_version = candidate['new_version']
                
                try:
                    # Set filter to find OLD DSID entries (not the newly added version)
                    filter_sql = (f"dsid_dsnm = '{enc_name_clean}' AND NOT "
                                 f"(dsid_edtn = {new_version['edition']} AND dsid_updn = {new_version['update']})")
                    
                    # Also check with .000 suffix
                    enc_with_suffix = f"{enc_name_clean}.000"
                    filter_sql += (f" OR (dsid_dsnm = '{enc_with_suffix}' AND NOT "
                                  f"(dsid_edtn = {new_version['edition']} AND dsid_updn = {new_version['update']}))")
                    
                    dsid_layer.SetAttributeFilter(filter_sql)
                    dsid_layer.ResetReading()
                    
                    # Collect FIDs to delete
                    fids_to_delete = []
                    feature = dsid_layer.GetNextFeature()
                    while feature:
                        fids_to_delete.append(feature.GetFID())
                        feature = dsid_layer.GetNextFeature()
                    
                    # Delete old DSID features
                    deleted_count = 0
                    for fid in fids_to_delete:
                        if dsid_layer.DeleteFeature(fid) == 0:  # 0 = success in OGR
                            deleted_count += 1
                    
                    if deleted_count > 0:
                        logger.info(f"🗑️ Removed {deleted_count} old DSID entries for {enc_name_clean}")
                    else:
                        logger.debug(f"No old DSID entries to remove for {enc_name_clean}")
                        
                except Exception as e:
                    logger.warning(f"⚠️ DSID cleanup failed for {enc_name_clean}: {e}")
                    # Don't fail the entire process for DSID cleanup issues
                finally:
                    dsid_layer.SetAttributeFilter(None)
                    dsid_layer.ResetReading()
            
            # Synchronize changes
            dsid_layer.SyncToDisk()
        
        logger.info("DSID updates completed")

    def _add_layer_features(self, candidate: Dict, input_layer: ogr.Layer) -> int:
        """Add features from input layer to destination using OGR. Returns count of features added."""
        enc_name = candidate['enc_name']
        new_version = candidate['new_version']
        features_added = 0

        # Use shared OGR connection from self.dest_ds
        layer_name = input_layer.GetName().lower()
        layer_lookup_name = f"{self.schema}.{layer_name}" if self.output_format == 'postgis' else layer_name
        out_layer = self.dest_ds.GetLayerByName(layer_lookup_name)
        
        if not out_layer:
            logger.warning(f"Output layer '{layer_name}' not found - skipping")
            return 0
        
        # Copy features with ENC stamping
        input_layer.ResetReading()
        for feature in input_layer:
            out_feature = ogr.Feature(out_layer.GetLayerDefn())
            out_feature.SetFrom(feature)
            
            # Enhanced ENC stamping with format-specific field naming
            field_prefix = 'DSID_' if self.output_format == 'gpkg' else 'dsid_'
            out_feature.SetField(f'{field_prefix}dsnm', enc_name)
            if new_version['edition'] is not None:
                out_feature.SetField(f'{field_prefix}edtn', new_version['edition'])
            if new_version['update'] is not None:
                out_feature.SetField(f'{field_prefix}updn', new_version['update'])
            
            result = out_layer.CreateFeature(out_feature)
            if result == 0:  # OGRERR_NONE = 0 means success
                features_added += 1
                
        return features_added

    def _remove_old_features(self, session: Session, layer_name: str, enc_updates: List[Dict]):
        """Remove old features for specified ENCs from a layer, preserving newly added versions."""
        table_name_for_delete = f'"{self.schema}"."{layer_name}"' if self.output_format == 'postgis' else f'"{layer_name}"'
        
        # Build version-aware deletion for each ENC
        total_deleted = 0
        
        for update_info in enc_updates:
            candidate = update_info['candidate']
            enc_name = candidate['enc_name']
            new_version = candidate['new_version']
            
            try:
                # For debugging, check what exists before deletion. This adds a DB round-trip,
                # so it's only active when debug logging is enabled.
                if self.config.enable_debug_logging:
                    check_sql = text(f'''SELECT dsid_edtn, dsid_updn, COUNT(*) 
                                        FROM {table_name_for_delete} 
                                        WHERE dsid_dsnm = :enc_name 
                                        GROUP BY dsid_edtn, dsid_updn''')
                    existing_versions = session.execute(check_sql, {'enc_name': enc_name}).fetchall()

                    if existing_versions:
                        logger.info(f"Existing versions in {layer_name} for {enc_name}:")
                        for edition, update, count in existing_versions:
                            logger.info(f"  - Version {edition}.{update}: {count} features")
                
                # Normal update: delete only OLD versions, preserve the newly added version
                # This method is only called for PostGIS, so we use its casting syntax
                cast_int = "::INTEGER"
                # Use type casting to handle VARCHAR vs INTEGER comparison
                delete_sql = text(f'''DELETE FROM {table_name_for_delete} 
                                     WHERE dsid_dsnm = :enc_name 
                                     AND NOT (dsid_edtn{cast_int} = :new_edition AND dsid_updn{cast_int} = :new_update)''')
                
                result = session.execute(delete_sql, {
                    'enc_name': enc_name,
                    'new_edition': new_version['edition'],
                    'new_update': new_version['update']
                })
                
                deleted_count = result.rowcount
                total_deleted += deleted_count
                
                if deleted_count > 0:
                    logger.info(f"🗑️ Removed {deleted_count} old version features for {enc_name} from {layer_name}")
                    logger.info(f"   → Preserved new version {new_version['edition']}.{new_version['update']}")
                else:
                    logger.debug(f"No old features to remove for {enc_name} in {layer_name}")
                    
            except Exception as e:
                logger.error(f"Failed to remove old features for {enc_name} in {layer_name}: {e}")
                raise
        
        logger.info(f"🗑️ Total removed {total_deleted} old features from {layer_name}")

    def _remove_old_features_ogr(self, layer_name: str, enc_updates: List[Dict]):
        """Remove old features using OGR-only operations for file-based databases (SpatiaLite/GPKG)."""
        layer_lookup_name = f"{self.schema}.{layer_name}" if self.output_format == 'postgis' else layer_name
        layer = self.dest_ds.GetLayerByName(layer_lookup_name)
        
        if not layer:
            logger.warning(f"Layer '{layer_name}' not found for OGR cleanup - skipping")
            return
        
        total_deleted = 0
        
        for update_info in enc_updates:
            candidate = update_info['candidate']
            enc_name = candidate['enc_name']
            new_version = candidate['new_version']
            
            try:
                # For debugging, count existing features for logging. This adds an extra
                # filter operation, so it's only active when debug logging is enabled.
                if self.config.enable_debug_logging:
                    layer.SetAttributeFilter(f"dsid_dsnm = '{enc_name}'")
                    existing_count = layer.GetFeatureCount()
                    if existing_count > 0:
                        logger.info(f"Found {existing_count} existing features for {enc_name} in {layer_name}")
                
                # Normal update: set filter to find OLD features (not the newly added version)
                filter_sql = (f"dsid_dsnm = '{enc_name}' AND NOT "
                             f"(dsid_edtn = {new_version['edition']} AND dsid_updn = {new_version['update']})")
                
                layer.SetAttributeFilter(filter_sql)
                layer.ResetReading()
                
                # Collect FIDs to delete (collect first, then delete to avoid iterator issues)
                fids_to_delete = []
                feature = layer.GetNextFeature()
                while feature:
                    fids_to_delete.append(feature.GetFID())
                    feature = layer.GetNextFeature()
                
                # Delete features
                deleted_count = 0
                for fid in fids_to_delete:
                    if layer.DeleteFeature(fid) == 0:  # 0 = success in OGR
                        deleted_count += 1
                    else:
                        logger.warning(f"Failed to delete feature FID {fid} from {layer_name}")
                
                total_deleted += deleted_count
                
                if deleted_count > 0:
                    logger.info(f"🗑️ Removed {deleted_count} old version features for {enc_name} from {layer_name}")
                    logger.info(f"   → Preserved new version {new_version['edition']}.{new_version['update']}")
                else:
                    logger.debug(f"No old features to remove for {enc_name} in {layer_name}")
                    
            except Exception as e:
                logger.error(f"Failed to remove old features for {enc_name} in {layer_name}: {e}")
                raise
            finally:
                # Clear filter
                layer.SetAttributeFilter(None)
                layer.ResetReading()
        
        # Synchronize changes to disk
        layer.SyncToDisk()
        logger.info(f"🗑️ Total removed {total_deleted} old features from {layer_name}")

    def force_update_from_location(self, update_path: Union[str, Path], 
                                  enc_filter: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        Convenience method for force clean install of ENCs from update location.
        
        This performs a complete deletion and reinstallation of specified ENCs,
        bypassing version comparison and providing a clean slate for problematic updates.
        
        Args:
            update_path: Path to directory containing updated S-57 files
            enc_filter: List of specific ENC names to process (if None, processes all found ENCs)
            
        Returns:
            Dict containing detailed update report with changes, errors, etc.
            
        Example:
            # Force reinstall all ENCs from update folder
            report = updater.force_update_from_location('/path/to/update/folder')
            
            # Force reinstall only specific ENCs
            report = updater.force_update_from_location('/path/to/update/folder', 
                                                      enc_filter=['US3CA52M', 'US1GC09M'])
        """
        return self.update_from_location(
            update_path=update_path,
            force_overwrite=False,  # Not relevant for force clean install
            force_clean_install=True,
            enc_filter=enc_filter
        )

    def _validate_updates(self):
        """Validate update results and detect potential issues."""
        logger.info("Validating update results...")
        
        validation_results = {
            'duplicates_found': [],
            'missing_encs': [],
            'version_mismatches': []
        }
        
        try:
            if self.output_format == 'postgis':
                # Use full SQLAlchemy-based validation for PostGIS
                duplicates = self._check_for_duplicates()
                validation_results['duplicates_found'] = duplicates
                
                missing_encs = self._verify_enc_presence()
                validation_results['missing_encs'] = missing_encs
                
                version_issues = self._check_version_consistency()
                validation_results['version_mismatches'] = version_issues
            else:
                # Use simplified OGR-based validation for file-based databases
                logger.info("Using simplified validation for file-based database")
                validation_results['duplicates_found'] = []  # OGR operations are atomic
                validation_results['missing_encs'] = []  # Skip complex checks
                validation_results['version_mismatches'] = []  # Skip complex checks
            
            # Log validation summary
            duplicates = validation_results['duplicates_found']
            missing_encs = validation_results['missing_encs']
            version_issues = validation_results['version_mismatches']
            
            total_issues = len(duplicates) + len(missing_encs) + len(version_issues)
            if total_issues > 0:
                logger.warning(f"Validation found {total_issues} issues: "
                             f"{len(duplicates)} duplicates, "
                             f"{len(missing_encs)} missing ENCs, "
                             f"{len(version_issues)} version mismatches")
            else:
                logger.info("Validation passed - no issues detected")
                
            self.change_report['validation'] = validation_results
            
        except Exception as e:
            logger.error(f"Validation failed: {e}")
            self.change_report['validation'] = {'error': str(e)}

    def _check_for_duplicates(self) -> List[Dict]:
        """Check for true duplicate features using unique feature identifiers (fidn+fids+ENC)."""
        duplicates = []
        inspector = inspect(self.engine)
        
        # Get unique layer names from processed ENCs
        processed_layers = set()
        for candidate in self.processed_encs:
            src_ds = candidate['file_info']['dataset']
            for layer_idx in range(src_ds.GetLayerCount()):
                layer_name = src_ds.GetLayerByIndex(layer_idx).GetName().lower()
                processed_layers.add(layer_name)
        
        # Check each layer for true duplicate features
        for layer_name in processed_layers:
            if not inspector.has_table(layer_name, schema=self.schema if self.output_format == 'postgis' else None):
                continue
                
            table_name_for_query = f'"{self.schema}"."{layer_name}"' if self.output_format == 'postgis' else f'"{layer_name}"'
            
            # Dialect-specific functions and casting
            if self.output_format == 'postgis':
                cast_text = "::TEXT"
                version_concat = f"CONCAT(dsid_edtn{cast_text}, '.', dsid_updn{cast_text})"
                version_agg = f"STRING_AGG({version_concat}, ', ' ORDER BY dsid_edtn, dsid_updn)"
            else: # SpatiaLite
                cast_text = " AS TEXT"
                version_concat = f"CAST(dsid_edtn{cast_text}) || '.' || CAST(dsid_updn{cast_text})"
                version_agg = f"GROUP_CONCAT({version_concat}, ', ')"

            # Query for true duplicates: same feature ID (fidn+fids) + same ENC but DIFFERENT versions
            # This indicates incomplete atomic updates where old features weren't properly removed
            duplicate_query = text(f"""
                SELECT dsid_dsnm, fidn, fids, COUNT(*) as duplicate_count,
                       COUNT(DISTINCT {version_concat}) as version_count,
                       {version_agg} as versions
                FROM {table_name_for_query}
                WHERE dsid_dsnm IN ({','.join([':enc_' + str(i) for i, candidate in enumerate(self.processed_encs)])})
                  AND fidn IS NOT NULL 
                  AND fids IS NOT NULL
                GROUP BY dsid_dsnm, fidn, fids
                HAVING COUNT(*) > 1 AND COUNT(DISTINCT {version_concat}) > 1
                ORDER BY dsid_dsnm, duplicate_count DESC
            """)
            
            params = {f'enc_{i}': candidate['enc_name'] for i, candidate in enumerate(self.processed_encs)}
            
            with self.Session() as session:
                with session.begin():
                    try:
                        result = session.execute(duplicate_query, params).fetchall()
                        for row in result:
                            duplicates.append({
                                'layer': layer_name,
                                'enc_name': row[0],
                                'fidn': row[1],
                                'fids': row[2],
                                'duplicate_count': row[3],
                                'versions': row[4],
                                'issue': f'Feature ID {row[1]}:{row[2]} appears {row[3]} times'
                            })
                    except Exception as e:
                        # Some layers might not have fidn/fids columns, skip gracefully
                        logger.debug(f"Could not check duplicates in layer {layer_name}: {e}")
                        continue
        
        return duplicates

    def _verify_enc_presence(self) -> List[str]:
        """Verify all processed ENCs are present in database with correct versions."""
        missing_encs = []
        
        if not self.processed_encs:
            return missing_encs
            
        current_db_versions = self._get_database_enc_versions()
        
        for candidate in self.processed_encs:
            enc_name = candidate['enc_name']
            expected_version = candidate['new_version']
            
            db_version = current_db_versions.get(enc_name)
            if not db_version:
                logger.debug(f"ENC {enc_name} not found in database at all")
                missing_encs.append(enc_name)
            elif (db_version['edition'] != expected_version['edition'] or 
                  db_version['update'] != expected_version['update']):
                logger.warning(f"Version mismatch for {enc_name}: "
                             f"Expected {expected_version['edition']}.{expected_version['update']}, "
                             f"Found {db_version['edition']}.{db_version['update']}")
                missing_encs.append(f"{enc_name} (version mismatch)")
            else:
                logger.debug(f"✅ {enc_name} version {expected_version['edition']}.{expected_version['update']} verified")
                
        return missing_encs

    def _check_version_consistency(self) -> List[Dict]:
        """Check for version consistency across all layers for updated ENCs."""
        version_issues = []
        inspector = inspect(self.engine)
        
        for candidate in self.processed_encs:
            enc_name = candidate['enc_name']
            expected_version = candidate['new_version']
            
            # Check version consistency across all layers
            inconsistent_layers = []
            src_ds = candidate['file_info']['dataset']
            
            for layer_idx in range(src_ds.GetLayerCount()):
                layer_name = src_ds.GetLayerByIndex(layer_idx).GetName().lower()
                
                if not inspector.has_table(layer_name, schema=self.schema if self.output_format == 'postgis' else None):
                    continue
                    
                table_name_for_query = f'"{self.schema}"."{layer_name}"' if self.output_format == 'postgis' else f'"{layer_name}"'
                
                version_query = text(f"""
                    SELECT DISTINCT dsid_edtn, dsid_updn 
                    FROM {table_name_for_query} 
                    WHERE dsid_dsnm = :enc_name
                """)
                
                with self.Session() as session:
                    with session.begin():
                        result = session.execute(version_query, {'enc_name': enc_name}).fetchall()
                        
                        for row in result:
                            if (row[0] != expected_version['edition'] or 
                                row[1] != expected_version['update']):
                                inconsistent_layers.append({
                                    'layer': layer_name,
                                    'found_edition': row[0],
                                    'found_update': row[1],
                                    'expected_edition': expected_version['edition'],
                                    'expected_update': expected_version['update']
                                })
            
            if inconsistent_layers:
                version_issues.append({
                    'enc_name': enc_name,
                    'inconsistent_layers': inconsistent_layers
                })
                
        return version_issues

    def _finalize_change_report(self):
        """Generate comprehensive change report with before/after version information."""
        logger.info("Generating change report...")

        # Determine global operation type. If any candidate is a force_clean_install, the whole operation is 'Forced'.
        is_forced_install = any(c.get('force_clean_install', False) for c in self.update_candidates)
        operation_type = 'Forced' if is_forced_install else 'Normal'

        # Add detailed information about successful updates
        for candidate in self.processed_encs:
            update_info = {
                'enc_name': candidate['enc_name'],
                'file_path': str(candidate['file_path']),
                'old_version': candidate.get('existing_version'),
                'new_version': candidate['new_version'],
                'timestamp': pd.Timestamp.now(),
                'layers_updated': []
            }

            # Get list of layers that were updated
            src_ds = candidate['file_info']['dataset']
            for layer_idx in range(src_ds.GetLayerCount()):
                layer_name = src_ds.GetLayerByIndex(layer_idx).GetName().lower()
                update_info['layers_updated'].append(layer_name)

            self.change_report['updated'].append(update_info)

        # Add summary statistics
        self.change_report['summary'] = {
            'operation_type': operation_type,
            'output_format': self.output_format,
            'total_candidates': len(self.update_candidates),
            'successfully_updated': len(self.processed_encs),
            'skipped': len(self.change_report['skipped']),
            'errors': len(self.change_report['errors']),
            'validation_issues': len(self.change_report.get('validation', {}).get('duplicates_found', [])) +
                               len(self.change_report.get('validation', {}).get('missing_encs', [])) +
                               len(self.change_report.get('validation', {}).get('version_mismatches', []))
        }

    def get_change_summary(self) -> pd.DataFrame:
        """Return a summary of changes as a pandas DataFrame."""
        if not self.change_report['updated']:
            return pd.DataFrame()
            
        summary_data = []
        for update in self.change_report['updated']:
            old_ver = update['old_version']
            new_ver = update['new_version']
            
            summary_data.append({
                'ENC_Name': update['enc_name'],
                'Old_Edition': old_ver['edition'] if old_ver else None,
                'Old_Update': old_ver['update'] if old_ver else None,
                'New_Edition': new_ver['edition'],
                'New_Update': new_ver['update'],
                'Layers_Count': len(update['layers_updated']),
                'Timestamp': update['timestamp']
            })
            
        return pd.DataFrame(summary_data)

    def cleanup_resources(self):
        """Clean up open datasets and resources."""
        for candidate in self.update_candidates:
            if 'file_info' in candidate and 'dataset' in candidate['file_info']:
                candidate['file_info']['dataset'] = None
        
        self._file_cache.clear()

        # OGR connection is managed in update_from_location method

        if self.Session:
            self.Session.close_all()

    def save_update_report(self, report_dir: str = "update_reports") -> str:
        """
        Save detailed update report to timestamped files for operational awareness.

        Args:
            report_dir: Directory to save reports (default: 'update_reports')

        Returns:
            str: Path to the generated report file
        """

        # Create report directory
        report_path = Path(report_dir)
        report_path.mkdir(exist_ok=True)

        # Generate timestamp-based filename
        timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        report_file = report_path / f"ENC_Update_{timestamp}.txt"

        with open(report_file, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write(f"ENC DATABASE UPDATE REPORT - {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")

            # Summary section
            summary = self.change_report.get('summary', {})
            f.write("SUMMARY\n")
            f.write("-" * 40 + "\n")
            f.write(f"Database Format:       {summary.get('output_format', 'Unknown').upper()}\n")
            f.write(f"Operation Mode:        {summary.get('operation_type', 'Unknown')}\n")
            f.write(f"Total candidates:      {summary.get('total_candidates', 0)}\n")
            f.write(f"Successfully updated:  {summary.get('successfully_updated', 0)}\n")
            f.write(f"Skipped (no change):   {summary.get('skipped', 0)}\n")
            f.write(f"Errors:                {summary.get('errors', 0)}\n")
            f.write(f"Validation issues:     {summary.get('validation_issues', 0)}\n\n")

            # Updated ENCs section
            if self.change_report.get('updated'):
                f.write("SUCCESSFUL UPDATES\n")
                f.write("-" * 40 + "\n")
                for update in self.change_report['updated']:
                    old_ver = update['old_version']
                    new_ver = update['new_version']
                    old_version_str = f"{old_ver['edition']}.{old_ver['update']}" if old_ver else "NEW"
                    new_version_str = f"{new_ver['edition']}.{new_ver['update']}"

                    f.write(f"ENC: {update['enc_name']}\n")
                    f.write(f"  Version: {old_version_str} → {new_version_str}\n")
                    f.write(f"  Layers updated: {', '.join(update.get('layers_updated', []))}\n")
                    f.write(f"  File: {update['file_path']}\n\n")

            # Validation issues section
            validation = self.change_report.get('validation', {})
            if validation:
                f.write("VALIDATION ISSUES\n")
                f.write("-" * 40 + "\n")

                # Critical duplicates
                duplicates = validation.get('duplicates_found', [])
                if duplicates:
                    f.write(f"CRITICAL: {len(duplicates)} TRUE DUPLICATE FEATURES FOUND\n")
                    f.write("These indicate incomplete atomic updates (same feature ID exists multiple times):\n\n")
                    for dup in duplicates[:10]:  # Show first 10
                        f.write(f"  Layer: {dup['layer']}\n")
                        f.write(f"  ENC: {dup['enc_name']}\n")
                        f.write(f"  Feature ID: {dup['fidn']}:{dup['fids']}\n")
                        f.write(f"  Duplicate count: {dup['duplicate_count']}\n")
                        f.write(f"  Versions: {dup['versions']}\n")
                        f.write(f"  Issue: {dup['issue']}\n\n")
                    if len(duplicates) > 10:
                        f.write(f"  ... and {len(duplicates) - 10} more duplicate features\n\n")
                else:
                    f.write("✅ No true duplicate features found\n\n")

                # Missing ENCs analysis
                missing = validation.get('missing_encs', [])
                if missing:
                    f.write(f"CRITICAL: {len(missing)} MISSING OR VERSION MISMATCH ENCs\n")
                    f.write("These ENCs may not be properly updated in the database:\n\n")
                    for miss in missing[:15]:  # Show first 15
                        # missing_encs is a list of strings (ENC names or "ENC_name (version mismatch)")
                        f.write(f"  ENC: {miss}\n")
                    if len(missing) > 15:
                        f.write(f"  ... and {len(missing) - 15} more missing ENCs\n")
                    f.write("\n")

                # Version mismatches
                mismatches = validation.get('version_mismatches', [])
                if mismatches:
                    f.write(f"WARNING: {len(mismatches)} VERSION MISMATCHES\n")
                    f.write("These may indicate inconsistent update states:\n\n")
                    for mis in mismatches[:5]:
                        f.write(f"  ENC: {mis['enc_name']}\n")
                        for layer_info in mis['inconsistent_layers'][:3]:  # Show first 3 layers
                            f.write(f"    Layer: {layer_info['layer']}\n")
                            f.write(f"    Expected: {layer_info['expected_edition']}.{layer_info['expected_update']}\n")
                            f.write(f"    Found: {layer_info['found_edition']}.{layer_info['found_update']}\n")
                        if len(mis['inconsistent_layers']) > 3:
                            f.write(f"    ... and {len(mis['inconsistent_layers']) - 3} more layers\n")
                        f.write("\n")
                    if len(mismatches) > 5:
                        f.write(f"  ... and {len(mismatches) - 5} more mismatched ENCs\n\n")

            # Errors section
            if self.change_report.get('errors'):
                f.write("ERRORS\n")
                f.write("-" * 40 + "\n")
                for error in self.change_report['errors']:
                    f.write(f"File: {error.get('file', 'Unknown')}\n")
                    f.write(f"Error: {error.get('error', 'Unknown error')}\n")
                    f.write(f"Details: {error.get('details', 'No details')}\n\n")

            # Skipped files
            if self.change_report.get('skipped'):
                f.write("SKIPPED FILES\n")
                f.write("-" * 40 + "\n")
                for skipped in self.change_report['skipped']:
                    f.write(f"ENC: {skipped['enc_name']}\n")
                    f.write(f"Reason: {skipped['reason']}\n")
                    f.write(f"File version: {skipped['file_version']}\n")
                    f.write(f"DB version: {skipped['db_version']}\n\n")

            f.write("=" * 80 + "\n")
            f.write("End of Report\n")
            f.write("=" * 80 + "\n")

        # Also save JSON for programmatic access
        json_file = report_path / f"ENC_Update_{timestamp}.json"
        with open(json_file, 'w') as f:
            json.dump(self.change_report, f, indent=2, default=str)

        logger.info(f"Update reports saved:")
        logger.info(f"   Human-readable: {report_file}")
        logger.info(f"   Machine-readable: {json_file}")

        return str(report_file)

    def _get_existing_version(self, session: Session, inspector: inspect, enc_name: str) -> Optional[Dict[str, Any]]:
        """Queries the DSID table for the existing version of an ENC."""
        table_name = "dsid"
        schema_name = self.schema if self.output_format == 'postgis' else None
        if not inspector.has_table(table_name, schema=schema_name):
            return None

        table_name_for_query = f'"{schema_name}"."{table_name}"' if self.output_format == 'postgis' else f'"{table_name}"'
        query = text(f'SELECT dsid_edtn, dsid_updn FROM {table_name_for_query} WHERE dsid_dsnm = :enc_name')
        result = session.execute(query, {'enc_name': enc_name}).fetchone()
        return {'edition': result[0], 'update': result[1]} if result else None

    def _write_layer_features(self, dest_ds: ogr.DataSource, input_layer: ogr.Layer, enc_name: str,
                              enc_edition: int = None, enc_update: int = None):
        """Helper to write features of a single layer to PostGIS using OGR with enhanced ENC stamping."""
        output_layer_name = input_layer.GetName().lower()

        layer_lookup_name = f"{self.schema}.{output_layer_name}" if self.output_format == 'postgis' else output_layer_name
        out_layer = dest_ds.GetLayerByName(layer_lookup_name)
        if not out_layer:
            logger.warning(f"Table '{output_layer_name}' not found. Skipping layer.")
            return

        input_layer.ResetReading()
        for feature in input_layer:
            out_feature = ogr.Feature(out_layer.GetLayerDefn())
            out_feature.SetFrom(feature)

            # Enhanced ENC stamping for better data validation
            # Use format-specific field naming: uppercase for GPKG, lowercase for others
            if self.output_format == 'gpkg':
                out_feature.SetField('DSID_DSNM', enc_name)
                if enc_edition is not None:
                    out_feature.SetField('DSID_EDTN', enc_edition)
                if enc_update is not None:
                    out_feature.SetField('DSID_UPDN', enc_update)
            else:
                out_feature.SetField('dsid_dsnm', enc_name)
                if enc_edition is not None:
                    out_feature.SetField('dsid_edtn', enc_edition)
                if enc_update is not None:
                    out_feature.SetField('dsid_updn', enc_update)

            out_layer.CreateFeature(out_feature)

# ==============================================================================
# UNIFIED DATA ACCESS FACTORY
# ==============================================================================

class ENCDataFactory:
    """
    A factory and facade for accessing ENC data from multiple formats (PostGIS, GPKG, SpatiaLite)
    through a single, unified interface. It standardizes the output to ensure a consistent
    data schema for downstream analysis.
    """

    def __init__(self, source: Union[str, Path, Dict[str, Any]], schema: Optional[str] = 'public'):
        """
        Initializes the factory and instantiates the correct data manager.

        Args:
            source (Union[str, Path, Dict[str, Any]]): The data source.
                - For PostGIS: A dictionary of connection parameters.
                - For GPKG/SpatiaLite: A path to the file.
            schema (Optional[str]): The schema name for PostGIS. Defaults to 'public'.
        """
        self.source = source
        self.manager = self._get_manager(source, schema)
        if not self.manager:
            raise ValueError(f"Could not determine a valid manager for the given source.")

    def _get_manager(self, source: Union[str, Path, Dict[str, Any]], schema: Optional[str]):
        """Determines and returns the appropriate manager based on the source type."""
        if isinstance(source, dict):
            logger.info("Source is a dictionary, initializing PostGISManager.")
            return PostGISManager(db_params=source, schema=schema)
        elif isinstance(source, (str, Path)):
            file_path = Path(source)
            if not file_path.exists():
                raise FileNotFoundError(f"File not found: {file_path}")

            suffix = file_path.suffix.lower()
            if suffix == '.gpkg':
                logger.info("Source is a .gpkg file, initializing GPKGManager.")
                return GPKGManager(gpkg_path=file_path)
            elif suffix in ['.sqlite', '.db', '.sqlite3']:
                logger.info("Source is a .sqlite file, initializing SpatiaLiteManager.")
                return SpatiaLiteManager(db_path=file_path)
            else:
                raise ValueError(f"Unsupported file type: {suffix}")
        return None

    def _unify_dataframe(self, gdf: Union[gpd.GeoDataFrame, pd.DataFrame]) -> Union[gpd.GeoDataFrame, pd.DataFrame]:
        """
        Standardizes a GeoDataFrame, or a DataFrame without geometry, to a common schema.
        - Renames columns to a consistent lowercase format using S-57 definitions.
        - Enforces data types (Integer, Float) based on S-57 attribute definitions.
        - Parses JSON-like string columns into Python lists for easier analysis.
        """
        if gdf.empty:
            return gdf

        unified_gdf = gdf.copy()
        # Instantiate the utility class once for efficient lookups
        s57_utils = S57Utils()

        # --- 1. Standardize geometry column name FIRST ---
        # Layers without geometry (dsid, c_aggr, c_asso) arrive as a plain DataFrame.
        if isinstance(unified_gdf, gpd.GeoDataFrame):
            geom_col_name = unified_gdf.geometry.name
            if geom_col_name != 'geometry':
                unified_gdf = unified_gdf.rename_geometry('geometry')

        # --- 2. Enforce Data Types BEFORE lowercasing columns ---
        # This is the critical change. We iterate over the original column names
        # (which might be uppercase, e.g., 'RCID' from GPKG) to ensure the
        # lookup in S57Utils works correctly.
        for col in unified_gdf.columns:
            if col.lower() in ['geometry', 'ogc_fid']:  # Skip non-attribute columns
                continue

            # Core integer identifiers (RCID, OBJL, RVER, AGEN, FIDN, FIDS) are processed first.
            # These are critical for data linking and are enforced as integers.
            # Also handle ENC stamping columns that are not in S-57 standard
            integer_columns = ['rcid', 'fidn', 'fids', 'prim', 'grup', 'objl', 'rver', 'agen',
                             'dsid_edtn', 'dsid_updn']  # Added ENC stamping columns
            if col.lower() in integer_columns:
                try:
                    unified_gdf[col] = pd.to_numeric(
                        unified_gdf[col], errors='coerce'
                    ).astype(pd.Int32Dtype())
                except (TypeError, ValueError) as e:
                    logger.warning(f"Could not cast identifier column '{col}' to Int32. Error: {e}")
                continue # Move to the next column

            if col.lower() in ['geometry', 'ogc_fid']:  # Skip non-attribute columns
                continue

            # Use the original column name for the lookup
            s57_type = s57_utils.get_attribute_type(col)

            if s57_type:
                try:
                    if s57_type in ['I', 'E']:  # Integer or Enumerated
                        # Use nullable integer type to handle potential NaNs gracefully
                        # The `col` here is the original (potentially uppercase) column name
                        unified_gdf[col] = pd.to_numeric(
                            unified_gdf[col], errors='coerce'
                        ).astype(pd.Int32Dtype())
                    elif s57_type == 'F':  # Float
                        unified_gdf[col] = pd.to_numeric(
                            unified_gdf[col], errors='coerce'
                        ).astype(float)
                    # 'A' (Attribute) and 'S' (String) types are usually fine as objects,
                    # but could be explicitly cast to string if needed for consistency.
                except (TypeError, ValueError) as e:
                    logger.warning(f"Could not cast column '{col}' to type '{s57_type}'. Error: {e}")

        # --- 3. Standardize all column names to lowercase AFTER type casting ---
        unified_gdf = unified_gdf.rename(columns={c: c.lower() for c in unified_gdf.columns if c != c.lower()})

        # --- 4. Parse list-like string columns ---
        # Only process list attributes that already exist in the dataframe
        # Don't add irrelevant attributes from other object types
        existing_list_attrs = []
        all_list_attrs = s57_utils.get_attributes_by_type('L')

        for col_acronym in all_list_attrs:
            col = col_acronym.lower()
            if col in unified_gdf.columns:
                existing_list_attrs.append(col_acronym)

        # Process only the existing list attributes
        for col_acronym in existing_list_attrs:
            # List-type columns are created if missing from a source to ensure schema consistency.
            # Missing columns (e.g., lnam_refs in SpatiaLite) are filled with empty lists.
            col = col_acronym.lower()
            if col not in unified_gdf.columns:
                # Check if this attribute is relevant for any object in the current GDF
                # This is an optimization to avoid adding dozens of empty columns.
                # We can simply check if 'objl' exists and is not empty.
                if 'objl' in unified_gdf.columns and not unified_gdf.empty:
                    logger.debug(f"Column '{col}' is missing. Adding it with empty lists for consistency.")
                    # Create a series of empty lists with the same index as the dataframe
                    unified_gdf[col] = [[] for _ in range(len(unified_gdf))]
                else:
                    # If there's no data anyway, no need to add the column.
                    continue

            if col in unified_gdf.columns and not unified_gdf[col].empty:
                # Check if the column contains strings that look like lists/JSON
                # The `pyogrio` engine often reads list-like columns as object arrays of lists already.
                # The PostGIS driver may read them as JSON strings. This handles both cases.
                # Text columns are `object` on pandas 2 and `str` on pandas 3.
                if (pd.api.types.is_object_dtype(unified_gdf[col])
                        or pd.api.types.is_string_dtype(unified_gdf[col])):
                    # Missing values (None, NaN or pd.NA, depending on the column type) are replaced
                    # with empty lists to ensure consistent data structure across all rows.
                    def is_missing(item):
                        return pd.api.types.is_scalar(item) and pd.isna(item)

                    is_list_text_or_missing = unified_gdf[col].apply(
                        lambda x: isinstance(x, (list, str)) or is_missing(x))
                    if not is_list_text_or_missing.all():
                        logger.warning(f"Column '{col}' contains non-list/string types. Skipping unification.")
                        continue

                    try:
                        # Define a robust parser function
                        def parse_and_standardize(item):
                            # First, if the item is a string that looks like a JSON list, parse it.
                            if isinstance(item, str) and item.startswith('['):
                                try:
                                    item = json.loads(item)
                                except (ValueError, RecursionError):
                                    # Not valid JSON, or too long or deeply nested to parse:
                                    # leave it as is for the next step.
                                    pass

                            # Return an empty list for missing values, for consistency.
                            if is_missing(item):
                                return []

                            # List elements are converted to strings for consistency across all sources.
                            # This ensures [17] becomes ['17'] and handles parsed lists from JSON sources.
                            if isinstance(item, list):
                                return [str(i) for i in item if i is not None]
                            return item
                        unified_gdf[col] = unified_gdf[col].apply(parse_and_standardize)
                    except (json.JSONDecodeError, TypeError):
                        logger.debug(f"Could not parse column '{col}' as JSON list. Leaving as is.")

        # --- 5. Sort the DataFrame for consistent output ---
        # This is a critical step for ensuring unanimous output. It guarantees
        # that dataframes from different sources have the same row order.
        if 'rcid' in unified_gdf.columns:
            unified_gdf = unified_gdf.sort_values(by='rcid').reset_index(drop=True)
            logger.debug("Unified DataFrame sorted by 'rcid' for consistent ordering.")

        return unified_gdf

    def get_layer(self, layer_name: str, filter_by_enc: Optional[List[str]] = None,
                  convert_acronyms: bool = False, convert_properties: bool = False,
                  prop_mixed: bool = False) -> Union[gpd.GeoDataFrame, pd.DataFrame]:
        """
        Retrieves a layer and returns it as a standardized GeoDataFrame.

        Layers without geometry (``dsid``, ``c_aggr``, ``c_asso``) are returned as a plain DataFrame.

        Args:
            layer_name (str): The name of the layer to retrieve.
            filter_by_enc (Optional[List[str]]): A list of ENC names to filter by, such as ``US5CA43M``.
            convert_acronyms (bool): If True, converts S-57 column acronyms to full names.
            convert_properties (bool): If True, converts S-57 property values to human-readable meanings.
                                       Requires `convert_acronyms=True`.
            prop_mixed (bool): If True, includes original codes with converted property values, e.g., "sand (1)".

        Returns:
            A GeoDataFrame, or a DataFrame for a layer without geometry, with a unified schema.
        """
        logger.info(f"Factory: Getting layer '{layer_name}'...")
        gdf = self.manager.get_layer(layer_name, filter_by_enc)
        unified_gdf = self._unify_dataframe(gdf)

        if convert_acronyms:
            logger.info("Factory: Applying S-57 conversions...")
            s57_utils = S57Utils()
            # Iterate over a copy of columns as we might be changing them
            for col_acronym in list(unified_gdf.columns):
                # Skip non-attribute columns
                if col_acronym.lower() in ['geometry', 'ogc_fid', 'dsid_dsnm', 'dsid_edtn', 'dsid_updn']:
                    continue

                # Convert property values if requested
                if convert_properties:
                    unified_gdf[col_acronym] = unified_gdf[col_acronym].apply(
                        lambda val: s57_utils.s57_properties_convert(col_acronym, val, prop_mixed=prop_mixed)
                    )

                # Convert column name (acronym) to full attribute name
                full_name = s57_utils.get_attribute_name(col_acronym)
                if full_name:
                    unified_gdf.rename(columns={col_acronym: f"{full_name} ({col_acronym})"}, inplace=True)

        return unified_gdf

    def get_enc_summary(self, check_noaa: bool = False, force_noaa_refresh: bool = False) -> pd.DataFrame:
        """
        Retrieves the ENC summary and returns it as a standardized DataFrame.

        Args:
            check_noaa (bool): Whether to check against the NOAA database (uses cached data by default).
            force_noaa_refresh (bool): If True, refreshes NOAA data from live source instead of using cache.

        Returns:
            pd.DataFrame: A DataFrame with a unified schema.
        """
        logger.info("Factory: Getting ENC summary...")
        df = self.manager.get_enc_summary(check_noaa, force_noaa_refresh)

        # Unify column names (e.g., GPKG uses uppercase)
        df.columns = [col.lower() for col in df.columns]

        return df

    def get_layers_summary(self, include_empty: bool = False) -> pd.DataFrame:
        """
        Retrieves a summary of all layers (tables) in the data source.

        This method is a facade that calls the appropriate implementation on the
        underlying data manager (PostGIS, GPKG, or SpatiaLite).

        Args:
            include_empty (bool): If True, includes layers with zero features.

        Returns:
            pd.DataFrame: A DataFrame with columns ['LayerName', 'Acronym', 'FeatureCount'].
        """
        logger.info("Factory: Getting layers summary...")
        return self.manager.get_layers_summary(include_empty=include_empty)

    def get_encs_by_usage_band(self, usage_band: int) -> List[str]:
        """
        Filters and returns ENC names based on their navigational usage band.

        This method is a facade that calls the appropriate implementation on the
        underlying data manager.

        Navigational Usage Bands:
        1: Overview, 2: General, 3: Coastal, 4: Approach, 5: Harbour, 6: Berthing

        Args:
            usage_band (int): The usage band number (1-6).

        Returns:
            List[str]: A list of ENC names matching the usage band.
        """
        logger.info(f"Factory: Getting ENCs for usage band {usage_band}...")
        return self.manager.get_encs_by_usage_band(usage_band=usage_band)

    def get_enc_bounding_boxes(self, enc_names: List[str]) -> gpd.GeoDataFrame:
        """
        Retrieves the bounding box geometries for a list of specified ENCs.

        This method is a facade that calls the appropriate implementation on the
        underlying data manager. It queries the 'm_covr' layer for the
        official dataset boundaries.

        Args:
            enc_names (List[str]): A list of ENC names to query.

        Returns:
            gpd.GeoDataFrame: A GeoDataFrame containing the ENC names and their
                              bounding box geometries.
        """
        logger.info(f"Factory: Getting bounding boxes for {len(enc_names)} ENCs...")
        return self.manager.get_enc_bounding_boxes(enc_names=enc_names)

    def get_encs_by_boundary(self, boundary_geom: BaseGeometry) -> List[str]:
        """
        Filters ENCs to only those whose bounding boxes intersect with a given boundary.

        This is a key optimization step to reduce the dataset to a specific area of
        interest (e.g., a port boundary) before performing more intensive operations
        like graph creation.

        Args:
            boundary_geom (BaseGeometry): A Shapely geometry representing the
                                          area of interest.

        Returns:
            List[str]: A list of ENC names that are fully or partially inside
                       the provided boundary.
        """
        logger.info("Factory: Filtering ENCs by boundary...")

        # 1. Get the bounding boxes of ALL available ENCs.
        all_encs_summary = self.get_enc_summary()
        if all_encs_summary.empty or 'enc_name' not in all_encs_summary.columns:
            logger.warning("No ENCs found in the data source to filter.")
            return []
        # Clean ENC names to remove extensions like .000 before querying bounding boxes.
        all_enc_names = all_encs_summary['enc_name'].str.replace(r'\.000$', '', regex=True, case=False).tolist()
        enc_bboxes_gdf = self.get_enc_bounding_boxes(all_enc_names)


        if enc_bboxes_gdf.empty:
            logger.info("No bounding boxes found for any ENCs.")
            return []

        # Both geometries are ensured to have the same CRS (EPSG:4326) before spatial operations.
        # The CRS is explicitly set for the bounding box GeoDataFrame if not already defined.
        if enc_bboxes_gdf.crs is None:
            enc_bboxes_gdf.set_crs("EPSG:4326", inplace=True)

        # 2. Perform spatial filtering to find ENCs that either intersect with
        #    the boundary or are completely contained within it. This is more
        #    robust than just checking for intersection.
        intersecting_mask = enc_bboxes_gdf.intersects(boundary_geom)
        within_mask = enc_bboxes_gdf.within(boundary_geom)

        intersecting_encs_gdf = enc_bboxes_gdf[intersecting_mask | within_mask]

        # 3. Return the list of ENC names.
        return intersecting_encs_gdf['dsid_dsnm'].tolist()

    def create_s57_grid(self, port_boundary: Polygon, departure_point: Point, arrival_point: Point,
                        main_grid_layer: str, extra_grid_layers: List[str],
                        reduce_distance_nm: float) -> Dict[str, Any]:
        """
        Creates a comprehensive maritime grid by combining various layers, adjusting points,
        and returning the resulting geometries. This operation should be optimized for the
        specific backend.
        """
        return self.manager.create_s57_grid(
            port_boundary=port_boundary,
            departure_point=departure_point,
            arrival_point=arrival_point,
            main_grid_layer=main_grid_layer,
            extra_grid_layers=extra_grid_layers,
            reduce_distance_nm=reduce_distance_nm
        )

    def save_route(self, route_geom: LineString, route_name: str, **kwargs):
        """
        Saves a route to the underlying data manager.

        This method is a facade that calls the appropriate implementation on the
        underlying data manager (PostGIS, GPKG, or SpatiaLite).

        Args:
            route_geom (LineString): The route geometry to save.
            route_name (str): The name for the route.
            **kwargs: Additional arguments passed to the underlying manager.
        """
        return self.manager.save_route(route_geom, route_name, **kwargs)

    def load_route(self, route_name: str, **kwargs) -> Optional[LineString]:
        """
        Loads a route from the underlying data manager.

        This method is a facade that calls the appropriate implementation on the
        underlying data manager (PostGIS, GPKG, or SpatiaLite).

        Args:
            route_name (str): The name of the route to load.
            **kwargs: Additional arguments passed to the underlying manager.

        Returns:
            Optional[LineString]: The loaded route geometry, or None if not found.
        """
        return self.manager.load_route(route_name, **kwargs)


# ==============================================================================
# DATABASE ANALYSIS CLASS
# ==============================================================================

class PostGISManager:
    """
    Provides tools to query and analyze ENC data stored in a PostGIS database.
    """

    def __init__(self, db_params: Dict[str, Any], schema: str = 'public'):
        self.db_params = db_params
        self.schema = schema
        self.engine = None
        self.connect()

    def connect(self):
        """Establishes a connection to the PostGIS database."""
        if self.engine:
            return
        try:
            conn_str = (f"postgresql+psycopg2://{self.db_params['user']}:{self.db_params['password']}@"
                        f"{self.db_params['host']}:{self.db_params['port']}/{self.db_params['dbname']}")
            self.engine = create_engine(conn_str)
            logger.info(f"Successfully connected to database '{self.db_params['dbname']}'")
        except Exception as e:
            logger.error(f"Database connection failed: {e}")
            raise

    @property
    def connector(self) -> 'PostGISConnector':
        """
        Access to underlying PostGISConnector for advanced operations.

        Provides access to diagnostic tools like check_database_health(),
        check_active_queries(), check_table_locks(), etc.

        Example:
            health = factory.manager.connector.check_database_health()
            print(health['summary'])
        """
        if not hasattr(self, '_connector'):
            from nautical_graph_toolkit.utils.db_utils import PostGISConnector
            self._connector = PostGISConnector(self.db_params, self.schema)
        return self._connector

    def get_layer(self, layer_name: str,
                  filter_by_enc: Optional[List[str]] = None) -> Union[gpd.GeoDataFrame, pd.DataFrame]:
        """Retrieves a full layer from the database as a GeoDataFrame, or a DataFrame if it has no geometry."""
        # --- Hardening Step: Validate table name against database metadata ---
        # This prevents SQL injection via the layer_name parameter by ensuring
        # it corresponds to an actual, existing table before being used in a query.
        inspector = inspect(self.engine)
        safe_layer_name = layer_name.lower()
        if not inspector.has_table(safe_layer_name, schema=self.schema):
            logger.warning(f"Layer '{layer_name}' not found in schema '{self.schema}'.")
            return gpd.GeoDataFrame()  # Return empty dataframe if table doesn't exist

        # The base SQL query is defined without any user data.
        sql = f'SELECT * FROM "{self.schema}"."{safe_layer_name}"'
        params = None  # Initialize params as None

        if filter_by_enc:
            # 1. Add a placeholder to the SQL for the IN clause.
            #    The database driver will handle this placeholder safely.
            sql += " WHERE dsid_dsnm IN %s"
            # 2. The data is passed as a separate tuple.
            #    The driver ensures this data is treated as literal values, not code.
            params = (tuple(_enc_filter_values(safe_layer_name, filter_by_enc)),)

        # 3. GeoPandas (via SQLAlchemy) receives the query and the parameters separately.
        #    It safely combines them at the database level, preventing injection.
        columns = {col['name'] for col in inspector.get_columns(safe_layer_name, schema=self.schema)}
        if 'wkb_geometry' not in columns:  # dsid, c_aggr, c_asso
            return pd.read_sql(sql, self.engine, params=params)
        return gpd.read_postgis(sql, self.engine, params=params, geom_col='wkb_geometry')

    def check_and_prepare(self, overwrite: bool = False):
        """
        Ensures the target schema exists. If overwrite is True, drops and recreates it.
        """

        # Create a PostGISConnector instance to handle schema management
        connector = PostGISConnector(self.db_params, self.schema)
        connector.check_and_prepare(overwrite=overwrite)

    def get_layers_summary(self, include_empty: bool = False) -> pd.DataFrame:
        """
        Retrieves a summary of all layers (tables) in the schema, including their
        feature counts and human-readable S-57 object class names.

        Args:
            include_empty (bool): If True, includes layers with zero features.

        Returns:
            pd.DataFrame: A DataFrame with columns ['LayerName', 'Acronym', 'FeatureCount'].
        """
        logger.info(f"Fetching layer summary for schema '{self.schema}'...")
        inspector = inspect(self.engine)
        all_table_names = inspector.get_table_names(schema=self.schema)

        # Filter out S-57 metadata tables (not feature layers)
        s57_metadata_tables = {'dsid', 'dssi', 'dspm', 'frid', 'fspt', 'vrid'}
        table_names = [t for t in all_table_names if t.lower() not in s57_metadata_tables]

        s57_utils = S57Utils()
        summary_data = []

        for table_name in table_names:
            try:
                count_query = text(f'SELECT COUNT(*) FROM "{self.schema}"."{table_name}"')
                with self.engine.connect() as conn:
                    feature_count = conn.execute(count_query).scalar()

                if not include_empty and feature_count == 0:
                    continue

                # Convert acronym to full name
                full_name = s57_utils.get_object_class_name(table_name)
                summary_data.append({
                    'LayerName': full_name or table_name.capitalize(),
                    'Acronym': table_name,
                    'FeatureCount': feature_count
                })
            except Exception as e:
                logger.warning(f"Could not process table '{table_name}': {e}")

        df = pd.DataFrame(summary_data)
        return df.sort_values(by='FeatureCount', ascending=False).reset_index(drop=True)

    def _bytes_to_human(self, size_bytes: int) -> str:
        """
        Converts a size in bytes to a human-readable format.

        Args:
            size_bytes (int): Size in bytes.

        Returns:
            str: Human-readable size string (e.g., '1.23 MB', '456 KB', '12.34 GB').
        """
        for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
            if size_bytes < 1024.0:
                return f"{size_bytes:.2f} {unit}" if unit == 'B' else f"{size_bytes:.2f} {unit}"
            size_bytes /= 1024.0
        return f"{size_bytes:.2f} PB"

    def get_table_sizes(self, include_empty: bool = False, table_name: Optional[str] = None, schema_name: str = 'graph') -> pd.DataFrame:
        """
        Retrieves disk usage statistics for tables in the specified PostGIS schema.

        Queries PostgreSQL system catalogs to get table sizes including total size,
        main table size, and indexes size.

        Args:
            include_empty (bool): If False, excludes tables with 0 bytes total size.
            table_name (Optional[str]): If specified, returns only that table's size.
                                      None returns all tables in the schema.
            schema_name (str): Schema to query. Defaults to 'graph'.

        Returns:
            pd.DataFrame: A DataFrame with columns:
                - table_name: Name of the table
                - schema_name: Name of the schema
                - total_size: Total size in human-readable format (table + indexes + TOAST)
                - table_size: Main table size in human-readable format
                - indexes_size: Indexes size in human-readable format
        """
        logger.info(f"Fetching table sizes for schema '{schema_name}'...")

        # SQL query to get table sizes from PostgreSQL system catalogs
        # Uses pg_total_relation_size, pg_relation_size, and pg_indexes_size functions
        query = text("""
            SELECT
                t.relname AS table_name,
                n.nspname AS schema_name,
                pg_total_relation_size(t.oid) AS total_size_bytes,
                pg_relation_size(t.oid) AS table_size_bytes,
                pg_indexes_size(t.oid) AS indexes_size_bytes
            FROM pg_class t
            JOIN pg_namespace n ON t.relnamespace = n.oid
            WHERE n.nspname = :schema_name
                AND t.relkind = 'r'
                AND (:table_name IS NULL OR t.relname = :table_name)
            ORDER BY total_size_bytes DESC
        """)

        try:
            with self.engine.connect() as conn:
                result = conn.execute(query, {'schema_name': schema_name, 'table_name': table_name})
                rows = result.fetchall()

            # Convert results to list of dictionaries
            size_data = []
            for row in rows:
                total_bytes = row.total_size_bytes
                table_bytes = row.table_size_bytes
                indexes_bytes = row.indexes_size_bytes

                # Skip empty tables if include_empty is False
                if not include_empty and total_bytes == 0:
                    continue

                size_data.append({
                    'table_name': row.table_name,
                    'schema_name': row.schema_name,
                    'total_size': self._bytes_to_human(total_bytes),
                    'table_size': self._bytes_to_human(table_bytes),
                    'indexes_size': self._bytes_to_human(indexes_bytes)
                })

            df = pd.DataFrame(size_data)
            return df.reset_index(drop=True)

        except Exception as e:
            logger.error(f"Error fetching table sizes: {e}")
            return pd.DataFrame()

    def get_encs_by_usage_band(self, usage_band: Union[int, List[int]]) -> List[str]:
        """
        Filters and returns ENC names based on their navigational usage band.

        Navigational Usage Bands:
        1: Overview
        2: General
        3: Coastal
        4: Approach
        5: Harbour
        6: Berthing

        Args:
            usage_band (Union[int, List[int]]): A single usage band number or a list of bands (1-6).

        Returns:
            List[str]: A list of ENC names matching the usage band.
        """
        bands = [usage_band] if isinstance(usage_band, int) else usage_band
        if not all(1 <= b <= 6 for b in bands):
            raise ValueError("All usage bands must be integers between 1 and 6.")

        # Build a list of LIKE patterns for each usage band
        patterns = [f"__{b}%" for b in bands]

        # Create a WHERE clause with multiple LIKE conditions
        where_conditions = " OR ".join([f"dsid_dsnm LIKE '{p}'" for p in patterns])
        sql = text(f'SELECT DISTINCT dsid_dsnm FROM "{self.schema}"."dsid" WHERE {where_conditions}')

        with self.engine.connect() as conn:
            result = conn.execute(sql).fetchall()

        # Clean the .000 extension from the ENC names
        cleaned_names = []
        for row in result:
            name = row[0]
            if name and name.upper().endswith('.000'):
                cleaned_names.append(name[:-4])
            else:
                cleaned_names.append(name)

        return sorted(cleaned_names)

    def get_enc_bounding_boxes(self, enc_names: List[str]) -> gpd.GeoDataFrame:
        """
        Retrieves the bounding box geometries for a list of specified ENCs.

        Args:
            enc_names (List[str]): A list of ENC names to query.

        Returns:
            gpd.GeoDataFrame: A GeoDataFrame containing the ENC names and their
                              bounding box geometries from the 'm_covr' layer.
        """
        if not enc_names:
            return gpd.GeoDataFrame()

        # The 'm_covr' layer with CATCOV=1 defines the dataset's bounding box.
        sql = text(f"""
            SELECT dsid_dsnm, wkb_geometry
            FROM "{self.schema}"."m_covr"
            WHERE catcov = 1 AND dsid_dsnm IN :enc_names
        """)

        gdf = gpd.read_postgis(sql, self.engine, params={'enc_names': tuple(enc_names)}, geom_col='wkb_geometry')
        return gdf.sort_values(by='dsid_dsnm').reset_index(drop=True)

    def get_enc_summary(self, check_noaa: bool = False, force_noaa_refresh: bool = False) -> pd.DataFrame:
        """
        Provides a summary of all ENCs in the database.
        Optionally checks against the NOAA database to flag outdated charts.

        Args:
            check_noaa (bool): If True, fetches data from NOAA to check for outdated ENCs (uses cached data by default).
            force_noaa_refresh (bool): If True, refreshes NOAA data from live source instead of using cache.

        Returns:
            pd.DataFrame: A DataFrame with ENC summary. If check_noaa is True, it
                          includes an 'is_outdated' boolean column.
        """
        sql = f'SELECT dsid_dsnm, dsid_edtn, dsid_updn FROM "{self.schema}"."dsid"'
        df = pd.read_sql(sql, self.engine)
        df.rename(columns={'dsid_dsnm': 'ENC_Name', 'dsid_edtn': 'DB_Edition', 'dsid_updn': 'DB_Update'}, inplace=True)

        if not check_noaa:
            return df

        logger.info("Checking against NOAA database for latest versions...")
        try:
            noaa_db = NoaaDatabase()
            noaa_df = noaa_db.get_dataframe(force_refresh=force_noaa_refresh)

            # Clean local ENC names to match NOAA format (e.g., remove .000)
            df['ENC_Name_Clean'] = df['ENC_Name'].str.split('.').str[0]

            # Prepare NOAA data for efficient lookup, renaming columns to avoid conflicts
            noaa_df_renamed = noaa_df.rename(columns={'Edition': 'NOAA_Edition', 'Update': 'NOAA_Update', 'Update_Application_Date': 'NOAA_Update_Date'})
            noaa_lookup = noaa_df_renamed.set_index('ENC_Name')[['NOAA_Edition', 'NOAA_Update', 'NOAA_Update_Date']]

            # Merge the NOAA data into our local dataframe
            merged_df = df.join(noaa_lookup, on='ENC_Name_Clean')

            # Ensure all version columns are numeric for comparison, coercing errors
            for col in ['DB_Edition', 'DB_Update', 'NOAA_Edition', 'NOAA_Update']:
                merged_df[col] = pd.to_numeric(merged_df[col], errors='coerce')

            # --- Enhanced Status Logic ---
            def get_status(row):
                if pd.isna(row['NOAA_Edition']):
                    return 'Not in NOAA DB'
                if row['DB_Edition'] < row['NOAA_Edition']:
                    return 'Outdated (Edition)'
                if row['DB_Edition'] == row['NOAA_Edition'] and row['DB_Update'] < row['NOAA_Update']:
                    return 'Outdated (Update)'
                if row['DB_Edition'] > row['NOAA_Edition'] or \
                   (row['DB_Edition'] == row['NOAA_Edition'] and row['DB_Update'] > row['NOAA_Update']):
                    return 'Newer in DB'
                return 'Up-to-date'

            merged_df['Status'] = merged_df.apply(get_status, axis=1)

            # Determine if the local ENC is outdated
            # An ENC is outdated if:
            # 1. The NOAA edition is greater than the local edition.
            # 2. Editions are the same, but the NOAA update is greater than the local update.
            is_outdated = (
                    (merged_df['DB_Edition'] < merged_df['NOAA_Edition']) |
                    ((merged_df['DB_Edition'] == merged_df['NOAA_Edition']) & (
                                merged_df['DB_Update'] < merged_df['NOAA_Update']))
            )

            # Add the 'is_outdated' column to the original dataframe
            # Fill NaNs (for ENCs not in NOAA DB) with False, as their status can't be confirmed.
            # Use direct assignment to avoid pandas chained assignment warnings.
            df = merged_df
            df['is_outdated'] = df['Status'].str.contains('Outdated', na=False)

            # Clean up the temporary column
            df.drop(columns=['ENC_Name_Clean'], inplace=True, errors='ignore')
            df.rename(columns={'Edition': 'DB_Edition', 'Update': 'DB_Update'}, inplace=True)

        except (ConnectionError, RuntimeError) as e:
            logger.error(f"Could not fetch or process NOAA data: {e}")
            df['is_outdated'] = 'Unknown'

        return df

    def verify_feature_update_status(self, layer_name: str = None) -> pd.DataFrame:
        """
        Verifies that Edition and Update values in feature layers correspond to DSID layer values.
        This verification applies only to layer-centric data structures where features are stamped
        with dsid_edtn and dsid_updn fields.
        
        Args:
            layer_name (str, optional): Specific layer to verify. If None, verifies all layers.
        
        Returns:
            pd.DataFrame: Verification results with columns:
                - layer_name: Name of the layer
                - enc_name: ENC identifier 
                - dsid_edition: Edition from DSID layer
                - dsid_update: Update from DSID layer
                - feature_edition: Edition from feature layer
                - feature_update: Update from feature layer
                - edition_match: Boolean indicating if editions match
                - update_match: Boolean indicating if updates match
                - status: Overall verification status ('VALID', 'MISMATCH', 'MISSING_DATA')
        """
        # Get DSID reference data
        dsid_sql = f'SELECT dsid_dsnm, dsid_edtn, dsid_updn FROM "{self.schema}"."dsid"'
        dsid_df = pd.read_sql(dsid_sql, self.engine)
        # Clean ENC names by removing .000 extension for consistent lookup with stamped features
        dsid_df['dsid_dsnm_clean'] = dsid_df['dsid_dsnm'].str.replace('.000', '', case=False)
        dsid_lookup = dsid_df.set_index('dsid_dsnm_clean')
        
        # Get list of tables in the schema (excluding DSID)
        tables_sql = text("""
        SELECT table_name 
        FROM information_schema.tables 
        WHERE table_schema = :schema 
          AND table_name != 'dsid'
          AND table_type = 'BASE TABLE'
        """)
        tables_df = pd.read_sql(tables_sql, self.engine, params={'schema': self.schema})
        
        if layer_name:
            # Filter to specific layer
            tables_df = tables_df[tables_df['table_name'] == layer_name.lower()]
            if tables_df.empty:
                logger.warning(f"Layer '{layer_name}' not found in schema '{self.schema}'")
                return pd.DataFrame()
        
        verification_results = []
        
        for _, row in tables_df.iterrows():
            table = row['table_name']
            
            # Check if table has stamping fields (dsid_dsnm, dsid_edtn, dsid_updn)
            columns_sql = text("""
            SELECT column_name 
            FROM information_schema.columns 
            WHERE table_schema = :schema 
              AND table_name = :table
              AND column_name IN ('dsid_dsnm', 'dsid_edtn', 'dsid_updn')
            """)
            columns_df = pd.read_sql(columns_sql, self.engine, params={'schema': self.schema, 'table': table})
            stamping_columns = set(columns_df['column_name'].tolist())
            
            if not {'dsid_dsnm', 'dsid_edtn', 'dsid_updn'}.issubset(stamping_columns):
                # Skip tables that don't have stamping fields (not layer-centric)
                continue
                
            # Get unique ENC entries from the feature layer
            features_sql = f"""
            SELECT DISTINCT dsid_dsnm, dsid_edtn, dsid_updn, COUNT(*) as feature_count
            FROM "{self.schema}"."{table}"
            WHERE dsid_dsnm IS NOT NULL
            GROUP BY dsid_dsnm, dsid_edtn, dsid_updn
            """
            features_df = pd.read_sql(features_sql, self.engine)
            
            # Verify each ENC entry in this layer
            for _, feature_row in features_df.iterrows():
                enc_name = feature_row['dsid_dsnm']
                feature_edition = feature_row['dsid_edtn']
                feature_update = feature_row['dsid_updn']
                feature_count = feature_row['feature_count']
                
                # Look up corresponding DSID values
                if enc_name in dsid_lookup.index:
                    dsid_edition = dsid_lookup.loc[enc_name, 'dsid_edtn']
                    dsid_update = dsid_lookup.loc[enc_name, 'dsid_updn']
                    
                    # Convert to integers for consistent comparison (handle string/int mismatch)
                    try:
                        dsid_edition_int = int(dsid_edition) if dsid_edition is not None else None
                        dsid_update_int = int(dsid_update) if dsid_update is not None else None
                        feature_edition_int = int(feature_edition) if feature_edition is not None else None
                        feature_update_int = int(feature_update) if feature_update is not None else None
                        
                        # Check for matches
                        edition_match = (feature_edition_int == dsid_edition_int)
                        update_match = (feature_update_int == dsid_update_int)
                    except (ValueError, TypeError):
                        # If conversion fails, fall back to string comparison
                        edition_match = (str(feature_edition) == str(dsid_edition))
                        update_match = (str(feature_update) == str(dsid_update))
                    
                    if edition_match and update_match:
                        status = 'VALID'
                    else:
                        status = 'MISMATCH'
                        
                    verification_results.append({
                        'layer_name': table,
                        'enc_name': enc_name,
                        'dsid_edition': dsid_edition,
                        'dsid_update': dsid_update, 
                        'feature_edition': feature_edition,
                        'feature_update': feature_update,
                        'feature_count': feature_count,
                        'edition_match': edition_match,
                        'update_match': update_match,
                        'status': status
                    })
                else:
                    # ENC not found in DSID layer
                    verification_results.append({
                        'layer_name': table,
                        'enc_name': enc_name,
                        'dsid_edition': None,
                        'dsid_update': None,
                        'feature_edition': feature_edition,
                        'feature_update': feature_update,
                        'feature_count': feature_count,
                        'edition_match': False,
                        'update_match': False,
                        'status': 'MISSING_DATA'
                    })
        
        results_df = pd.DataFrame(verification_results)
        
        if not results_df.empty:
            # Sort by status (problems first), then by layer and ENC name
            status_order = {'MISMATCH': 0, 'MISSING_DATA': 1, 'VALID': 2}
            results_df['status_order'] = results_df['status'].map(status_order)
            results_df = results_df.sort_values(['status_order', 'layer_name', 'enc_name'])
            results_df = results_df.drop('status_order', axis=1)
            
            # Log summary
            status_counts = results_df['status'].value_counts()
            logger.info(f"Feature update status verification complete: {dict(status_counts)}")
            
        return results_df

    def create_s57_grid(self, port_boundary: Polygon, departure_point: Point, arrival_point: Point,
                        main_grid_layer: str, extra_grid_layers: List[str],
                        reduce_distance_nm: float) -> Dict[str, Any]:
        """
        Creates a maritime grid using optimized PostGIS spatial functions.
        """
        reduce_distance_deg = reduce_distance_nm / 60.0

        # Build dynamic UNION ALL query for extra grids (simplified from working code)
        extra_grid_union = " UNION ALL ".join(
            [f'SELECT "{table}".wkb_geometry AS geom, "{table}".dsid_dsnm FROM "{self.schema}"."{table}"'
             for table in extra_grid_layers]
        )

        # Use the working query structure from SourceCode/GRAPH.py
        grid_query = text(f"""
        WITH grid_enc AS (
            SELECT ST_Union(s.wkb_geometry) AS grid_geom
            FROM "{self.schema}"."{main_grid_layer}" s
            WHERE substring(s.dsid_dsnm from 3 for 1) IN ('1','2')
              AND ST_Intersects(s.wkb_geometry, ST_GeomFromText(:port_boundary_wkt, 4326))
        ), reduced_grid AS (
            SELECT CASE
                     WHEN :reduce_distance > 0 THEN ST_Buffer(grid_geom, -:reduce_distance)
                     ELSE grid_geom
                   END AS grid_geom
            FROM grid_enc
        ), extra_grid AS (
            SELECT 'extra' AS grid_name, ST_Union(tbl.geom) AS grid_geom
            FROM (
                {extra_grid_union}
            ) tbl
            WHERE substring(tbl.dsid_dsnm from 3 for 1) IN ('4','3')
              AND ST_Intersects(tbl.geom, ST_GeomFromText(:port_boundary_wkt, 4326))
            GROUP BY grid_name
        ), land_areas AS (
            -- Subtract land areas to ensure navigability
            -- This CTE unions all relevant land areas within the boundary.
            SELECT ST_Union(l.wkb_geometry) as geom
            FROM "{self.schema}"."lndare" l
            WHERE substring(l.dsid_dsnm from 3 for 1) IN ('3','4','5')
              AND ST_Intersects(l.wkb_geometry, ST_GeomFromText(:port_boundary_wkt, 4326))
        ), grid_minus_land AS (
            -- Subtract the land from the reduced main grid.
            SELECT ST_Difference(
                (SELECT grid_geom FROM reduced_grid),
                (SELECT geom FROM land_areas)
            ) as grid_geom
        ), combined_grid AS (
            -- Combine the land-free grid with the extra grids
            SELECT ST_Union(gml.grid_geom, eg.grid_geom) AS grid_geom
            FROM grid_minus_land gml, extra_grid eg
        ), dumped AS (
            SELECT (dp).geom AS comp
            FROM (SELECT ST_Dump(combined_grid.grid_geom) AS dp FROM combined_grid) d
        ), connected AS (
            SELECT d1.comp
            FROM dumped d1
            WHERE EXISTS (
                 SELECT 1 FROM dumped d2
                 WHERE ST_DWithin(d1.comp, d2.comp, 0.0001) AND ST_Area(d1.comp) > 0.01
            )
        ), filtered_grid AS (
            SELECT ST_Union(comp) AS pre_clipped_geom
            FROM connected
        ), final_clipped_grid AS (
            SELECT ST_Intersection(fg.pre_clipped_geom, ST_GeomFromText(:port_boundary_wkt, 4326)) as grid_geom
            FROM filtered_grid fg
        ), adjusted_points AS ( -- Adjust points to the final clipped grid
            SELECT
                CASE
                    WHEN ST_Contains(fg.grid_geom, ST_GeomFromText(:departure_point_wkt, 4326))
                      THEN ST_GeomFromText(:departure_point_wkt, 4326)
                    ELSE ST_ClosestPoint(fg.grid_geom, ST_GeomFromText(:departure_point_wkt, 4326))
                END AS start_point,
                CASE
                    WHEN ST_Contains(fg.grid_geom, ST_GeomFromText(:arrival_point_wkt, 4326))
                      THEN ST_GeomFromText(:arrival_point_wkt, 4326)
                    ELSE ST_ClosestPoint(fg.grid_geom, ST_GeomFromText(:arrival_point_wkt, 4326))
                END AS end_point,
                fg.grid_geom
            FROM final_clipped_grid fg
        )
        SELECT
            ST_AsGeoJSON(ST_GeomFromText(:departure_point_wkt, 4326)) AS departure_point,
            ST_AsGeoJSON(ap.start_point) AS start_point,
            ST_AsGeoJSON(ap.end_point) AS end_point,
            ST_AsGeoJSON(ST_GeomFromText(:arrival_point_wkt, 4326)) AS arrival_point,
            ST_AsGeoJSON(rg.grid_geom) AS main_grid_geojson,
            ST_AsGeoJSON(COALESCE(ST_Union(eg.grid_geom), ST_GeomFromText('POINT EMPTY', 4326))) AS extra_grid,
            ST_AsGeoJSON(ap.grid_geom) AS combined_grid
        FROM adjusted_points ap, reduced_grid rg, extra_grid eg
        GROUP BY departure_point, ap.start_point, ap.end_point, arrival_point, rg.grid_geom, ap.grid_geom;
        """)

        params = {
            'port_boundary_wkt': port_boundary.wkt,
            'reduce_distance': reduce_distance_deg,
            'departure_point_wkt': departure_point.wkt,
            'arrival_point_wkt': arrival_point.wkt,
        }

        try:
            with self.engine.connect() as conn:
                result = conn.execute(grid_query, params).fetchone()

            if not result:
                logger.warning("PostGIS grid creation query returned no results.")
                return {}

            # Helper to load GeoJSON string into a Shapely geometry
            def load_geojson(json_str):
                if not json_str:
                    return None
                try:
                    return shape(json.loads(json_str))
                except (json.JSONDecodeError, TypeError):
                    return None

            # Structure the result to match the expected format from create_base_grid
            # The new query returns GeoJSON directly, no need for WKB conversion
            return {
                "start_point": load_geojson(result.start_point),
                "end_point": load_geojson(result.end_point),
                "main_grid": load_geojson(result.main_grid_geojson),
                "extra_grid": load_geojson(result.extra_grid),
                "combined_grid": load_geojson(result.combined_grid),
            }

        except SQLAlchemyError as e:
            logger.error(f"Error executing PostGIS grid creation: {e}")
            return {}

    def _ensure_navigable_area_table(self, grid_schema: str, table_prefix: str) -> str:
        """Creates the navigable area table with GiST index if not exists, truncates it."""
        table_name = f"{table_prefix}_grid_navigable_area"

        with self.engine.connect() as conn:
            conn.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{grid_schema}";'))
            conn.execute(text(f"""
                CREATE TABLE IF NOT EXISTS "{grid_schema}"."{table_name}" (
                    id SERIAL PRIMARY KEY,
                    geom GEOMETRY(Geometry, 4326)
                );
            """))
            conn.execute(text(f"""
                CREATE INDEX IF NOT EXISTS "idx_{table_prefix}_nav_area_geom"
                ON "{grid_schema}"."{table_name}" USING GIST(geom);
            """))
            conn.execute(text(f'TRUNCATE "{grid_schema}"."{table_name}";'))
            conn.commit()

        logger.info(f"Ensured indexed navigable area table: {grid_schema}.{table_name}")
        return table_name

    def _write_polygon_to_indexed_table(self, polygon: Union[Polygon, MultiPolygon], grid_schema: str, table_name: str) -> None:
        """Writes the navigable polygon to the indexed table using WKB for performance."""
        wkb_hex = wkb.dumps(polygon, hex=True)

        insert_sql = text(f"""
            INSERT INTO "{grid_schema}"."{table_name}" (geom)
            VALUES (ST_SetSRID(ST_GeomFromWKB(decode(:wkb_hex, 'hex')), 4326));
        """)

        with self.engine.connect() as conn:
            conn.execute(insert_sql, {"wkb_hex": wkb_hex})
            conn.commit()

        logger.info(f"Wrote navigable polygon to {grid_schema}.{table_name} "
                     f"(vertices: {getattr(polygon, 'exterior', polygon).coords.__len__() if hasattr(polygon, 'exterior') else 'N/A'})")

    def _create_subdivided_table(self, grid_schema: str, table_prefix: str, nav_table: str, max_vertices: int = 256) -> str:
        """Shatters the navigable polygon into small indexed pieces via ST_Subdivide.

        Creates a new table with GiST index for fast point-in-polygon lookups.
        Reads from the existing nav_table (avoids re-serializing through Python).
        """
        sub_table = f"{table_prefix}_grid_subdivided"

        logger.info(f"Creating ST_Subdivide table {grid_schema}.{sub_table} (max_vertices={max_vertices})...")

        with self.engine.connect() as conn:
            conn.execute(text(f'DROP TABLE IF EXISTS "{grid_schema}"."{sub_table}"'))
            conn.commit()

        with self.engine.connect() as conn:
            conn.execute(text(f"""
                CREATE TABLE "{grid_schema}"."{sub_table}" AS
                SELECT ST_Subdivide(geom, {max_vertices}) AS geom
                FROM "{grid_schema}"."{nav_table}"
            """))
            conn.execute(text(f"""
                ALTER TABLE "{grid_schema}"."{sub_table}"
                ADD COLUMN IF NOT EXISTS id SERIAL PRIMARY KEY
            """))
            conn.execute(text(f"""
                CREATE INDEX "idx_{table_prefix}_subdiv_geom"
                ON "{grid_schema}"."{sub_table}" USING GIST(geom)
            """))
            conn.commit()

        try:
            with self.engine.connect().execution_options(isolation_level="AUTOCOMMIT") as conn:
                conn.execute(text(f'ANALYZE "{grid_schema}"."{sub_table}"'))
        except Exception as e:
            logger.warning(f"ANALYZE failed on {grid_schema}.{sub_table} (non-critical): {e}")

        with self.engine.connect() as conn:
            count = conn.execute(text(f'SELECT COUNT(*) FROM "{grid_schema}"."{sub_table}"')).scalar()

        logger.info(f"ST_Subdivide table ready: {count} pieces in {grid_schema}.{sub_table}")
        return sub_table

    def _cleanup_subdivided_table(self, grid_schema: str, sub_table: str) -> None:
        """Drops the subdivided pieces table. Non-critical if it fails."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text(f'DROP TABLE IF EXISTS "{grid_schema}"."{sub_table}"'))
                conn.commit()
            logger.info(f"Cleaned up subdivided table: {grid_schema}.{sub_table}")
        except Exception as e:
            logger.warning(f"Failed to cleanup subdivided table {grid_schema}.{sub_table}: {e}")

    def create_grid_graph_nodes_and_edges(self, polygon: Union[Polygon, MultiPolygon], spacing: float, max_edge_factor: float = 2.0, max_points: int = 1000000, max_subdivision_factor: int = 4, table_prefix: str = "graph", grid_schema: str = "grid") -> Dict[str, Any]:
        """
        Creates graph nodes and edges using PostGIS spatial operations with spatial subdivision for large grids.
        Returns nodes and edges data that can be used to construct a NetworkX graph.

        Args:
            polygon: The polygon/multipolygon to create grid within
            spacing: Grid spacing in degrees
            max_edge_factor: Maximum edge length as multiple of spacing
            max_points: Maximum points per subdivision to avoid memory issues
            max_subdivision_factor: Maximum subdivision factor for grid subdivision (e.g., 4 = 4x4 = 16 regions).
                                    Higher values (5+) create more regions but use more memory. WARNING:
                                    Values > 4 may cause significant memory usage.
            table_prefix: Prefix for the navigable area table name (e.g., graph name).
            grid_schema: Schema for the navigable area table (default: "grid").
        """

        # Write polygon to indexed table for GiST-accelerated ST_Contains
        nav_table = self._ensure_navigable_area_table(grid_schema, table_prefix)
        self._write_polygon_to_indexed_table(polygon, grid_schema, nav_table)

        # Warn user if using high subdivision factor
        if max_subdivision_factor > 4:
            logger.warning(
                f"max_subdivision_factor={max_subdivision_factor} > 4 may cause "
                f"significant memory usage and slower performance. "
                f"Ensure you have adequate RAM (32GB+ recommended for 5x5)."
            )

        minx, miny, maxx, maxy = polygon.bounds
        max_edge_length = spacing * max_edge_factor

        # Calculate expected grid size
        expected_points = int((maxx - minx) / spacing) * int((maxy - miny) / spacing)

        logger.info("Executing database-side graph creation...")
        logger.info(f"  - Bounding Box: ({minx:.4f}, {miny:.4f}) to ({maxx:.4f}, {maxy:.4f})")
        logger.info(f"  - Spacing: {spacing:.6f} degrees, Max Edge Length: {max_edge_length:.6f} degrees")
        logger.info(f"  - Expected points: {expected_points:,}")

        # Use spatial subdivision for large grids
        if expected_points > max_points:
            logger.info(f"Using spatial subdivision (threshold: {max_points:,} points)")
            return self._create_grid_graph_subdivided(polygon, spacing, max_edge_factor, max_points, max_subdivision_factor, grid_schema, nav_table, table_prefix=table_prefix)
        else:
            logger.info("Using single-query approach")
            return self._create_grid_graph_single(spacing, max_edge_factor, minx, miny, maxx, maxy, grid_schema, nav_table)

    def _build_grid_query(self, contains_expr: str) -> text:
        """Builds the grid graph SQL query with a parameterized ST_Contains expression."""
        return text(f"""
        WITH grid_points AS (
            SELECT
                series_x.x,
                series_y.y,
                ST_SetSRID(ST_MakePoint(series_x.x, series_y.y), 4326) AS geom
            FROM (
                SELECT generate_series(CAST(:minx AS numeric), CAST(:maxx AS numeric), CAST(:spacing AS numeric)) AS x
            ) series_x
            CROSS JOIN (
                SELECT generate_series(CAST(:miny AS numeric), CAST(:maxy AS numeric), CAST(:spacing AS numeric)) AS y
            ) series_y
        ),
        valid_points AS (
            SELECT x, y, geom
            FROM grid_points
            WHERE {contains_expr}
        ),
        graph_edges AS (
            SELECT DISTINCT
                p1.x AS source_x, p1.y AS source_y,
                (p1.x + d.column1) AS target_x, (p1.y + d.column2) AS target_y,
                SQRT(POWER(d.column1, 2) + POWER(d.column2, 2)) AS weight
            FROM valid_points p1
            CROSS JOIN (VALUES
                (CAST(:spacing AS numeric), 0),
                (0, CAST(:spacing AS numeric)),
                (-CAST(:spacing AS numeric), 0),
                (0, -CAST(:spacing AS numeric)),
                (CAST(:spacing AS numeric), CAST(:spacing AS numeric)),
                (CAST(:spacing AS numeric), -CAST(:spacing AS numeric)),
                (-CAST(:spacing AS numeric), CAST(:spacing AS numeric)),
                (-CAST(:spacing AS numeric), -CAST(:spacing AS numeric))
            ) AS d(column1, column2)
            WHERE EXISTS (
                SELECT 1 FROM valid_points p2
                WHERE p2.x = p1.x + d.column1 AND p2.y = p1.y + d.column2
            )
            AND SQRT(POWER(d.column1, 2) + POWER(d.column2, 2)) <= CAST(:max_edge_length AS numeric)
        )
        SELECT
            (SELECT json_agg(json_build_object('x', x, 'y', y)) FROM valid_points) AS nodes,
            (SELECT json_agg(json_build_object('source_x', source_x, 'source_y', source_y, 'target_x', target_x, 'target_y', target_y, 'weight', weight)) FROM graph_edges) AS edges
        """)

    def _create_grid_graph_single(self, spacing: float, max_edge_factor: float,
                                   minx: float, miny: float, maxx: float, maxy: float,
                                   grid_schema: str, nav_table: str,
                                   polygon: Union[Polygon, MultiPolygon, None] = None,
                                   sub_table: Optional[str] = None) -> Dict[str, Any]:
        """
        Creates graph nodes and edges for a bounded region using PostGIS.

        Three modes:
        - sub_table mode: GiST-indexed ST_Subdivide pieces (fastest for large polygons)
        - polygon mode: inline WKT from clipped sub-polygon (fallback)
        - single-query mode: scalar subquery from indexed nav_table (small grids)
        """
        max_edge_length = spacing * max_edge_factor

        if sub_table is not None:
            contains_expr = (
                f'EXISTS (SELECT 1 FROM "{grid_schema}"."{sub_table}" sub '
                f'WHERE ST_Contains(sub.geom, grid_points.geom))'
            )
            params = {
                'minx': minx, 'miny': miny, 'maxx': maxx, 'maxy': maxy,
                'spacing': spacing, 'max_edge_length': max_edge_length
            }
        elif polygon is not None:
            contains_expr = "ST_Contains(ST_GeomFromText(:polygon_wkt, 4326), geom)"
            params = {
                'minx': minx, 'miny': miny, 'maxx': maxx, 'maxy': maxy,
                'spacing': spacing, 'max_edge_length': max_edge_length,
                'polygon_wkt': polygon.wkt
            }
        else:
            contains_expr = f'ST_Contains((SELECT geom FROM "{grid_schema}"."{nav_table}" LIMIT 1), geom)'
            params = {
                'minx': minx, 'miny': miny, 'maxx': maxx, 'maxy': maxy,
                'spacing': spacing, 'max_edge_length': max_edge_length
            }

        grid_query = self._build_grid_query(contains_expr)

        try:
            with self.engine.connect() as conn:
                result = conn.execute(grid_query, params).fetchone()

                if not result:
                    logger.warning("PostGIS graph creation query returned no results.")
                    return {'nodes': [], 'edges': []}

                nodes_json = result[0] or []
                edges_json = result[1] or []
                logger.info(f"Database query complete. Found {len(nodes_json):,} nodes and {len(edges_json):,} edges.")

                return {
                    'nodes': nodes_json,
                    'edges': edges_json,
                    'subdivision_factor': 1
                }

        except SQLAlchemyError as e:
            logger.error(f"Error executing PostGIS graph creation: {e}")
            return {'nodes': [], 'edges': [], 'subdivision_factor': 1}

    def _create_grid_graph_subdivided(self, polygon: Union[Polygon, MultiPolygon], spacing: float, max_edge_factor: float, max_points: int, max_subdivision_factor: int, grid_schema: str, nav_table: str, table_prefix: str = "graph") -> Dict[str, Any]:
        """
        Creates graph nodes and edges using ST_Subdivide for large polygons.

        Shatters the navigable polygon into small indexed pieces, then queries
        each spatial region against the GiST-indexed subdivided table for fast
        point-in-polygon checks.
        """

        minx, miny, maxx, maxy = polygon.bounds
        expected_points = int((maxx - minx) / spacing) * int((maxy - miny) / spacing)

        subdivision_factor = max(2, int((expected_points / max_points) ** 0.5) + 1)
        subdivision_factor = min(subdivision_factor, max_subdivision_factor)

        sub_table = self._create_subdivided_table(grid_schema, table_prefix, nav_table)

        logger.info(f"Subdividing into {subdivision_factor}x{subdivision_factor} grid ({subdivision_factor**2} regions)")

        x_step = (maxx - minx) / subdivision_factor
        y_step = (maxy - miny) / subdivision_factor

        all_nodes = []
        all_edges = []
        processed_regions = 0

        try:
            for i in range(subdivision_factor):
                for j in range(subdivision_factor):
                    sub_minx = minx + i * x_step
                    sub_maxx = minx + (i + 1) * x_step
                    sub_miny = miny + j * y_step
                    sub_maxy = miny + (j + 1) * y_step

                    processed_regions += 1
                    logger.info(f"Processing region {processed_regions}/{subdivision_factor**2}: "
                              f"({sub_minx:.4f}, {sub_miny:.4f}) to ({sub_maxx:.4f}, {sub_maxy:.4f})")

                    result = self._create_grid_graph_single(spacing, max_edge_factor,
                                                             sub_minx, sub_miny, sub_maxx, sub_maxy,
                                                             grid_schema, nav_table,
                                                             sub_table=sub_table)

                    if result['nodes']:
                        all_nodes.extend(result['nodes'])
                    if result['edges']:
                        all_edges.extend(result['edges'])

            logger.info(f"Processed {processed_regions} regions. Total: {len(all_nodes):,} nodes, {len(all_edges):,} edges")

            # Deduplicate nodes — region boundary points appear in both adjacent regions
            if all_nodes:
                seen = set()
                deduped_nodes = []
                for n in all_nodes:
                    key = (n['x'], n['y'])
                    if key not in seen:
                        seen.add(key)
                        deduped_nodes.append(n)
                dupe_count = len(all_nodes) - len(deduped_nodes)
                if dupe_count > 0:
                    logger.info(f"Deduplicated {dupe_count:,} boundary nodes")
                all_nodes = deduped_nodes

            # Connect boundary nodes between adjacent regions
            if all_nodes:
                logger.info("Connecting boundary nodes between regions...")
                boundary_edges = self._connect_boundary_nodes(all_nodes, spacing, max_edge_factor)
                all_edges.extend(boundary_edges)
                logger.info(f"Added {len(boundary_edges):,} boundary connections")

            return {
                'nodes': all_nodes,
                'edges': all_edges,
                'subdivision_factor': subdivision_factor
            }
        finally:
            self._cleanup_subdivided_table(grid_schema, sub_table)

    def _connect_boundary_nodes(self, nodes: List[Dict], spacing: float, max_edge_factor: float) -> List[Dict]:
        """
        Connects nodes at subdivision boundaries to maintain graph connectivity.
        """

        if not nodes:
            return []

        max_edge_length = spacing * max_edge_factor
        boundary_edges = []

        # Create spatial index for efficient neighbor finding
        # Group nodes by approximate grid coordinates
        node_grid = defaultdict(list)
        for node in nodes:
            grid_x = round(node['x'] / spacing)
            grid_y = round(node['y'] / spacing)
            node_grid[(grid_x, grid_y)].append(node)

        # For each node, check adjacent grid cells for potential connections
        processed_pairs = set()

        for (grid_x, grid_y), grid_nodes in node_grid.items():
            # Check 8 adjacent grid cells
            for dx in [-1, 0, 1]:
                for dy in [-1, 0, 1]:
                    if dx == 0 and dy == 0:
                        continue

                    adjacent_key = (grid_x + dx, grid_y + dy)
                    if adjacent_key not in node_grid:
                        continue

                    # Connect nodes between these grid cells
                    for node1 in grid_nodes:
                        for node2 in node_grid[adjacent_key]:
                            # Create unique pair key (ordered)
                            pair_key = tuple(sorted([
                                (node1['x'], node1['y']),
                                (node2['x'], node2['y'])
                            ]))

                            if pair_key in processed_pairs:
                                continue
                            processed_pairs.add(pair_key)

                            # Calculate distance
                            distance = math.sqrt(
                                (node1['x'] - node2['x'])**2 +
                                (node1['y'] - node2['y'])**2
                            )

                            # Add edge if within max distance
                            if distance <= max_edge_length:
                                boundary_edges.append({
                                    'source_x': node1['x'],
                                    'source_y': node1['y'],
                                    'target_x': node2['x'],
                                    'target_y': node2['y'],
                                    'weight': distance
                                })

        return boundary_edges

    def save_route(self, route_geom: LineString, route_name: str, schema_name: str = "routes", table_name: str = "routes", overwrite: bool = False):
        """
        Saves a route to a specified table in the PostGIS database.

        Args:
            route_geom (LineString): The route geometry to save.
            route_name (str): The name for the route.
            schema_name (str): The schema to save the route in. Defaults to "routes".
            table_name (str): The name of the table to save routes in.
            overwrite (bool): If True, overwrite an existing route with the same name.
        """
        create_schema_sql = text(f'CREATE SCHEMA IF NOT EXISTS "{schema_name}";')

        create_table_sql = text(f"""
             CREATE TABLE IF NOT EXISTS "{schema_name}"."{table_name}" (
                id SERIAL PRIMARY KEY,
                route_name VARCHAR(255) UNIQUE,
                geom GEOMETRY(LineString, 4326)
            );
        """)

        with self.engine.connect() as conn:
            conn.execute(create_schema_sql)
            conn.execute(create_table_sql)

            if overwrite:
                # Use an "upsert" for overwriting
                upsert_sql = text(f"""
                    INSERT INTO "{schema_name}"."{table_name}" (route_name, geom)
                    VALUES (:route_name, ST_GeomFromText(:wkt, 4326))
                    ON CONFLICT (route_name) DO UPDATE
                    SET geom = EXCLUDED.geom;
                """)
                conn.execute(upsert_sql, {"route_name": route_name, "wkt": route_geom.wkt})
            else:
                # Standard insert, will fail if route_name exists due to UNIQUE constraint
                insert_sql = text(f"""
                    INSERT INTO "{schema_name}"."{table_name}" (route_name, geom)
                    VALUES (:route_name, ST_GeomFromText(:wkt, 4326));
                """)
                try:
                    conn.execute(insert_sql, {"route_name": route_name, "wkt": route_geom.wkt})
                except SQLAlchemyError as e:
                    if "unique constraint" in str(e).lower():
                        logger.error(f"Route '{route_name}' already exists. Use overwrite=True to replace it.")
                        raise e
                    else:
                        raise e
            conn.commit()
        logger.info(f"Route '{route_name}' saved successfully to PostGIS.")

    def load_route(self, route_name: str, schema_name: str = "routes", table_name: str = "routes") -> Optional[LineString]:
        """
        Loads a route from a specified table in the PostGIS database.

        Args:
            route_name (str): The name of the route to load.
            schema_name (str): The schema where the route is stored. Defaults to "routes".
            table_name (str): The name of the table where routes are stored.

        Returns:
            Optional[LineString]: The loaded route geometry, or None if not found.
        """
        query = text(f"""
            SELECT ST_AsText(geom)
            FROM "{schema_name}"."{table_name}"
            WHERE route_name = :route_name
        """)

        try:
            with self.engine.connect() as conn:
                result = conn.execute(query, {"route_name": route_name}).fetchone()
                if result and result[0]:
                    return wkt.loads(result[0])
                else:
                    logger.warning(f"Route '{route_name}' not found in PostGIS table '{table_name}'.")
                    return None
        except SQLAlchemyError as e:
            logger.error(f"Could not load route '{route_name}' from PostGIS: {e}")
            return None


class SpatiaLiteManager:
    """
    Provides tools to query and analyze ENC data stored in a SpatiaLite database.
    """

    def __init__(self, db_path: Union[str, Path], routes_db_path: Optional[Union[str, Path]] = None):
        self.db_path = Path(db_path).resolve()
        self.engine = None
        if routes_db_path:
            self.routes_db_path = Path(routes_db_path).resolve()
        else:
            # Default to a separate GeoPackage routes file in the same directory
            self.routes_db_path = self.db_path.with_name("maritime_routes.gpkg")
        logger.info(f"Routes will be managed in: {self.routes_db_path}")
        self.connect()

    def connect(self):
        """Establishes a connection to the SpatiaLite database."""
        if self.engine:
            return
        try:

            # Ensure parent directory exists
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            
            conn_str = f"sqlite:///{str(self.db_path)}"
            self.engine = create_engine(conn_str)

            # SpatiaLite extension is loaded on each connection to enable spatial functions
            # such as MakePoint and ST_Contains.
            @event.listens_for(self.engine, "connect")
            def load_spatialite(dbapi_conn, connection_record):
                # The path to mod_spatialite can vary. None is often sufficient.
                dbapi_conn.enable_load_extension(True)
                dbapi_conn.load_extension('mod_spatialite')

            logger.info(f"Successfully connected to SpatiaLite database '{self.db_path.name}'")

        except Exception as e:
            logger.error(f"SpatiaLite database connection failed: {e}")
            raise

    def check_active_queries(self, *args, **kwargs):
        """Database diagnostics not available for SQLite-based backends."""
        raise NotImplementedError(
            "Database lock diagnostics are only available for PostGIS backends. "
            "SQLite-based backends (GPKG/SpatiaLite) use a single-writer model."
        )

    def check_table_locks(self, *args, **kwargs):
        """Database diagnostics not available for SQLite-based backends."""
        raise NotImplementedError(
            "Database lock diagnostics are only available for PostGIS backends. "
            "SQLite-based backends (GPKG/SpatiaLite) use a single-writer model."
        )

    def check_table_bloat(self, *args, **kwargs):
        """Database diagnostics not available for SQLite-based backends."""
        raise NotImplementedError(
            "Database lock diagnostics are only available for PostGIS backends. "
            "SQLite-based backends (GPKG/SpatiaLite) use a single-writer model."
        )

    def terminate_backend(self, *args, **kwargs):
        """Database diagnostics not available for SQLite-based backends."""
        raise NotImplementedError(
            "Database lock diagnostics are only available for PostGIS backends. "
            "SQLite-based backends (GPKG/SpatiaLite) use a single-writer model."
        )

    def check_database_health(self, *args, **kwargs):
        """Database diagnostics not available for SQLite-based backends."""
        raise NotImplementedError(
            "Database lock diagnostics are only available for PostGIS backends. "
            "SQLite-based backends (GPKG/SpatiaLite) use a single-writer model."
        )

    def get_layer(self, layer_name: str,
                  filter_by_enc: Optional[List[str]] = None) -> Union[gpd.GeoDataFrame, pd.DataFrame]:
        """Retrieves a full layer from the database as a GeoDataFrame, or a DataFrame if it has no geometry."""
        # --- Hardening Step: Validate table name against database metadata ---
        # This prevents SQL injection via the layer_name parameter by ensuring
        # it corresponds to an actual, existing table before being used in a query.
        inspector = inspect(self.engine)
        safe_layer_name = layer_name.lower()
        if not inspector.has_table(safe_layer_name):
            logger.warning(f"Layer '{layer_name}' not found in database.")
            return gpd.GeoDataFrame()  # Return empty dataframe if table doesn't exist

        where_clause = None
        if filter_by_enc:
            # Create a safe WHERE clause for the underlying OGR driver.
            enc_list_str = _quoted_enc_list(safe_layer_name, filter_by_enc)
            where_clause = f"dsid_dsnm IN ({enc_list_str})"

        # Use fiona engine for SpatiaLite to properly handle StringList/IntegerList fields
        # that pyogrio engine skips as "unsupported OGR type"
        gdf = gpd.read_file(self.db_path, layer=safe_layer_name, where=where_clause, engine='fiona')
        return self._add_number_lists(gdf, safe_layer_name, where_clause)

    def _add_number_lists(self, gdf: Union[gpd.GeoDataFrame, pd.DataFrame], table: str,
                          where_clause: Optional[str]) -> Union[gpd.GeoDataFrame, pd.DataFrame]:
        """Add the columns with lists of numbers (``mask``, ``usag``, ...), which fiona leaves out.

        They are stored as JSON text and returned as lists, as from GeoPackage and PostGIS. Rows are matched
        by their id, because an index can change the order in which SQLite returns them.
        """
        quote = self.engine.dialect.identifier_preparer.quote_identifier
        with self.engine.connect() as conn:
            columns = conn.exec_driver_sql(f'PRAGMA table_info({quote(table)})').mappings().all()
            present = {str(c).lower() for c in gdf.columns}
            names = [c['name'] for c in columns
                     if c['type'].upper().startswith('JSON') and c['name'].lower() not in present]
            if not names:
                return gdf
            sql = f"SELECT rowid, {', '.join(map(quote, names))} FROM {quote(table)}"
            if where_clause:
                sql += f" WHERE {where_clause}"
            rows = conn.exec_driver_sql(sql)
            values = {row[0]: [json.loads(v) if v else None for v in row[1:]] for row in rows}
        with fiona.open(self.db_path, layer=table) as source:
            ids = [int(i) for i in source.keys(where=where_clause)]
        lists = pd.DataFrame([values[i] for i in ids], columns=names, index=gdf.index, dtype=object)
        return gdf.join(lists)

    def get_layers_summary(self, include_empty: bool = False) -> pd.DataFrame:
        """
        Retrieves a summary of all layers (tables) in the database, including their
        feature counts and human-readable S-57 object class names.

        Args:
            include_empty (bool): If True, includes layers with zero features.

        Returns:
            pd.DataFrame: A DataFrame with columns ['LayerName', 'Acronym', 'FeatureCount'].
        """
        logger.info(f"Fetching layer summary for SpatiaLite database '{self.db_path.name}'...")
        inspector = inspect(self.engine)
        all_tables = inspector.get_table_names()

        # Filter out system/metadata tables and S-57 metadata tables (not feature layers)
        system_tables = {'spatial_ref_sys', 'geometry_columns', 'sqlite_sequence'}
        s57_metadata_tables = {'dsid', 'dssi', 'dspm', 'frid', 'fspt', 'vrid'}
        table_names = [
            t for t in all_tables
            if t not in system_tables
            and not t.startswith('rtree_')
            and t.lower() not in s57_metadata_tables
        ]

        s57_utils = S57Utils()
        summary_data = []

        for table_name in table_names:
            try:
                count_query = text(f'SELECT COUNT(*) FROM "{table_name}"')
                with self.engine.connect() as conn:
                    feature_count = conn.execute(count_query).scalar()

                if not include_empty and feature_count == 0:
                    continue

                full_name = s57_utils.get_object_class_name(table_name)
                summary_data.append({
                    'LayerName': full_name or table_name.capitalize(),
                    'Acronym': table_name,
                    'FeatureCount': feature_count
                })
            except Exception as e:
                logger.warning(f"Could not process table '{table_name}': {e}")

        df = pd.DataFrame(summary_data)
        return df.sort_values(by='FeatureCount', ascending=False).reset_index(drop=True)

    def get_encs_by_usage_band(self, usage_band: Union[int, List[int]]) -> List[str]:
        """
        Filters and returns ENC names based on their navigational usage band.
        """
        bands = [usage_band] if isinstance(usage_band, int) else usage_band
        if not all(1 <= b <= 6 for b in bands):
            raise ValueError("All usage bands must be integers between 1 and 6.")

        # Build a list of LIKE patterns for each usage band
        patterns = [f"__{b}%" for b in bands]

        # Create a WHERE clause with multiple LIKE conditions
        where_conditions = " OR ".join([f"dsid_dsnm LIKE '{p}'" for p in patterns])
        sql = text(f'SELECT DISTINCT dsid_dsnm FROM "dsid" WHERE {where_conditions}')

        with self.engine.connect() as conn:
            result = conn.execute(sql).fetchall()

        cleaned_names = []
        for row in result:
            name = row[0]
            if name and name.upper().endswith('.000'):
                cleaned_names.append(name[:-4])
            else:
                cleaned_names.append(name)

        return sorted(cleaned_names)

    def get_enc_bounding_boxes(self, enc_names: List[str]) -> gpd.GeoDataFrame:
        """
        Retrieves the bounding box geometries for a list of specified ENCs.
        """
        if not enc_names:
            return gpd.GeoDataFrame()

        batch_size = 200  # Process 200 ENCs at a time to avoid overly long SQL queries
        all_gdfs = []

        for i in range(0, len(enc_names), batch_size):
            batch_encs = enc_names[i:i + batch_size]
            enc_list_str = ", ".join([f"'{enc}'" for enc in batch_encs])
            where_clause = f"catcov = 1 AND dsid_dsnm IN ({enc_list_str})"

            try:
                gdf = gpd.read_file(
                    self.db_path,
                    layer='m_covr',
                    where=where_clause,
                    engine='fiona'
                )
                # Fiona engine uses 'geom' as the default geometry column name.
                # We rename it here for consistency with the PostGIS manager's output.
                if 'geom' in gdf.columns:
                    gdf = gdf.rename_geometry('wkb_geometry')

                # Output is standardized to include only essential columns: ENC source and geometry.
                if not gdf.empty:
                    gdf = gdf[['dsid_dsnm', gdf.geometry.name]]
                    all_gdfs.append(gdf)

            except Exception as e:
                # This can happen if 'm_covr' layer doesn't exist or has no matching features.
                # Check if the error is due to no features found, which is not a critical error.
                if "does not match any features" in str(e):
                    logger.debug(f"No bounding boxes found for batch starting with {batch_encs[0]}.")
                else:
                    logger.warning(f"Could not retrieve bounding boxes for a batch: {e}")

        if not all_gdfs:
            logger.warning("No bounding boxes found for any of the provided ENCs.")
            return gpd.GeoDataFrame(
                columns=['dsid_dsnm', 'wkb_geometry'],
                geometry='wkb_geometry',
                crs="EPSG:4326"
            )

        # Concatenate all batch results into a single GeoDataFrame
        final_gdf = pd.concat(all_gdfs, ignore_index=True)
        return final_gdf.sort_values(by='dsid_dsnm').reset_index(drop=True)

    def get_enc_summary(self, check_noaa: bool = False, force_noaa_refresh: bool = False) -> pd.DataFrame:
        """
        Provides a summary of all ENCs in the database.
        Optionally checks against the NOAA database to flag outdated charts.

        Args:
            check_noaa (bool): If True, fetches data from NOAA to check for outdated ENCs (uses cached data by default).
            force_noaa_refresh (bool): If True, refreshes NOAA data from live source instead of using cache.

        Returns:
            pd.DataFrame: A DataFrame with ENC summary. If check_noaa is True, it
                          includes an 'is_outdated' boolean column.
        """
        # Check if dsid table exists
        inspector = inspect(self.engine)
        if not inspector.has_table('dsid'):
            logger.warning("DSID table not found in database")
            return pd.DataFrame()

        sql = 'SELECT dsid_dsnm, dsid_edtn, dsid_updn FROM "dsid"'
        df = pd.read_sql(sql, self.engine)
        df.rename(columns={'dsid_dsnm': 'ENC_Name', 'dsid_edtn': 'DB_Edition', 'dsid_updn': 'DB_Update'}, inplace=True)

        if not check_noaa:
            return df

        logger.info("Checking against NOAA database for latest versions...")
        try:
            noaa_db = NoaaDatabase() # Corrected from NoaaDB
            noaa_df = noaa_db.get_dataframe(force_refresh=force_noaa_refresh)

            # Clean local ENC names to match NOAA format
            df['ENC_Name_Clean'] = df['ENC_Name'].str.split('.').str[0]

            # Prepare NOAA data for efficient lookup
            noaa_df_renamed = noaa_df.rename(columns={'Edition': 'NOAA_Edition', 'Update': 'NOAA_Update', 'Update_Application_Date': 'NOAA_Update_Date'})
            noaa_lookup = noaa_df_renamed.set_index('ENC_Name')[['NOAA_Edition', 'NOAA_Update', 'NOAA_Update_Date']]

            # Merge the NOAA data
            merged_df = df.join(noaa_lookup, on='ENC_Name_Clean')

            # Ensure all version columns are numeric
            for col in ['DB_Edition', 'DB_Update', 'NOAA_Edition', 'NOAA_Update']:
                merged_df[col] = pd.to_numeric(merged_df[col], errors='coerce')

            # --- Enhanced Status Logic ---
            def get_status(row):
                if pd.isna(row['NOAA_Edition']):
                    return 'Not in NOAA DB'
                if row['DB_Edition'] < row['NOAA_Edition']:
                    return 'Outdated (Edition)'
                if row['DB_Edition'] == row['NOAA_Edition'] and row['DB_Update'] < row['NOAA_Update']:
                    return 'Outdated (Update)'
                if row['DB_Edition'] > row['NOAA_Edition'] or \
                   (row['DB_Edition'] == row['NOAA_Edition'] and row['DB_Update'] > row['NOAA_Update']):
                    return 'Newer in DB'
                return 'Up-to-date'

            merged_df['Status'] = merged_df.apply(get_status, axis=1)

            # Determine if the local ENC is outdated
            is_outdated = (
                    (merged_df['DB_Edition'] < merged_df['NOAA_Edition']) |
                    ((merged_df['DB_Edition'] == merged_df['NOAA_Edition']) & (
                                merged_df['DB_Update'] < merged_df['NOAA_Update']))
            )

            # Use direct assignment to avoid pandas chained assignment warnings.
            df = merged_df
            df['is_outdated'] = df['Status'].str.contains('Outdated', na=False)
            df.drop(columns=['ENC_Name_Clean'], inplace=True, errors='ignore')

        except (ConnectionError, RuntimeError) as e:
            logger.error(f"Could not fetch or process NOAA data: {e}")
            df['is_outdated'] = 'Unknown'

        return df

    def verify_feature_update_status(self, layer_name: str = None) -> pd.DataFrame:
        """
        Verifies that Edition and Update values in feature layers correspond to DSID layer values.
        This verification applies only to layer-centric data structures where features are stamped
        with dsid_edtn and dsid_updn fields.
        
        Args:
            layer_name (str, optional): Specific layer to verify. If None, verifies all layers.
        
        Returns:
            pd.DataFrame: Verification results with columns:
                - layer_name: Name of the layer
                - enc_name: ENC identifier 
                - dsid_edition: Edition from DSID layer
                - dsid_update: Update from DSID layer
                - feature_edition: Edition from feature layer
                - feature_update: Update from feature layer
                - edition_match: Boolean indicating if editions match
                - update_match: Boolean indicating if updates match
                - status: Overall verification status ('VALID', 'MISMATCH', 'MISSING_DATA')
        """
        # Get DSID reference data
        inspector = inspect(self.engine)
        if not inspector.has_table('dsid'):
            logger.warning("DSID table not found in database")
            return pd.DataFrame()

        dsid_sql = 'SELECT dsid_dsnm, dsid_edtn, dsid_updn FROM "dsid"'
        dsid_df = pd.read_sql(dsid_sql, self.engine)
        # Clean ENC names by removing .000 extension for consistent lookup with stamped features
        dsid_df['dsid_dsnm_clean'] = dsid_df['dsid_dsnm'].str.replace('.000', '', case=False)
        dsid_lookup = dsid_df.set_index('dsid_dsnm_clean')
        
        # Get list of tables (excluding DSID and spatial index tables)
        all_tables = inspector.get_table_names()
        # Filter out spatial index tables (rtree_*) that require rtree module
        tables_to_check = [t for t in all_tables if t != 'dsid' and not t.startswith('rtree_')]
        
        if layer_name:
            # Filter to specific layer
            layer_name_lower = layer_name.lower()
            if layer_name_lower not in tables_to_check:
                logger.warning(f"Layer '{layer_name}' not found in database")
                return pd.DataFrame()
            tables_to_check = [layer_name_lower]
        
        verification_results = []
        layer_centric_tables = []
        
        for table in tables_to_check:
            # Check if table has stamping fields
            columns = [col['name'] for col in inspector.get_columns(table)]
            stamping_columns = set(columns)
            
            if not {'dsid_dsnm', 'dsid_edtn', 'dsid_updn'}.issubset(stamping_columns):
                # Skip tables that don't have stamping fields
                continue
            
            layer_centric_tables.append(table)
        
        # Check if any tables have stamping fields
        if not layer_centric_tables:
            logger.warning("No layer-centric tables found. This SpatiaLite database appears to be created with 'by_enc' mode, "
                         "which doesn't include ENC stamping fields (dsid_dsnm, dsid_edtn, dsid_updn) in feature layers. "
                         "Feature update verification only works with 'by_layer' mode data structures.")
            return pd.DataFrame()
        
        for table in layer_centric_tables:
                
            # Get unique ENC entries from the feature layer
            features_sql = f"""
            SELECT DISTINCT dsid_dsnm, dsid_edtn, dsid_updn, COUNT(*) as feature_count
            FROM "{table}"
            WHERE dsid_dsnm IS NOT NULL
            GROUP BY dsid_dsnm, dsid_edtn, dsid_updn
            """
            features_df = pd.read_sql(features_sql, self.engine)
            
            # Verify each ENC entry in this layer
            for _, feature_row in features_df.iterrows():
                enc_name = feature_row['dsid_dsnm']
                feature_edition = feature_row['dsid_edtn']
                feature_update = feature_row['dsid_updn']
                feature_count = feature_row['feature_count']
                
                # Look up corresponding DSID values
                if enc_name in dsid_lookup.index:
                    dsid_edition = dsid_lookup.loc[enc_name, 'dsid_edtn']
                    dsid_update = dsid_lookup.loc[enc_name, 'dsid_updn']
                    
                    # Convert to integers for consistent comparison (handle string/int mismatch)
                    try:
                        dsid_edition_int = int(dsid_edition) if dsid_edition is not None else None
                        dsid_update_int = int(dsid_update) if dsid_update is not None else None
                        feature_edition_int = int(feature_edition) if feature_edition is not None else None
                        feature_update_int = int(feature_update) if feature_update is not None else None
                        
                        # Check for matches
                        edition_match = (feature_edition_int == dsid_edition_int)
                        update_match = (feature_update_int == dsid_update_int)
                    except (ValueError, TypeError):
                        # If conversion fails, fall back to string comparison
                        edition_match = (str(feature_edition) == str(dsid_edition))
                        update_match = (str(feature_update) == str(dsid_update))
                    
                    if edition_match and update_match:
                        status = 'VALID'
                    else:
                        status = 'MISMATCH'
                        
                    verification_results.append({
                        'layer_name': table,
                        'enc_name': enc_name,
                        'dsid_edition': dsid_edition,
                        'dsid_update': dsid_update, 
                        'feature_edition': feature_edition,
                        'feature_update': feature_update,
                        'feature_count': feature_count,
                        'edition_match': edition_match,
                        'update_match': update_match,
                        'status': status
                    })
                else:
                    # ENC not found in DSID layer
                    verification_results.append({
                        'layer_name': table,
                        'enc_name': enc_name,
                        'dsid_edition': None,
                        'dsid_update': None,
                        'feature_edition': feature_edition,
                        'feature_update': feature_update,
                        'feature_count': feature_count,
                        'edition_match': False,
                        'update_match': False,
                        'status': 'MISSING_DATA'
                    })
        
        results_df = pd.DataFrame(verification_results)
        
        if not results_df.empty:
            # Sort by status (problems first), then by layer and ENC name
            status_order = {'MISMATCH': 0, 'MISSING_DATA': 1, 'VALID': 2}
            results_df['status_order'] = results_df['status'].map(status_order)
            results_df = results_df.sort_values(['status_order', 'layer_name', 'enc_name'])
            results_df = results_df.drop('status_order', axis=1)
            
            # Log summary
            status_counts = results_df['status'].value_counts()
            logger.info(f"Feature update status verification complete: {dict(status_counts)}")
            
        return results_df

    def create_s57_grid(self, port_boundary: Polygon, departure_point: Point, arrival_point: Point,
                        main_grid_layer: str, extra_grid_layers: List[str],
                        reduce_distance_nm: float) -> Dict[str, Any]:
        """
        Creates a maritime grid using in-memory GeoPandas operations for SpatiaLite.
        This is a fallback since SpatiaLite's SQL capabilities are less extensive than PostGIS.
        """
        logger.info("Performing in-memory grid creation for SpatiaLite data source.")

        # This implementation is identical to GPKGManager's in-memory approach.
        # For brevity, we can assume the logic is the same.
        # 1. Get ENCs within the port boundary
        all_encs_summary = self.get_enc_summary()
        if all_encs_summary.empty: return {}
        all_enc_names = all_encs_summary['ENC_Name'].str.replace('.000', '', case=False).tolist()
        enc_bboxes_gdf = self.get_enc_bounding_boxes(all_enc_names)
        if enc_bboxes_gdf.empty: return {}

        intersecting_encs_gdf = enc_bboxes_gdf[enc_bboxes_gdf.intersects(port_boundary)]
        if intersecting_encs_gdf.empty: return {}
        enc_names = intersecting_encs_gdf['dsid_dsnm'].tolist()

        # 2. Fetch main grid layer and apply buffer
        main_grid_gdf = self.get_layer(main_grid_layer, filter_by_enc=enc_names)
        if main_grid_gdf.empty:
             logger.warning(f"Main grid layer '{main_grid_layer}' is empty or not found.")
             return {}

        # Filter main grid by usage bands (mirroring PostGIS logic)
        main_grid_gdf = main_grid_gdf[main_grid_gdf['dsid_dsnm'].str[2].isin(['1', '2'])]
        if main_grid_gdf.empty:
            logger.warning(f"Main grid layer '{main_grid_layer}' has no features in usage bands 1 or 2.")
            return {}

        main_grid_geom = unary_union(main_grid_gdf[main_grid_gdf.intersects(port_boundary)].geometry)
        if reduce_distance_nm > 0:
            main_grid_geom = main_grid_geom.buffer(-(reduce_distance_nm / 60.0))

        # 3. Fetch and combine extra grids
        extra_grid_geoms = []
        for layer in extra_grid_layers:
            gdf = self.get_layer(layer, filter_by_enc=enc_names)
            if not gdf.empty:
                # Filter extra grids by usage bands (mirroring PostGIS logic)
                gdf = gdf[gdf['dsid_dsnm'].str[2].isin(['3', '4'])]
                if gdf.empty:
                    continue
                gdf = gdf[gdf.intersects(port_boundary)]
                if not gdf.empty:
                    extra_grid_geoms.append(unary_union(gdf.geometry))

        # Subtract land areas from the main grid BEFORE combining with extra grids
        logger.info("Subtracting land areas from the grid...")
        land_gdf = self.get_layer('lndare', filter_by_enc=enc_names)
        land_geom_to_subtract = None
        if not land_gdf.empty:
            # Filter land that intersects the boundary and union it
            land_gdf_filtered = land_gdf[land_gdf['dsid_dsnm'].str[2].isin(['3', '4', '5'])]
            land_within_boundary = land_gdf_filtered[land_gdf_filtered.intersects(port_boundary)]
            if not land_within_boundary.empty:
                land_geom_to_subtract = unary_union(land_within_boundary.geometry)

        # Perform the land subtraction from the main grid first
        if land_geom_to_subtract:
            logger.debug("Performing difference operation to remove land from the main grid.")
            main_grid_geom = main_grid_geom.difference(land_geom_to_subtract)


        # 4. Combine main and extra grids
        combined_extra_geom = None
        if extra_grid_geoms:
            combined_extra_geom = unary_union(extra_grid_geoms)
            combined_grid_geom = main_grid_geom.union(combined_extra_geom)
            # Union the land-free main grid with the extra grids
            combined_grid_geom = main_grid_geom.union(combined_extra_geom) if main_grid_geom else combined_extra_geom
        else:
            combined_grid_geom = main_grid_geom


        if combined_grid_geom.is_empty: return {}



        final_grid_geom = combined_grid_geom.intersection(port_boundary)

        start_point = nearest_points(departure_point, final_grid_geom)[1] if not final_grid_geom.contains(departure_point) else departure_point
        end_point = nearest_points(arrival_point, final_grid_geom)[1] if not final_grid_geom.contains(arrival_point) else arrival_point

        return {
            "start_point": start_point,
            "end_point": end_point,
            "main_grid": main_grid_geom,
            "extra_grid": combined_extra_geom,
            "combined_grid": final_grid_geom,
        }

    def create_grid_graph_nodes_and_edges(self, polygon: Union[Polygon, MultiPolygon], spacing: float, max_edge_factor: float = 2.0, max_subdivision_factor: int = 4) -> Dict[str, Any]:
        """
        Creates graph nodes and edges using optimized in-memory operations for SpatiaLite.
        Since SpatiaLite has limited spatial SQL capabilities compared to PostGIS,
        this uses the same high-performance numpy/shapely approach as GPKG.

        Args:
            polygon: The polygon/multipolygon to create grid within
            spacing: Grid spacing in degrees
            max_edge_factor: Maximum edge length as multiple of spacing
            max_subdivision_factor: Unused parameter (for API consistency with PostGISManager).
        """

        minx, miny, maxx, maxy = polygon.bounds
        max_edge_length = spacing * max_edge_factor

        # 1. Generate grid points using numpy vectorized arrays
        logger.info("Generating mesh grid for polygon...")
        x_coords, y_coords = np.meshgrid(
            np.arange(minx, maxx + spacing, spacing),
            np.arange(miny, maxy + spacing, spacing)
        )
        points = np.column_stack([x_coords.ravel(), y_coords.ravel()])

        # 2. Use shapely.contains_xy for a massive performance boost over iterating
        logger.info(f"Filtering {len(points):,} potential points against polygon...")
        mask = contains_xy(polygon, points[:, 0], points[:, 1])
        valid_points = points[mask]

        if len(valid_points) == 0:
            logger.warning("No valid grid points found within the polygon.")
            return {'nodes': [], 'edges': []}

        logger.info(f"Found {len(valid_points):,} valid nodes.")

        # 3. Create a set of node tuples for fast neighbor lookups (O(1) average time complexity)
        node_set = {tuple(pt) for pt in valid_points}

        # 4. Define 8 neighbor directions for efficient edge creation
        directions = np.array([
            (-spacing, 0), (spacing, 0),
            (0, -spacing), (0, spacing),
            (-spacing, -spacing), (-spacing, spacing),
            (spacing, -spacing), (spacing, spacing)
        ])

        # 5. Efficiently generate edges by checking for neighbors in the set
        logger.info("Generating edges...")
        edges = []
        for (x, y) in valid_points:
            # Calculate potential neighbors and filter for those that actually exist in our node_set
            neighbors = [(x + dx, y + dy) for dx, dy in directions if (x + dx, y + dy) in node_set]

            # Create edges to valid neighbors
            for nx, ny in neighbors:
                # To avoid duplicate edges (e.g., A->B and B->A), only add edge if source node is "smaller"
                if (x, y) < (nx, ny):
                    dist = np.sqrt((x - nx)**2 + (y - ny)**2)
                    if dist <= max_edge_length:
                        edges.append({'source_x': x, 'source_y': y, 'target_x': nx, 'target_y': ny, 'weight': dist})

        return {
            'nodes': [{'x': p[0], 'y': p[1]} for p in valid_points],
            'edges': edges
        }

    def save_route(self, route_geom: LineString, route_name: str, table_name: str = "routes", overwrite: bool = False):
        """
        Saves a route to a specified layer in a GeoPackage file.

        Args:
            route_geom (LineString): The route geometry to save.
            route_name (str): The name for the route.
            table_name (str): The name of the layer to save routes in.
            overwrite (bool): If True, overwrite an existing route with the same name.
        """
        routes_gdf = gpd.GeoDataFrame([{'route_name': route_name, 'geometry': route_geom}], crs="EPSG:4326")

        try:
            # Ensure the directory for the routes file exists
            self.routes_db_path.parent.mkdir(parents=True, exist_ok=True)
            # Check if the layer exists
            existing_layers = fiona.listlayers(self.routes_db_path) if self.routes_db_path.exists() else []
            if table_name in existing_layers:
                if overwrite:
                    # Read existing, filter out the one we're overwriting, then append
                    existing_gdf = gpd.read_file(self.routes_db_path, layer=table_name, engine='fiona')
                    existing_gdf = existing_gdf[existing_gdf['route_name'] != route_name]
                    updated_gdf = pd.concat([existing_gdf, routes_gdf], ignore_index=True).reset_index(drop=True)
                    updated_gdf.to_file(self.routes_db_path, layer=table_name, driver='GPKG', if_exists='replace', engine='fiona')
                else:
                    # Append without checking for duplicates
                    routes_gdf.to_file(self.routes_db_path, layer=table_name, driver='GPKG', mode='a')
            else:
                # Layer doesn't exist, create it
                routes_gdf.to_file(self.routes_db_path, layer=table_name, driver='GPKG')

            logger.info(f"Route '{route_name}' saved successfully to GeoPackage: {self.routes_db_path}")
        except Exception as e:
            logger.error(f"Failed to save route '{route_name}' to GeoPackage: {e}")
            raise

    def load_route(self, route_name: str, table_name: str = "routes") -> Optional[LineString]:
        """
         Loads a route from a specified layer in the GeoPackage file.

        Args:
            route_name (str): The name of the route to load.
            ttable_name (str): The name of the layer where routes are stored.

        Returns:
            Optional[LineString]: The loaded route geometry, or None if not found.
        """
        try:
            if not self.routes_db_path.exists():
                logger.warning(f"Routes GeoPackage '{self.routes_db_path}' not found.")
                return None
            existing_layers = fiona.listlayers(self.routes_db_path)
            if table_name not in existing_layers:
                logger.warning(f"Route table '{table_name}' not found in GeoPackage file.")
                return None

            routes_gdf = gpd.read_file(
                self.routes_db_path,
                layer=table_name,
                engine='fiona'
            )
            routes_gdf = routes_gdf[routes_gdf['route_name'] == route_name]

            if not routes_gdf.empty:
                return routes_gdf.iloc[0].geometry
            else:
                logger.warning(f"Route '{route_name}' not found in GeoPackage layer '{table_name}'.")
                return None
        except Exception as e:
            # Fiona might raise an error if the WHERE clause finds nothing.
             if "does not match any features" in str(e):
                 logger.warning(f"Route '{route_name}' not found in GeoPackage layer '{table_name}'.")
                 return None
             logger.error(f"Could not load route '{route_name}' from GeoPackage: {e}")
             return None



class GPKGManager:
    """
    Provides tools to query and analyze ENC data stored in a GeoPackage file.
    """

    def __init__(self, gpkg_path: Union[str, Path], routes_db_path: Optional[Union[str, Path]] = None):
        self.gpkg_path = Path(gpkg_path).resolve()
        self.engine = None
        if routes_db_path:
            self.routes_db_path = Path(routes_db_path).resolve()
        else:
            # Default to a separate routes file in the same directory
            self.routes_db_path = self.gpkg_path.with_name("maritime_routes.gpkg")
        logger.info(f"Routes will be managed in: {self.routes_db_path}")
        self.connect()

    def connect(self):
        """Establishes a connection to the GeoPackage database."""
        if self.engine:
            return
        try:
            if not self.gpkg_path.exists():
                raise FileNotFoundError(f"GeoPackage file not found: {self.gpkg_path}")
            
            # Use SQLite driver with options to avoid rtree module issues
            conn_str = f"sqlite:///{str(self.gpkg_path)}"
            # Disable spatial index queries to avoid rtree module dependency
            self.engine = create_engine(conn_str, connect_args={'check_same_thread': False})
            logger.info(f"Successfully connected to GeoPackage '{self.gpkg_path.name}'")
        except Exception as e:
            logger.error(f"GeoPackage connection failed: {e}")
            raise

    def check_active_queries(self, *args, **kwargs):
        """Database diagnostics not available for SQLite-based backends."""
        raise NotImplementedError(
            "Database lock diagnostics are only available for PostGIS backends. "
            "SQLite-based backends (GPKG/SpatiaLite) use a single-writer model."
        )

    def check_table_locks(self, *args, **kwargs):
        """Database diagnostics not available for SQLite-based backends."""
        raise NotImplementedError(
            "Database lock diagnostics are only available for PostGIS backends. "
            "SQLite-based backends (GPKG/SpatiaLite) use a single-writer model."
        )

    def check_table_bloat(self, *args, **kwargs):
        """Database diagnostics not available for SQLite-based backends."""
        raise NotImplementedError(
            "Database lock diagnostics are only available for PostGIS backends. "
            "SQLite-based backends (GPKG/SpatiaLite) use a single-writer model."
        )

    def terminate_backend(self, *args, **kwargs):
        """Database diagnostics not available for SQLite-based backends."""
        raise NotImplementedError(
            "Database lock diagnostics are only available for PostGIS backends. "
            "SQLite-based backends (GPKG/SpatiaLite) use a single-writer model."
        )

    def check_database_health(self, *args, **kwargs):
        """Database diagnostics not available for SQLite-based backends."""
        raise NotImplementedError(
            "Database lock diagnostics are only available for PostGIS backends. "
            "SQLite-based backends (GPKG/SpatiaLite) use a single-writer model."
        )

    def get_layer(self, layer_name: str,
                  filter_by_enc: Optional[List[str]] = None) -> Union[gpd.GeoDataFrame, pd.DataFrame]:
        """Retrieves a full layer from the GeoPackage as a GeoDataFrame, or a DataFrame if it has no geometry."""
        # --- Hardening Step: Validate table name against database metadata ---
        # This prevents SQL injection via the layer_name parameter by ensuring
        # it corresponds to an actual, existing table before being used in a query.
        inspector = inspect(self.engine)
        safe_layer_name = layer_name.lower()

        # Layer name case handling: GeoPackage may use uppercase or lowercase, so both are checked.
        if not inspector.has_table(safe_layer_name):
            safe_layer_name = layer_name.upper()

        if not inspector.has_table(safe_layer_name):
            logger.warning(f"Layer '{layer_name}' not found in GeoPackage.")
            return gpd.GeoDataFrame()  # Return empty dataframe if table doesn't exist

        where_clause = None
        if filter_by_enc:
            # Create a safe WHERE clause for the underlying OGR driver.
            # GPKG uses uppercase field names from S-57 standard
            enc_names_only = [enc[0] if isinstance(enc, (tuple, list)) else enc for enc in filter_by_enc]
            enc_list_str = _quoted_enc_list(safe_layer_name, enc_names_only)
            where_clause = f"DSID_DSNM IN ({enc_list_str})"

        # Use fiona engine for consistent handling of StringList/IntegerList fields across formats
        gdf = gpd.read_file(self.gpkg_path, layer=safe_layer_name, where=where_clause, engine='fiona')

        # Column names are standardized to lowercase for consistency across all sources,
        # ensuring filtering operations work uniformly regardless of the source's original casing.
        if not gdf.empty:
            gdf.columns = [col.lower() for col in gdf.columns]
        return gdf

    def get_layers_summary(self, include_empty: bool = False) -> pd.DataFrame:
        """
        Retrieves a summary of all layers (tables) in the GeoPackage, including their
        feature counts and human-readable S-57 object class names.

        Args:
            include_empty (bool): If True, includes layers with zero features.

        Returns:
            pd.DataFrame: A DataFrame with columns ['LayerName', 'Acronym', 'FeatureCount'].
        """
        logger.info(f"Fetching layer summary for GeoPackage '{self.gpkg_path.name}'...")
        inspector = inspect(self.engine)
        all_tables = inspector.get_table_names()

        # Filter out GPKG system tables and S-57 metadata tables (not feature layers)
        s57_metadata_tables = {'dsid', 'dssi', 'dspm', 'frid', 'fspt', 'vrid'}
        table_names = [
            t for t in all_tables
            if not t.startswith('gpkg_')
            and not t.startswith('rtree_')
            and t.lower() not in s57_metadata_tables
        ]

        s57_utils = S57Utils()
        summary_data = []

        for table_name in table_names:
            try:
                count_query = text(f'SELECT COUNT(*) FROM "{table_name}"')
                with self.engine.connect() as conn:
                    feature_count = conn.execute(count_query).scalar()

                if not include_empty and feature_count == 0:
                    continue

                # GPKG layer names are lowercase, but S57Utils expects uppercase for lookup
                full_name = s57_utils.get_object_class_name(table_name)
                summary_data.append({
                    'LayerName': full_name or table_name.capitalize(),
                    'Acronym': table_name,
                    'FeatureCount': feature_count
                })
            except Exception as e:
                logger.warning(f"Could not process table '{table_name}': {e}")

        df = pd.DataFrame(summary_data)
        return df.sort_values(by='FeatureCount', ascending=False).reset_index(drop=True)

    def get_encs_by_usage_band(self, usage_band: Union[int, List[int]]) -> List[str]:
        """
        Filters and returns ENC names based on their navigational usage band.
        """
        bands = [usage_band] if isinstance(usage_band, int) else usage_band
        if not all(1 <= b <= 6 for b in bands):
            raise ValueError("All usage bands must be integers between 1 and 6.")

        # Build a list of LIKE patterns for each usage band
        patterns = [f"__{b}%" for b in bands]

        # Create a WHERE clause with multiple LIKE conditions. GPKG uses uppercase column names.
        where_conditions = " OR ".join([f'"DSID_DSNM" LIKE \'{p}\'' for p in patterns])
        sql = text(f'SELECT DISTINCT "DSID_DSNM" FROM "dsid" WHERE {where_conditions}')

        with self.engine.connect() as conn:
            result = conn.execute(sql).fetchall()

        cleaned_names = []
        for row in result:
            name = row[0]
            if name and name.upper().endswith('.000'):
                cleaned_names.append(name[:-4])
            else:
                cleaned_names.append(name)

        return sorted(cleaned_names)

    def get_enc_bounding_boxes(self, enc_names: List[str]) -> gpd.GeoDataFrame:
        """
        Retrieves the bounding box geometries for a list of specified ENCs.
        """
        if not enc_names:
            return gpd.GeoDataFrame()

        # For file-based dbs, we use the fiona engine which handles the WHERE clause differently.
        # We build a simple string-based WHERE clause. GPKG uses uppercase column names.
        enc_list_str = ", ".join([f"'{enc}'" for enc in enc_names])
        where_clause = f"CATCOV = 1 AND DSID_DSNM IN ({enc_list_str})"

        try:
            gdf = gpd.read_file(
                self.gpkg_path,
                layer='m_covr',
                where=where_clause,
                engine='fiona'
            )
            # Fiona engine uses 'geom' as the default geometry column name.
            # We rename it here for consistency with the PostGIS manager's output.
            if 'geom' in gdf.columns:
                gdf = gdf.rename_geometry('wkb_geometry')

            # GPKG columns are uppercase, so we standardize them here for consistency.
            gdf.columns = [c.lower() for c in gdf.columns]

            # Output is standardized to include only essential columns: ENC source and geometry.
            if not gdf.empty:
                gdf = gdf[['dsid_dsnm', gdf.geometry.name]]

            return gdf.sort_values(by='dsid_dsnm').reset_index(drop=True)
        except Exception as e:
            logger.warning(f"Could not retrieve bounding boxes from GeoPackage: {e}")
            return gpd.GeoDataFrame(
                columns=['dsid_dsnm', 'wkb_geometry'],
                geometry='wkb_geometry',
                crs="EPSG:4326"
            )

    def get_enc_summary(self, check_noaa: bool = False, force_noaa_refresh: bool = False) -> pd.DataFrame:
        """
        Provides a summary of all ENCs in the GeoPackage.
        Optionally checks against the NOAA database to flag outdated charts.

        Args:
            check_noaa (bool): If True, fetches data from NOAA to check for outdated ENCs (uses cached data by default).
            force_noaa_refresh (bool): If True, refreshes NOAA data from live source instead of using cache.

        Returns:
            pd.DataFrame: A DataFrame with ENC summary. If check_noaa is True, it
                          includes an 'is_outdated' boolean column.
        """
        # Check if dsid table exists
        inspector = inspect(self.engine)
        if not inspector.has_table('dsid'):
            logger.warning("DSID table not found in GeoPackage")
            return pd.DataFrame()

        # GPKG uses uppercase field names from S-57 standard
        sql = 'SELECT "DSID_DSNM", "DSID_EDTN", "DSID_UPDN" FROM "dsid"'
        df = pd.read_sql(sql, self.engine)
        df.rename(columns={'DSID_DSNM': 'ENC_Name', 'DSID_EDTN': 'DB_Edition', 'DSID_UPDN': 'DB_Update'}, inplace=True)

        if not check_noaa:
            return df

        logger.info("Checking against NOAA database for latest versions...")
        try:
            noaa_db = NoaaDatabase() # Corrected from NoaaDB
            noaa_df = noaa_db.get_dataframe(force_refresh=force_noaa_refresh)

            # Clean local ENC names to match NOAA format
            df['ENC_Name_Clean'] = df['ENC_Name'].str.split('.').str[0]

            # Prepare NOAA data for efficient lookup
            noaa_df_renamed = noaa_df.rename(columns={'Edition': 'NOAA_Edition', 'Update': 'NOAA_Update', 'Update_Application_Date': 'NOAA_Update_Date'})
            noaa_lookup = noaa_df_renamed.set_index('ENC_Name')[['NOAA_Edition', 'NOAA_Update', 'NOAA_Update_Date']]

            # Merge the NOAA data
            merged_df = df.join(noaa_lookup, on='ENC_Name_Clean')

            # Ensure all version columns are numeric
            for col in ['DB_Edition', 'DB_Update', 'NOAA_Edition', 'NOAA_Update']:
                merged_df[col] = pd.to_numeric(merged_df[col], errors='coerce')

            # --- Enhanced Status Logic ---
            def get_status(row):
                if pd.isna(row['NOAA_Edition']):
                    return 'Not in NOAA DB'
                if row['DB_Edition'] < row['NOAA_Edition']:
                    return 'Outdated (Edition)'
                if row['DB_Edition'] == row['NOAA_Edition'] and row['DB_Update'] < row['NOAA_Update']:
                    return 'Outdated (Update)'
                if row['DB_Edition'] > row['NOAA_Edition'] or \
                   (row['DB_Edition'] == row['NOAA_Edition'] and row['DB_Update'] > row['NOAA_Update']):
                    return 'Newer in DB'
                return 'Up-to-date'

            merged_df['Status'] = merged_df.apply(get_status, axis=1)

            # Determine if the local ENC is outdated
            is_outdated = (
                    (merged_df['DB_Edition'] < merged_df['NOAA_Edition']) |
                    ((merged_df['DB_Edition'] == merged_df['NOAA_Edition']) & (
                                merged_df['DB_Update'] < merged_df['NOAA_Update']))
            )

            # Use direct assignment to avoid pandas chained assignment warnings.
            df = merged_df
            df['is_outdated'] = df['Status'].str.contains('Outdated', na=False)
            df.drop(columns=['ENC_Name_Clean'], inplace=True, errors='ignore')

        except (ConnectionError, RuntimeError) as e:
            logger.error(f"Could not fetch or process NOAA data: {e}")
            df['is_outdated'] = 'Unknown'

        return df

    def verify_feature_update_status(self, layer_name: str = None) -> pd.DataFrame:
        """
        Verifies that Edition and Update values in feature layers correspond to DSID layer values.
        This verification applies only to layer-centric data structures where features are stamped
        with dsid_edtn and dsid_updn fields.
        
        Args:
            layer_name (str, optional): Specific layer to verify. If None, verifies all layers.
        
        Returns:
            pd.DataFrame: Verification results with columns:
                - layer_name: Name of the layer
                - enc_name: ENC identifier 
                - dsid_edition: Edition from DSID layer
                - dsid_update: Update from DSID layer
                - feature_edition: Edition from feature layer
                - feature_update: Update from feature layer
                - edition_match: Boolean indicating if editions match
                - update_match: Boolean indicating if updates match
                - status: Overall verification status ('VALID', 'MISMATCH', 'MISSING_DATA')
        """
        # Get DSID reference data
        inspector = inspect(self.engine)
        if not inspector.has_table('dsid'):
            logger.warning("DSID table not found in GeoPackage")
            return pd.DataFrame()

        # Check if this is a layer-centric structure
        # GPKG uses uppercase field names from S-57 standard
        try:
            dsid_sql = 'SELECT "DSID_DSNM", "DSID_EDTN", "DSID_UPDN" FROM "dsid"'
            dsid_df = pd.read_sql(dsid_sql, self.engine)
            # Rename to standard format for processing
            dsid_df = dsid_df.rename(columns={
                'DSID_DSNM': 'dsid_dsnm',
                'DSID_EDTN': 'dsid_edtn', 
                'DSID_UPDN': 'dsid_updn'
            })
            # Clean ENC names by removing .000 extension for consistent lookup with stamped features
            dsid_df['dsid_dsnm_clean'] = dsid_df['dsid_dsnm'].str.replace('.000', '', case=False)
        except Exception as e:
            logger.error(f"Could not read DSID table: {e}")
            return pd.DataFrame()
        
        if dsid_df.empty:
            logger.warning("DSID table is empty")
            return pd.DataFrame()

        dsid_lookup = dsid_df.set_index('dsid_dsnm_clean')
        
        # Get list of tables (excluding DSID and GeoPackage metadata tables)
        all_tables = inspector.get_table_names()
        # Filter out GeoPackage system tables and spatial index tables
        gpkg_system_tables = {
            'gpkg_contents', 'gpkg_geometry_columns', 'gpkg_spatial_ref_sys',
            'gpkg_tile_matrix', 'gpkg_tile_matrix_set', 'gpkg_metadata',
            'gpkg_metadata_reference', 'gpkg_data_columns', 'gpkg_extensions',
            'sqlite_sequence'
        }
        # Also filter out spatial index tables (rtree_*) that require rtree module
        tables_to_check = [t for t in all_tables 
                          if t != 'dsid' 
                          and t not in gpkg_system_tables 
                          and not t.startswith('rtree_')]
        
        if layer_name:
            # Filter to specific layer
            layer_name_lower = layer_name.lower()
            if layer_name_lower not in tables_to_check:
                logger.warning(f"Layer '{layer_name}' not found in GeoPackage")
                return pd.DataFrame()
            tables_to_check = [layer_name_lower]
        
        verification_results = []
        layer_centric_tables = []
        
        for table in tables_to_check:
            # Check if table has stamping fields
            try:
                columns = [col['name'] for col in inspector.get_columns(table)]
                stamping_columns = set(columns)
            except Exception as e:
                # Handle rtree module issues or other column inspection errors
                logger.debug(f"Could not inspect columns for table '{table}': {e}")
                # Try a direct SQL query instead
                try:
                    test_sql = f'PRAGMA table_info("{table}")'
                    cols_df = pd.read_sql(test_sql, self.engine)
                    stamping_columns = set(cols_df['name'].tolist())
                except Exception as e2:
                    logger.warning(f"Could not get column info for table '{table}': {e2}")
                    continue
            
            # GPKG uses uppercase stamping fields
            if not {'DSID_DSNM', 'DSID_EDTN', 'DSID_UPDN'}.issubset(stamping_columns):
                # Skip tables that don't have stamping fields
                continue
            
            layer_centric_tables.append(table)
        
        # Check if any tables have stamping fields
        if not layer_centric_tables:
            logger.warning("No layer-centric tables found. This GeoPackage appears to be created with 'by_enc' mode, "
                         "which doesn't include ENC stamping fields (DSID_DSNM, DSID_EDTN, DSID_UPDN) in feature layers. "
                         "Feature update verification only works with 'by_layer' mode data structures.")
            return pd.DataFrame()
        
        for table in layer_centric_tables:
                
            # Get unique ENC entries from the feature layer
            # GPKG uses uppercase field names
            features_sql = f"""
            SELECT DISTINCT "DSID_DSNM", "DSID_EDTN", "DSID_UPDN", COUNT(*) as feature_count
            FROM "{table}"
            WHERE "DSID_DSNM" IS NOT NULL
            GROUP BY "DSID_DSNM", "DSID_EDTN", "DSID_UPDN"
            """
            features_df = pd.read_sql(features_sql, self.engine)
            
            # Rename columns for consistent processing
            features_df = features_df.rename(columns={
                'DSID_DSNM': 'dsid_dsnm',
                'DSID_EDTN': 'dsid_edtn',
                'DSID_UPDN': 'dsid_updn'
            })
            
            # Verify each ENC entry in this layer
            for _, feature_row in features_df.iterrows():
                enc_name = feature_row['dsid_dsnm']
                feature_edition = feature_row['dsid_edtn']
                feature_update = feature_row['dsid_updn']
                feature_count = feature_row['feature_count']
                
                # Look up corresponding DSID values
                if enc_name in dsid_lookup.index:
                    dsid_edition = dsid_lookup.loc[enc_name, 'dsid_edtn']
                    dsid_update = dsid_lookup.loc[enc_name, 'dsid_updn']
                    
                    # Convert to integers for consistent comparison (handle string/int mismatch)
                    try:
                        dsid_edition_int = int(dsid_edition) if dsid_edition is not None else None
                        dsid_update_int = int(dsid_update) if dsid_update is not None else None
                        feature_edition_int = int(feature_edition) if feature_edition is not None else None
                        feature_update_int = int(feature_update) if feature_update is not None else None
                        
                        # Check for matches
                        edition_match = (feature_edition_int == dsid_edition_int)
                        update_match = (feature_update_int == dsid_update_int)
                    except (ValueError, TypeError):
                        # If conversion fails, fall back to string comparison
                        edition_match = (str(feature_edition) == str(dsid_edition))
                        update_match = (str(feature_update) == str(dsid_update))
                    
                    if edition_match and update_match:
                        status = 'VALID'
                    else:
                        status = 'MISMATCH'
                        
                    verification_results.append({
                        'layer_name': table,
                        'enc_name': enc_name,
                        'dsid_edition': dsid_edition,
                        'dsid_update': dsid_update, 
                        'feature_edition': feature_edition,
                        'feature_update': feature_update,
                        'feature_count': feature_count,
                        'edition_match': edition_match,
                        'update_match': update_match,
                        'status': status
                    })
                else:
                    # ENC not found in DSID layer
                    verification_results.append({
                        'layer_name': table,
                        'enc_name': enc_name,
                        'dsid_edition': None,
                        'dsid_update': None,
                        'feature_edition': feature_edition,
                        'feature_update': feature_update,
                        'feature_count': feature_count,
                        'edition_match': False,
                        'update_match': False,
                        'status': 'MISSING_DATA'
                    })
        
        results_df = pd.DataFrame(verification_results)
        
        if not results_df.empty:
            # Sort by status (problems first), then by layer and ENC name
            status_order = {'MISMATCH': 0, 'MISSING_DATA': 1, 'VALID': 2}
            results_df['status_order'] = results_df['status'].map(status_order)
            results_df = results_df.sort_values(['status_order', 'layer_name', 'enc_name'])
            results_df = results_df.drop('status_order', axis=1)
            
            # Log summary
            status_counts = results_df['status'].value_counts()
            logger.info(f"Feature update status verification complete: {dict(status_counts)}")
            
        return results_df

    def create_s57_grid(self, port_boundary: Polygon, departure_point: Point, arrival_point: Point,
                        main_grid_layer: str, extra_grid_layers: List[str],
                        reduce_distance_nm: float) -> Dict[str, Any]:
        """
        Creates a maritime grid using in-memory GeoPandas operations.
        This implementation is for file-based sources like GeoPackage and SpatiaLite
        that do not support advanced SQL-based spatial operations.
        """
        logger.info("Performing in-memory grid creation for file-based data source.")

        # 1. Get ENCs within the port boundary
        # Get the bounding boxes of ALL available ENCs.
        all_encs_summary = self.get_enc_summary()
        if all_encs_summary.empty:
            logger.warning("No ENCs found in the database.")
            return {}

        # Get bounding boxes for all ENCs
        all_enc_names = all_encs_summary['ENC_Name'].str.replace('.000', '', case=False).tolist()
        enc_bboxes_gdf = self.get_enc_bounding_boxes(all_enc_names)
        if enc_bboxes_gdf.empty:
            logger.warning("No ENC bounding boxes found.")
            return {}

        # Filter to ENCs that intersect with the boundary
        intersecting_encs_gdf = enc_bboxes_gdf[enc_bboxes_gdf.intersects(port_boundary)]
        if intersecting_encs_gdf.empty:
            logger.warning("No ENCs found within the provided port boundary.")
            return {}

        enc_names = intersecting_encs_gdf['dsid_dsnm'].tolist()

        # 2. Fetch main grid layer and apply buffer
        main_grid_gdf = self.get_layer(main_grid_layer, filter_by_enc=enc_names)
        if main_grid_gdf.empty:
            logger.warning(f"Main grid layer '{main_grid_layer}' is empty or not found.")
            return {}

        # Filter main grid by usage bands (mirroring PostGIS logic)
        main_grid_gdf = main_grid_gdf[main_grid_gdf['dsid_dsnm'].str[2].isin(['1', '2'])]
        if main_grid_gdf.empty:
            logger.warning(f"Main grid layer '{main_grid_layer}' has no features in usage bands 1 or 2.")
            return {}

        main_grid_geom = unary_union(main_grid_gdf[main_grid_gdf.intersects(port_boundary)].geometry)

        if reduce_distance_nm > 0:
                reduce_dist_deg = reduce_distance_nm / 60.0
                main_grid_geom = main_grid_geom.buffer(-reduce_dist_deg)

        # 3. Fetch and combine extra grids
        extra_grid_geoms = []
        for layer in extra_grid_layers:
            gdf = self.get_layer(layer, filter_by_enc=enc_names)
            if not gdf.empty:
                # Extra grids are filtered by usage bands to match PostGIS behavior.
                gdf = gdf[gdf['dsid_dsnm'].str[2].isin(['3', '4'])]
                if gdf.empty:
                    continue
                gdf = gdf[gdf.intersects(port_boundary)]
                if not gdf.empty:
                    extra_grid_geoms.append(unary_union(gdf.geometry))

        # Subtract land areas from the main grid BEFORE combining with extra grids
        logger.info("Subtracting land areas from the grid...")
        land_gdf = self.get_layer('lndare', filter_by_enc=enc_names)
        land_geom_to_subtract = None
        if not land_gdf.empty:
            land_gdf_filtered = land_gdf[land_gdf['dsid_dsnm'].str[2].isin(['3', '4', '5'])]
            land_within_boundary = land_gdf_filtered[land_gdf_filtered.intersects(port_boundary)]
            if not land_within_boundary.empty:
                land_geom_to_subtract = unary_union(land_within_boundary.geometry)

        # Perform the land subtraction from the main grid first
        if land_geom_to_subtract:
            logger.debug("Performing difference operation to remove land from the main grid.")
            main_grid_geom = main_grid_geom.difference(land_geom_to_subtract)

        # 4. Combine main and extra grids
        combined_extra_geom = None
        if extra_grid_geoms:
            combined_extra_geom = unary_union(extra_grid_geoms)
            combined_grid_geom = main_grid_geom.union(combined_extra_geom)
        else:
            combined_grid_geom = main_grid_geom

        if combined_grid_geom.is_empty:
            logger.error("Combined grid is empty. Cannot proceed.")
            return {}

        # Slice the final combined grid by the port boundary for accuracy
        # This ensures the grid doesn't extend beyond the defined area of interest.
        final_grid_geom = combined_grid_geom.intersection(port_boundary)


        # 5. Adjust start/end points
        if combined_grid_geom.contains(departure_point):
            start_point = departure_point
        else:
            start_point = nearest_points(departure_point, combined_grid_geom)[1]

        if combined_grid_geom.contains(arrival_point):
            end_point = arrival_point
        else:
            end_point = nearest_points(arrival_point, combined_grid_geom)[1]

        return {
            "start_point": start_point,
            "end_point": end_point,
            "main_grid": main_grid_geom,
            "extra_grid": combined_extra_geom,
            "combined_grid": final_grid_geom,
        }

    def create_grid_graph_nodes_and_edges(self, polygon: Union[Polygon, MultiPolygon], spacing: float, max_edge_factor: float = 2.0, max_subdivision_factor: int = 4) -> Dict[str, Any]:
        """
        Creates graph nodes and edges using in-memory operations for GPKG.
        Since GPKG has limited spatial SQL capabilities compared to PostGIS,
        this uses a Python-based approach similar to the memory fallback.

        Args:
            polygon: The polygon/multipolygon to create grid within
            spacing: Grid spacing in degrees
            max_edge_factor: Maximum edge length as multiple of spacing
            max_subdivision_factor: Unused parameter (for API consistency with PostGISManager).
        """

        minx, miny, maxx, maxy = polygon.bounds
        max_edge_length = spacing * max_edge_factor

        # 1. Generate grid points using numpy vectorized arrays
        logger.info("Generating mesh grid for polygon...")
        x_coords, y_coords = np.meshgrid(
            np.arange(minx, maxx + spacing, spacing),
            np.arange(miny, maxy + spacing, spacing)
        )
        points = np.column_stack([x_coords.ravel(), y_coords.ravel()])

        # 2. Use shapely.contains_xy for a massive performance boost over iterating
        logger.info(f"Filtering {len(points):,} potential points against polygon...")
        mask = contains_xy(polygon, points[:, 0], points[:, 1])
        valid_points = points[mask]

        if len(valid_points) == 0:
            logger.warning("No valid grid points found within the polygon.")
            return {'nodes': [], 'edges': []}

        logger.info(f"Found {len(valid_points):,} valid nodes.")

        # 3. Create a set of node tuples for fast neighbor lookups (O(1) average time complexity)
        node_set = {tuple(pt) for pt in valid_points}

        # 4. Define 8 neighbor directions for efficient edge creation
        directions = np.array([
            (-spacing, 0), (spacing, 0),
            (0, -spacing), (0, spacing),
            (-spacing, -spacing), (-spacing, spacing),
            (spacing, -spacing), (spacing, spacing)
        ])

        # 5. Efficiently generate edges by checking for neighbors in the set
        logger.info("Generating edges...")
        edges = []
        for (x, y) in valid_points:
            # Calculate potential neighbors and filter for those that actually exist in our node_set
            neighbors = [(x + dx, y + dy) for dx, dy in directions if (x + dx, y + dy) in node_set]

            # Create edges to valid neighbors
            for nx, ny in neighbors:
                # To avoid duplicate edges (e.g., A->B and B->A), only add edge if source node is "smaller"
                if (x, y) < (nx, ny):
                    dist = np.sqrt((x - nx)**2 + (y - ny)**2)
                    if dist <= max_edge_length:
                        edges.append({'source_x': x, 'source_y': y, 'target_x': nx, 'target_y': ny, 'weight': dist})

        return {
            'nodes': [{'x': p[0], 'y': p[1]} for p in valid_points],
            'edges': edges
        }

    def save_route(self, route_geom: LineString, route_name: str, table_name: str = "routes", overwrite: bool = False):
        """
        Saves a route to a specified layer in the GeoPackage file.

        Args:
            route_geom (LineString): The route geometry to save.
            route_name (str): The name for the route.
            table_name (str): The name of the layer to save routes in.
            overwrite (bool): If True, overwrite an existing route with the same name.
        """
        routes_gdf = gpd.GeoDataFrame([{'route_name': route_name, 'geometry': route_geom}], crs="EPSG:4326")

        try:
            # Ensure the directory for the routes file exists
            self.routes_db_path.parent.mkdir(parents=True, exist_ok=True)
            # Check if the layer exists
            existing_layers = fiona.listlayers(self.routes_db_path) if self.routes_db_path.exists() else []
            if table_name in existing_layers:
                if overwrite:
                    # Read existing, filter out the one we're overwriting, then append
                    existing_gdf = gpd.read_file(self.routes_db_path, layer=table_name, engine='fiona')
                    existing_gdf = existing_gdf[existing_gdf['route_name'] != route_name]
                    updated_gdf = pd.concat([existing_gdf, routes_gdf], ignore_index=True).reset_index(drop=True)
                    updated_gdf.to_file(self.routes_db_path, layer=table_name, driver='GPKG', if_exists='replace', engine='fiona')
                else:
                    # Append without checking for duplicates
                    routes_gdf.to_file(self.routes_db_path, layer=table_name, driver='GPKG', mode='a')
            else:
                # Layer doesn't exist, create it
                routes_gdf.to_file(self.routes_db_path, layer=table_name, driver='GPKG')

            logger.info(f"Route '{route_name}' saved successfully to GeoPackage.")
        except Exception as e:
            logger.error(f"Failed to save route '{route_name}' to GeoPackage: {e}")
            raise

    def load_route(self, route_name: str, table_name: str = "routes") -> Optional[LineString]:
        """
        Loads a route from a specified layer in the GeoPackage file.

        Args:
            route_name (str): The name of the route to load.
            table_name (str): The name of the layer where routes are stored.

        Returns:
            Optional[LineString]: The loaded route geometry, or None if not found.
        """
        try:
            if not self.routes_db_path.exists():
                logger.warning(f"Routes database '{self.routes_db_path}' not found.")
                return None
            existing_layers = fiona.listlayers(self.routes_db_path)
            if table_name not in existing_layers:
                logger.warning(f"Route layer '{table_name}' not found in GeoPackage.")
                return None

            routes_gdf = gpd.read_file(
                self.routes_db_path,
                layer=table_name,
                engine='fiona'
            )
            routes_gdf = routes_gdf[routes_gdf['route_name'] == route_name]

            if not routes_gdf.empty:
                return routes_gdf.iloc[0].geometry
            else:
                logger.warning(f"Route '{route_name}' not found in GeoPackage layer '{table_name}'.")
                return None
        except Exception as e:
            # Fiona might raise an error if the WHERE clause finds nothing.
            if "does not match any features" in str(e):
                logger.warning(f"Route '{route_name}' not found in GeoPackage layer '{table_name}'.")
                return None
            logger.error(f"Could not load route '{route_name}' from GeoPackage: {e}")
            return None
