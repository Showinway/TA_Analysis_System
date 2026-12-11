"""逻辑层：导入、配方流水线、曲线提取、拟合编排、数学分析、导出。"""
from .compare import (COMPARE_KINDS, COMPARE_NORMS, compare_curves, comparison_color,
                      comparison_dash, convert_time, default_rows, time_bounds)
from .details import (ERROR_CAPTION, failure_row, fit_detail_rows, fit_warnings, format_cell,
                      global_detail_rows, mixed_detail_rows, record_detail_rows, record_row,
                      record_warnings, row_metrics, uncertainty_cells)
from .errors import ServiceError
from .fitting import (CURVE_MODELS, ENGINES, FIT_MODES, LIFETIME_UNSTABLE, MIXED_GROUPS,
                      TAU_A_DEFINITION, TAU_I_DEFINITION, FitFailure, FitOutcome, FitRequest,
                      blocking_reasons, compare_models, lifetime_summary, mixed_components,
                      mixed_row_count, model_config, record_matches, run_fit, suggest_initial,
                      window_stability)
from .formulas import (MATRIX_CAPTION, MATRIX_MODEL_FORMULA, global_final_formula,
                       global_model_formula, mixed_final_formula, mixed_group_formulas,
                       model_formula, parameter_latex_rows, record_formulas, record_result,
                       record_unit, standard_final_formula)
from .heatmap import (DisplayGrid, display_grid, forward_axis, grid_csv, inverse_axis,
                      mapping_csv, nearest_sample, read_sample)
from .math import (DETREND_MODES, FREQUENCY_UNITS, WINDOW_MODES, FourierResult, SvdResult,
                   fourier_analysis, svd_analysis)
from .points import (MINIMUM_POINTS, add_pending, clear_pending, confirm_pending, empty_filter,
                     exclusion_metadata, filtered_curve, filtered_curve_matrix,
                     information_criteria, point_mask, reset_filter, sampled_wavelengths,
                     single_curve_matrix, undo_exclusion, undo_pending)
from .recipe import (CHIRP_DEGREES, STEP_LABELS, step_added, step_removed, step_text,
                     with_chirp, with_steps)
from .extraction import (KINETIC_NORMS, MAP_NORMS, SPECTRUM_NORMS, TRACE_NORMS, color_scale,
                         kinetic_curves, preset_rows, range_label, rows_to_ranges, spectrum_curves)
from .plot_export import export_cell, image_scale, plot_data_text, plot_export_filename

__all__ = [
    "CHIRP_DEGREES", "COMPARE_KINDS", "COMPARE_NORMS", "CURVE_MODELS", "DETREND_MODES",
    "DisplayGrid", "ENGINES", "ERROR_CAPTION", "FIT_MODES", "FREQUENCY_UNITS", "FitFailure",
    "FitOutcome", "FitRequest", "FourierResult", "KINETIC_NORMS", "LIFETIME_UNSTABLE",
    "MAP_NORMS", "MATRIX_CAPTION", "MATRIX_MODEL_FORMULA", "MINIMUM_POINTS", "MIXED_GROUPS",
    "SPECTRUM_NORMS", "STEP_LABELS", "ServiceError", "SvdResult",
    "TAU_A_DEFINITION", "TAU_I_DEFINITION", "TRACE_NORMS", "WINDOW_MODES",
    "blocking_reasons", "clear_pending", "color_scale", "compare_curves", "compare_models",
    "comparison_color", "comparison_dash", "confirm_pending", "convert_time", "default_rows",
    "display_grid", "empty_filter", "exclusion_metadata", "export_cell", "failure_row",
    "filtered_curve", "filtered_curve_matrix", "fit_detail_rows", "fit_warnings", "format_cell",
    "fourier_analysis", "global_detail_rows", "global_final_formula", "global_model_formula",
    "image_scale", "information_criteria", "inverse_axis", "kinetic_curves", "lifetime_summary",
    "mapping_csv", "mixed_components", "mixed_detail_rows", "mixed_final_formula",
    "mixed_group_formulas", "mixed_row_count", "model_config", "model_formula", "nearest_sample",
    "parameter_latex_rows", "plot_data_text", "plot_export_filename", "point_mask", "preset_rows",
    "range_label", "read_sample",
    "record_detail_rows", "record_formulas", "record_matches", "record_result", "record_row",
    "record_unit", "record_warnings", "reset_filter", "row_metrics", "rows_to_ranges",
    "run_fit", "sampled_wavelengths", "single_curve_matrix", "spectrum_curves",
    "standard_final_formula", "step_added", "step_removed", "step_text", "suggest_initial",
    "svd_analysis", "time_bounds", "uncertainty_cells", "undo_exclusion", "undo_pending",
    "window_stability", "with_chirp", "with_steps",
]
