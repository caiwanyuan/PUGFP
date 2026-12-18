"""One source of truth for method IDs, display names, colors and native sources.

IDs are data strings, including the degree symbol requested by the user.
Change display labels here; never create a second catalog in another module.
"""
from __future__ import annotations

METHODS = (
    'single_exposure_0°',
    'single_exposure_45°',
    'single_exposure_90°',
    'single_exposure_135°',
    'multiple_exposure',
    'polarization_fusion',
    'ols_select_partial',
    'ols_fusion',
)

METHOD_LABELS = {
    'single_exposure_0°': '0° High Exposure',
    'single_exposure_45°': '45° High Exposure',
    'single_exposure_90°': '90° High Exposure',
    'single_exposure_135°': '135° High Exposure',
    'multiple_exposure': '0° Dual Exposure',
    'polarization_fusion': 'High-Exposure Four-Channel Selection',
    'ols_select_partial': 'Partial-Sequence Minimum-Variance Selection',
    'ols_fusion': 'High-Exposure OLS Fusion',
}
SHORT_LABELS = {
    'single_exposure_0°': '0° High',
    'single_exposure_45°': '45° High',
    'single_exposure_90°': '90° High',
    'single_exposure_135°': '135° High',
    'multiple_exposure': '0° Dual',
    'polarization_fusion': 'Channel Selection',
    'ols_select_partial': 'Partial Min-Variance',
    'ols_fusion': 'OLS Fusion',
}
COLORS = {
    'single_exposure_0°': '#1674b8',
    'single_exposure_45°': '#17becf',
    'single_exposure_90°': '#8c564b',
    'single_exposure_135°': '#e377c2',
    'multiple_exposure': '#e48118',
    'polarization_fusion': '#2e9b45',
    'ols_select_partial': '#bcbd22',
    'ols_fusion': '#9558b7',
}
# Native high-source order is I0, I135, I45, I90, not sorted angle order.
BASELINE_SPECS = (
    ('single_exposure_0°', (4,), 'maxmod'),
    ('single_exposure_45°', (6,), 'maxmod'),
    ('single_exposure_90°', (7,), 'maxmod'),
    ('single_exposure_135°', (5,), 'maxmod'),
    ('multiple_exposure', (4, 0), 'midgray'),
    ('polarization_fusion', (4, 5, 6, 7), 'maxmod'),
)

# Each pair changes channel combination while retaining the SAME eligible
# observations, per-channel estimates, spatial transport and calibration.
# Existing ols_fusion is deliberately kept as the original partial weighted
# algorithm, including its existing method ID for saved-output compatibility.
SELECTION_WEIGHTING_PAIRS = (
    ('partial_sequence', 'ols_select_partial', 'ols_fusion'),
)

HARD_SELECTION_METHODS = ('ols_select_partial',)

# Compatibility is only for configuration strings, not saved result migration.
ALIASES = {
    'single_exposure': 'single_exposure_0°',
    'single_exposure_0': 'single_exposure_0°',
    'single_exposure_45': 'single_exposure_45°',
    'single_exposure_90': 'single_exposure_90°',
    'single_exposure_135': 'single_exposure_135°',
    'high_I0': 'single_exposure_0°',
    'high_I45': 'single_exposure_45°',
    'high_I90': 'single_exposure_90°',
    'high_I135': 'single_exposure_135°',
    'dual_I0_midgray': 'multiple_exposure',
    'high4_full_maxmod': 'polarization_fusion',
}


def canonical_method_id(value):
    value = ALIASES.get(value, value)
    if value not in METHODS:
        raise ValueError('Unknown method ID: %r' % value)
    return value


def validate_registry():
    if len(METHODS) != 8 or len(set(METHODS)) != len(METHODS):
        raise ValueError('METHODS must contain eight unique IDs')
    for name, mapping in (('METHOD_LABELS', METHOD_LABELS), ('SHORT_LABELS', SHORT_LABELS), ('COLORS', COLORS)):
        if set(mapping) != set(METHODS):
            raise ValueError('%s keys differ from METHODS; missing=%s; extra=%s' %
                             (name, sorted(set(METHODS)-set(mapping)), sorted(set(mapping)-set(METHODS))))
        if any(not isinstance(v, str) or not v.strip() for v in mapping.values()):
            raise ValueError(name + ' must contain nonempty display strings')
    if tuple(row[0] for row in BASELINE_SPECS) + ('ols_select_partial', 'ols_fusion') != METHODS:
        raise ValueError('BASELINE_SPECS order must match METHODS before the selection/weighting comparison')
    expected = ((4,), (6,), (7,), (5,), (4, 0), (4, 5, 6, 7))
    if tuple(tuple(row[1]) for row in BASELINE_SPECS) != expected:
        raise ValueError('Baseline source mapping must be I0=4, I45=6, I90=7, I135=5')
    if tuple(row[2] for row in BASELINE_SPECS) != ('maxmod',)*4 + ('midgray', 'maxmod'):
        raise ValueError('Unexpected baseline selection rule')
    if SELECTION_WEIGHTING_PAIRS != (
        ('partial_sequence', 'ols_select_partial', 'ols_fusion'),
    ) or HARD_SELECTION_METHODS != ('ols_select_partial',):
        raise ValueError('Selection/weighting comparison definitions changed unexpectedly')
    if any(target not in METHODS for target in ALIASES.values()):
        raise ValueError('Alias target is not an active method')
    return METHODS
