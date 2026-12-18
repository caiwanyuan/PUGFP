"""Polarizer labels specified by the user's polar_extract_batch.py POL_ORDER.

Coordinates refer to the decoded top-down BMP array.  This declares the same
layout as the user's extraction code; it is not an independent angle calibration.
The native storage / source-ID order is deliberately NOT sorted by angle.
"""
import numpy as np

PARITIES = ((0, 0), (0, 1), (1, 0), (1, 1))
PARITY_LABELS = ('C00', 'C01', 'C10', 'C11')
ANGLE_DEG_BY_POSITION = (0, 135, 45, 90)
LABELS = ('I0', 'I135', 'I45', 'I90')
ANGLE_BY_CHANNEL = dict(zip(LABELS, ANGLE_DEG_BY_POSITION))
CHANNEL_BY_PARITY = dict(zip(PARITY_LABELS, LABELS))
SOURCE_LEGEND = {i: ('low/' if i < 4 else 'high/') + LABELS[i % 4] for i in range(8)}


def normalize_channel(name):
    """Accept angle names and legacy Cxy aliases without moving image samples."""
    if name in LABELS:
        return name
    if name in CHANNEL_BY_PARITY:
        return CHANNEL_BY_PARITY[name]
    raise ValueError('primary_channel must be I0/I135/I45/I90 or legacy C00/C01/C10/C11')


def extract_channels(raw):
    """The same direct slicing as the uploaded POL_ORDER; no interpolation."""
    raw = np.asarray(raw)
    if raw.ndim != 2 or min(raw.shape) == 0 or any(n % 2 for n in raw.shape):
        raise ValueError('raw must have positive even height and width')
    return {name: raw[row::2, col::2].astype(np.float32)
            for name, (row, col) in zip(LABELS, PARITIES)}


def source_angle_map(source_indices, valid_mask=None):
    """Return angle degrees as uint8, with 255 for invalid sources/pixels.

    Source IDs 0..3 are low I0/I135/I45/I90; IDs 4..7 are high in that same
    spatial order.  255 is invalid.  Single-exposure mode uses IDs 4..7.
    """
    source = np.asarray(source_indices)
    if not np.issubdtype(source.dtype, np.integer):
        raise ValueError('source_indices must contain integer source IDs')
    valid = (source >= 0) & (source <= 7)
    if np.any(~valid & (source != 255)):
        raise ValueError('Expected source IDs 0..7 or 255 for invalid')
    if valid_mask is not None:
        try:
            valid &= np.broadcast_to(np.asarray(valid_mask, dtype=bool), source.shape)
        except ValueError as error:
            raise ValueError('valid_mask cannot be broadcast to source map shape') from error
    out = np.full(source.shape, 255, dtype=np.uint8)
    lut = np.asarray(ANGLE_DEG_BY_POSITION, dtype=np.uint8)
    out[valid] = lut[source[valid] % 4]
    return out


def layout_metadata():
    return {'angle_mapping_status': 'specified_by_user_extraction_code',
            'mapping_source': 'uploaded polar_extract_batch.py: POL_ORDER=(("0",0,0),("135",0,1),("45",1,0),("90",1,1))',
            'physical_angle_calibration_performed': False,
            'coordinate_convention': 'decoded top-down raw BMP, zero-based row/column',
            'rows_angle_deg': [[0, 135], [45, 90]],
            'position_order': [{'parity': p, 'row_offset': r, 'column_offset': c,
                                'channel': name, 'angle_deg': angle}
                               for p, (r, c), name, angle in zip(PARITY_LABELS, PARITIES, LABELS, ANGLE_DEG_BY_POSITION)],
            'source_legend': {str(i): value for i, value in SOURCE_LEGEND.items()},
            'invalid_source_id': 255, 'invalid_angle_value': 255}
