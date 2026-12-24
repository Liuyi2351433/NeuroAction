"""Expose the project root for T2M imports when running a script directly."""
import sys
from pathlib import Path

_T2M_ROOT = Path(__file__).resolve().parent.parent
_root = str(_T2M_ROOT.parent)
if _root not in sys.path:
    sys.path.insert(0, _root)

# The shared Transformer parser defaults to /content/FR/. Resolve TM and FR paths separately.
PARSER_DEFAULT_FR_DATA = '/content/FR/'
PARSER_DEFAULT_FR_META = '/content/FR_meta/'


def resolve_tmfr_data_dirs(args, default_data_dir, default_meta_dir):
    """
    Resolve TM and FR data and metadata paths.

    With kin_dim == 3, use /content/FR/ for XYZ acceleration.
    With kin_dim == 6, use default_data_dir (usually /content/TM/) for joint angles.
    Command-line paths that differ from parser defaults take precedence.
    """
    cli_data = getattr(args, 'tm_data_dir', None)
    cli_meta = getattr(args, 'tm_meta_dir', None)
    kin = getattr(args, 'kin_dim', 6)

    if kin == 3:
        data_dir = PARSER_DEFAULT_FR_DATA
        meta_dir = PARSER_DEFAULT_FR_META
        if cli_data and cli_data != PARSER_DEFAULT_FR_DATA:
            data_dir = cli_data
        if cli_meta and cli_meta != PARSER_DEFAULT_FR_META:
            meta_dir = cli_meta
        return data_dir, meta_dir

    data_dir = default_data_dir
    meta_dir = default_meta_dir
    if cli_data and cli_data != PARSER_DEFAULT_FR_DATA:
        data_dir = cli_data
    if cli_meta and cli_meta != PARSER_DEFAULT_FR_META:
        meta_dir = cli_meta
    return data_dir, meta_dir
