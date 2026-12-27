import os
import warnings

import pytest


def pytest_addoption(parser):
    parser.addoption(
        '--run-slow', action='store_true', default=False,
        help='also run tests marked slow (tutorial models at full resolution)')
    parser.addoption(
        '--update-references', action='store_true', default=False,
        help='rewrite the tutorial regression references from the current '
             'results instead of comparing against them')


@pytest.fixture
def c_library():
    """Skip the test if the C backend cannot be built here. With
    CATMAP_REQUIRE_C set (as in CI) that is a failure instead."""
    from catmap.solvers import c_backend
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        lib = c_backend.library()
    if lib is None:
        if os.environ.get('CATMAP_REQUIRE_C'):
            pytest.fail('C backend: ' + c_backend._library_error)
        pytest.skip('needs a C compiler and MPFR')
    return lib


def pytest_collection_modifyitems(config, items):
    if config.getoption('--run-slow'):
        return
    skip_slow = pytest.mark.skip(reason='slow; use --run-slow to run')
    for item in items:
        if 'slow' in item.keywords:
            item.add_marker(skip_slow)
