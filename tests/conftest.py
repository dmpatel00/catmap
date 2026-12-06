import pytest


def pytest_addoption(parser):
    parser.addoption(
        '--run-slow', action='store_true', default=False,
        help='also run tests marked slow (tutorial models at full resolution)')
    parser.addoption(
        '--update-references', action='store_true', default=False,
        help='rewrite the tutorial regression references from the current '
             'results instead of comparing against them')


def pytest_collection_modifyitems(config, items):
    if config.getoption('--run-slow'):
        return
    skip_slow = pytest.mark.skip(reason='slow; use --run-slow to run')
    for item in items:
        if 'slow' in item.keywords:
            item.add_marker(skip_slow)
