from setuptools import setup, find_packages
import pathlib
import re

here = pathlib.Path(__file__).parent.resolve()
long_description = (here / 'README.md').read_text(encoding='utf-8')

# Single source of truth for the version (bfr.__version__ / bfr.require()).
_VERSION = re.search(
    r'^__version__\s*=\s*"([^"]+)"',
    (here / 'b2b_revenue_forecasting' / '_version.py').read_text(
        encoding='utf-8'), re.M).group(1)

setup(
    name='b2b-revenue-forecasting',
    version=_VERSION,
    description=('Turn top-level revenue targets into territory and person '
                 'targets that add up exactly: hierarchical quota cascading, '
                 'pins and locks with an audit ledger, phasing, roster-based '
                 'person targets, verification and publishing.'),
    long_description=long_description,
    long_description_content_type='text/markdown',
    url='https://github.com/shreyasrkarwa/Analytics/tree/master/hierarchical_sales_forecasting',
    author='Shreyas Karwa',
    license='MIT',
    license_files=['LICENSE'],
    classifiers=[
        'Development Status :: 4 - Beta',
        'Intended Audience :: Financial and Insurance Industry',
        'Intended Audience :: Information Technology',
        'Intended Audience :: Developers',
        'Topic :: Office/Business',
        'Topic :: Office/Business :: Financial',
        'Topic :: Scientific/Engineering :: Information Analysis',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
        'Programming Language :: Python :: 3',
        'Programming Language :: Python :: 3.8',
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Programming Language :: Python :: 3.12',
        'Programming Language :: Python :: 3.13',
        'Typing :: Typed',
    ],
    keywords=('quota, quota-setting, quota-planning, sales-targets, '
              'target-setting, territory-planning, sales-planning, '
              'capacity-planning, revops, revenue-operations, sales-ops, '
              'sales-compensation, hierarchy, cascading, allocation, b2b'),
    packages=find_packages(include=['b2b_revenue_forecasting', 'b2b_revenue_forecasting.*']),
    package_data={'b2b_revenue_forecasting': ['py.typed']},
    include_package_data=True,
    zip_safe=False,
    python_requires='>=3.8, <4',
    # Upper bounds are the newest major versions the test suite runs on.
    install_requires=[
        'pandas>=1.3.0,<4',
        'networkx>=2.5,<4',
        'numpy>=1.19.0,<3',
    ],
    extras_require={
        # solve_pins / suggest_tie_out (HiGHS through SciPy)
        'solver': ['scipy>=1.9,<2'],
        # publish(formats=("parquet",))
        'parquet': ['pyarrow>=8'],
        'test': ['pytest', 'scipy>=1.9,<2'],
        'all': ['scipy>=1.9,<2', 'pyarrow>=8'],
    },
    project_urls={
        'Documentation': 'https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/docs/index.md',
        'Getting started': 'https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/docs/getting-started.md',
        'Changelog': 'https://github.com/shreyasrkarwa/Analytics/blob/master/hierarchical_sales_forecasting/CHANGELOG.md',
        'Source': 'https://github.com/shreyasrkarwa/Analytics/tree/master/hierarchical_sales_forecasting',
        'Bug Reports': 'https://github.com/shreyasrkarwa/Analytics/issues',
    },
)
