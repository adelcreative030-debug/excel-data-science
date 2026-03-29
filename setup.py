"""
Excel Data Science Toolkit — setup.py
"""

from setuptools import setup, find_packages
from pathlib import Path

long_description = (Path(__file__).parent / "README.md").read_text(encoding="utf-8")

setup(
    name                          = "excel-data-science",
    version                       = "1.0.0",
    author                        = "Excel Data Science",
    description                   = "Professional Python toolkit for data analysis and Excel integration",
    long_description              = long_description,
    long_description_content_type = "text/markdown",
    url                           = "https://github.com/yourusername/excel-data-science",
    packages                      = find_packages(),
    python_requires               = ">=3.9",
    install_requires = [
        "pandas>=2.0.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "scikit-learn>=1.3.0",
        "openpyxl>=3.1.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
    ],
    extras_require = {
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "flake8>=6.1.0",
        ]
    },
    classifiers = [
        "Development Status :: 5 - Production/Stable",
        "Intended Audience :: Education",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Information Analysis",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
    ],
    keywords = "excel data-science analytics statistics forecasting machine-learning",
    project_urls = {
        "Bug Tracker" : "https://github.com/yourusername/excel-data-science/issues",
        "Documentation": "https://github.com/yourusername/excel-data-science/blob/main/docs/",
    },
)
