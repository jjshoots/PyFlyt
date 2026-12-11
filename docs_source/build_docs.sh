#!/bin/sh
# Builds a local preview of the versioned documentation site.
#
# The build goes into ./build/site/PyFlyt/<version>/, with the switcher.json
# and the redirect of the public site (tools/docs_site.py). The version is
# PYFLYT_DOCS_VERSION, `dev` by default. To view the preview:
#
#   python3 -m http.server --directory docs_source/build/site 8000
#   # then open http://localhost:8000/PyFlyt/dev/
#
# This script publishes nothing: CI deploys the site to the gh-pages branch
# (.github/workflows/docs.yml).
set -e
cd "$(dirname "$0")"

version="${PYFLYT_DOCS_VERSION:-dev}"
rm -rf ./build/html
PYFLYT_DOCS_VERSION="$version" uv run --locked --with-requirements requirements.txt \
    sphinx-build -W --keep-going -b html . ./build/html
# each field table has a heading that names its class; no table without a label
python3 ../tools/docs_structure_check.py ./build/html
uv run --locked python ../tools/docs_site.py publish \
    --site ./build/site/PyFlyt --html ./build/html --version "$version"
