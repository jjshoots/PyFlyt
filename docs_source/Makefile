# Makefile for the Sphinx documentation.
#
#   make check      style check, snippets, then an HTML build with warnings as errors
#   make style      only the style check of the prose
#   make snippets   only the Python snippets
#   make html       only the HTML build (any other Sphinx builder works the same way)

# You can set these variables from the command line, and also
# from the environment for the first two.
SPHINXOPTS    ?=
SPHINXBUILD   ?= uv run --with-requirements requirements.txt sphinx-build
SOURCEDIR     = ./
BUILDDIR      = build

# Put it first so that "make" without argument is like "make help".
help:
	@$(SPHINXBUILD) -M help "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)

style:
	python3 ../tools/docs_style_check.py --quiet

snippets:
	uv run python ../tools/docs_run_snippets.py

check: style snippets
	@$(SPHINXBUILD) -M html "$(SOURCEDIR)" "$(BUILDDIR)" -W --keep-going $(SPHINXOPTS) $(O)

.PHONY: help style snippets check Makefile

# Catch-all target: route all unknown targets to Sphinx using the new
# "make mode" option.  $(O) is meant as a shortcut for $(SPHINXOPTS).
%: Makefile
	@$(SPHINXBUILD) -M $@ "$(SOURCEDIR)" "$(BUILDDIR)" $(SPHINXOPTS) $(O)
