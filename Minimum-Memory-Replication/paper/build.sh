#!/bin/sh
set -eu
for pass in 1 2; do
  xelatex -halt-on-error -interaction=nonstopmode -jobname=Minimum-Memory-of-Reasoning article.tex > build.log || { tail -35 build.log; exit 1; }
done
