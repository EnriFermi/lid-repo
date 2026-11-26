#!/bin/bash
# Build recipe_arrows_grid.patch: adds the recommended Arrows recipe as experiments/arrows_gent_grid/ to lid-repo
# (new files only; nothing existing is modified). Not applied. Apply from the lid-repo root with
#   git apply paper/notes/arrows_rf_autoresearch_20261122/recipe_arrows_grid.patch
cd /home/coder/project/lid-repo/paper/notes/arrows_rf_autoresearch_20261122
out=recipe_arrows_grid.patch
: > $out
for f in common.py train.py grid.py recipe_winner.json launch_grid.sh; do
  git diff --no-index --no-prefix /dev/null "$f" | sed "s#^+++ $f#+++ b/experiments/arrows_gent_grid/$f#; s#^--- /dev/null#--- /dev/null#; s#^diff --git /dev/null $f#diff --git a/experiments/arrows_gent_grid/$f b/experiments/arrows_gent_grid/$f#" >> $out
done
echo "$out: $(grep -c '^+++ ' $out) files"
