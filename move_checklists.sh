#!/usr/bin/env bash
# Move each role checklist out of main and into its owner's branch only.
# Run once, by one person, from the repo root:  bash move_checklists.sh
set -euo pipefail

pairs="feat/data-and-annotation:A-data.md
chore/judge-pipeline:B-judge-pipeline.md
feat/evaluation-metrics:C-evaluation.md
feat/fusion-model:D-model.md
docs/baselines-and-writing:E-baselines-writing.md"

stop() { echo "STOP: $1 (nothing was pushed)"; exit 1; }

[ -z "$(git status --porcelain --untracked-files=no)" ] || stop "you have uncommitted changes"
git fetch origin
source_commit=$(git rev-parse origin/main)

# Safety checks before changing anything
for p in $pairs; do
  b=${p%%:*}; f=docs/team/${p##*:}
  git cat-file -e "$source_commit:$f" 2>/dev/null || stop "$f is not on main"
  git merge-base --is-ancestor "origin/$b" "$source_commit" || stop "origin/$b has its own commits"
  if git show-ref --verify --quiet "refs/heads/$b"; then
    git merge-base --is-ancestor "$b" "$source_commit" || stop "local $b has unpushed commits"
  fi
done

git checkout -q main
git merge -q --ff-only origin/main
[ "$(git rev-parse HEAD)" = "$source_commit" ] || stop "local main has unpushed commits"

# 1) remove the five checklists from main
for p in $pairs; do git rm -q "docs/team/${p##*:}"; done
git commit -q -m "docs(team): move checklists to role branches"

# 2) give each branch only its own file
branches=""
for p in $pairs; do
  b=${p%%:*}; f=docs/team/${p##*:}
  git checkout -q -B "$b" main
  git checkout -q "$source_commit" -- "$f"
  git commit -q -m "docs(team): add checklist for this role"
  branches="$branches $b"
done
git checkout -q main

# 3) push everything together, or nothing
git push --atomic origin main $branches
echo "Done."
