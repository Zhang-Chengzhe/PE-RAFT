#!/usr/bin/env bash
set -euo pipefail

repo=${1:-Zhang-Chengzhe/PE-RAFT}
tag=${2:-v1.0.0}
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
if ! command -v gh >/dev/null 2>&1 && [[ -x "$root/.tools/gh/bin/gh" ]]; then
  export PATH="$root/.tools/gh/bin:$PATH"
fi

if [[ ! "$repo" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
  printf '%s\n' 'Repository must have the form owner/name.' >&2
  exit 1
fi
git check-ref-format "refs/tags/$tag"
command -v gh >/dev/null || { printf '%s\n' 'Install GitHub CLI first: https://cli.github.com/' >&2; exit 1; }
gh auth status --hostname github.com >/dev/null 2>&1 || { printf '%s\n' 'Run gh auth login --hostname github.com --web first.' >&2; exit 1; }

# Fail before creating a remote repository if local artifacts are incomplete.
python scripts/check_release.py --require-weights
login=$(gh api user --jq .login)
user_id=$(gh api user --jq .id)
owner=${repo%%/*}
if [[ "$owner" != "$login" ]]; then
  printf 'Logged in as %s; requested owner is %s. Use the intended account.\n' "$login" "$owner" >&2
  exit 1
fi

if [[ ! -d .git ]]; then
  git init --initial-branch=main
fi
if [[ "$(git branch --show-current)" != main ]]; then
  printf '%s\n' 'Switch to the intended main branch before publishing.' >&2
  exit 1
fi
if git remote get-url origin >/dev/null 2>&1; then
  existing_remote=$(git remote get-url origin)
  case "$existing_remote" in
    "https://github.com/$repo"|"https://github.com/$repo.git"|"git@github.com:$repo.git") ;;
    *) printf 'origin points elsewhere: %s\n' "$existing_remote" >&2; exit 1 ;;
  esac
fi

git add .gitignore .gitattributes README.md README.zh-CN.md LICENSE THIRD_PARTY_NOTICES.md \
  requirements.txt environment-tested.txt model_card.json inference.py model.py dataLoader.py augmentor.py loss.py \
  core/__init__.py core/corr.py core/extractor.py core/update.py core/util/__init__.py core/util/utils.py \
  sampler/__init__.py sampler/setup.py sampler/sampler.cpp sampler/sampler_kernel.cu scripts docs third_party
python scripts/check_release.py --require-weights
if ! git diff --cached --quiet; then
  git -c user.name="$login" -c user.email="${user_id}+${login}@users.noreply.github.com" \
    commit -m 'Prepare PE-RAFT inference release'
fi

if git rev-parse --verify "refs/tags/$tag^{commit}" >/dev/null 2>&1; then
  if [[ "$(git rev-parse "refs/tags/$tag^{commit}")" != "$(git rev-parse HEAD)" ]]; then
    printf '%s\n' 'This tag points to a different commit; select a new release version.' >&2
    exit 1
  fi
fi

if gh repo view "$repo" --json name >/dev/null 2>&1; then
  visibility=$(gh repo view "$repo" --json visibility --jq .visibility)
  if [[ "$visibility" != PUBLIC ]]; then
    printf '%s\n' 'The existing repository is not public. Adjust visibility explicitly before using this public-release script.' >&2
    exit 1
  fi
  if ! git remote get-url origin >/dev/null 2>&1; then
    git remote add origin "https://github.com/$repo.git"
  fi
else
  gh repo create "$repo" --public --source=. --remote=origin \
    --description 'PE-aware RAFT inference for 2.5D EPI distortion correction'
fi

# Git reads credentials from gh; no access token is printed or stored in files.
git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push -u origin main
if ! git rev-parse --verify "refs/tags/$tag^{commit}" >/dev/null 2>&1; then
  git tag "$tag"
fi
git -c credential.helper= -c 'credential.helper=!gh auth git-credential' push origin "refs/tags/$tag"

if gh release view "$tag" --repo "$repo" >/dev/null 2>&1; then
  printf '%s\n' 'Release already exists; existing assets will not be replaced.'
  for asset in pe_raft_t1brain.pth SHA256SUMS; do
    if ! gh release view "$tag" --repo "$repo" --json assets --jq '.assets[].name' | grep -Fxq "$asset"; then
      gh release upload "$tag" "weights/$asset" --repo "$repo"
    fi
  done
else
  gh release create "$tag" weights/pe_raft_t1brain.pth weights/SHA256SUMS \
    --repo "$repo" --verify-tag --title "PE-RAFT $tag" --notes-file docs/RELEASE_NOTES.md
fi
printf 'Repository: https://github.com/%s\nRelease: https://github.com/%s/releases/tag/%s\n' "$repo" "$repo" "$tag"
