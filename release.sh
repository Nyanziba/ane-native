#!/bin/sh
# Only the version-tag form pushes anything. Never pushes a branch or forces a tag.
set -eu
die() { printf '%s\n' "$*" >&2; exit 1; }
cd "$(dirname "$0")"

check_version() {
    version=$(sed -nE 's/^project\(ane_native VERSION ([0-9]+\.[0-9]+\.[0-9]+) .*/\1/p' CMakeLists.txt)
    [ -n "$version" ] || die 'Missing project version in CMakeLists.txt'
    case "$1" in
        *[!a-zA-Z0-9.-]*) die "Invalid release tag: $1" ;;
        "v$version"|"v$version"-[a-zA-Z0-9]*) git check-ref-format "refs/tags/$1" || die 'Invalid tag' ;;
        *) die "Expected v$version or v$version-<prerelease>" ;;
    esac
}

tag=
case "${1:-}:$#" in
    --check:1) hardware=yes ;;
    --check-package:1) hardware=no ;;
    --check-version:2) check_version "$2"; exit 0 ;;
    v*:1) tag=$1; check_version "$tag"; hardware=yes ;;
    *) echo "usage: $0 --check | --check-package | vX.Y.Z[-suffix]" >&2; exit 2 ;;
esac

build=$(mktemp -d "${TMPDIR:-/tmp}/ane-release.XXXXXXXX")
trap 'rm -rf -- "$build"' EXIT
trap 'exit 1' HUP INT TERM
export CC=/usr/bin/clang CXX=/usr/bin/clang++

source_dir=$PWD
if [ -n "$tag" ]; then
    [ "$(git branch --show-current)" = main ] || die 'Switch to main first'
    [ -z "$(git status --porcelain --untracked-files=normal)" ] || die 'Release requires a clean working tree'
    commit=$(git rev-parse --verify HEAD)
    refs=$(git ls-remote origin refs/heads/main "refs/tags/$tag")
    [ "$refs" = "$(printf '%s\trefs/heads/main' "$commit")" ] || die 'origin/main differs from HEAD or the remote tag already exists'
    if git show-ref --verify --quiet "refs/tags/$tag"; then die "Local tag already exists: $tag"; fi

    # Build exactly the tracked source that GitHub will package, even if the checkout changes.
    source_dir="$build/source"
    mkdir "$source_dir"
    git archive --format=tar --output="$build/source.tar" "$commit"
    tar -xf "$build/source.tar" -C "$source_dir"
    (cd "$source_dir" && check_version "$tag")
fi

cmake -S "$source_dir" -B "$build/sdk" -DCMAKE_BUILD_TYPE=Release -DANE_BUILD_BENCHMARKS=ON
cmake --build "$build/sdk" --parallel
if [ "$hardware" = yes ]; then
    ctest --test-dir "$build/sdk" --output-on-failure --no-tests=error
else
    ctest --test-dir "$build/sdk" -L unit --output-on-failure --no-tests=error
fi

cmake --install "$build/sdk" --prefix "$build/prefix"
for lang in C CXX; do
    cmake -S "$source_dir/tests/consumer" -B "$build/$lang" -DCMAKE_BUILD_TYPE=Release \
        -DANE_CLIENT_LANGUAGE="$lang" -DCMAKE_PREFIX_PATH="$build/prefix"
    cmake --build "$build/$lang" --parallel
    if [ "$hardware" = yes ]; then
        ctest --test-dir "$build/$lang" --output-on-failure --no-tests=error
    fi
done

if [ -n "$tag" ]; then
    chip=$(sysctl -n machdep.cpu.brand_string)
    os=$(sw_vers -productVersion)
    os_build=$(sw_vers -buildVersion)
    git tag -a "$tag" "$commit" -m "ane-native $tag" -m "Hardware-verified: $chip, macOS $os ($os_build)"
    git -c push.followTags=false push origin "refs/tags/$tag:refs/tags/$tag"
fi
