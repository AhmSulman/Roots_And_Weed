#!/bin/bash
# Build the Android app with the official Kivy buildozer image.
#   .github/scripts/build-android.sh debug     -> bin/*.apk
#   .github/scripts/build-android.sh release   -> bin/*.aab (needs P4A_RELEASE_* env)
#
# The SDK/NDK folder (~/.buildozer in the container) is mounted from
# $BUILDOZER_HOME so it survives between container runs and can be cached.
#
# Buildozer always tries to install the highest build-tools version that
# sdkmanager lists, which can be an unreleased one ("38.0.0rc2") that can't
# be downloaded, so the build stops at "Aidl not found". It has no setting
# to pin build-tools, but it uses whatever version is already installed. So
# if a build fails with no build-tools present, install a stable version and
# build again.
set -u
MODE="${1:-debug}"
BUILD_TOOLS="36.1.0"
IMAGE="ghcr.io/kivy/buildozer:latest"
WORKSPACE="${GITHUB_WORKSPACE:-$PWD}"
BUILDOZER_HOME="${BUILDOZER_HOME:-$HOME/.buildozer-global}"
SDK_IN_CONTAINER="/home/user/.buildozer/android/platform/android-sdk"
SDK_ON_HOST="$BUILDOZER_HOME/android/platform/android-sdk"

mkdir -p "$BUILDOZER_HOME"
# The image runs as a non-root user; let it write into the mounted folders.
chmod -R a+rwX "$WORKSPACE" "$BUILDOZER_HOME"

ENV_ARGS=()
for var in P4A_RELEASE_KEYSTORE P4A_RELEASE_KEYSTORE_PASSWD P4A_RELEASE_KEYALIAS P4A_RELEASE_KEYALIAS_PASSWD; do
  if [ -n "${!var:-}" ]; then ENV_ARGS+=(-e "$var"); fi
done

run_container() {
  docker run --rm \
    -v "$WORKSPACE":/home/user/hostcwd \
    -v "$BUILDOZER_HOME":/home/user/.buildozer \
    "${ENV_ARGS[@]}" "$@"
}

run_container "$IMAGE" android "$MODE" && exit 0

if [ -x "$SDK_ON_HOST/tools/bin/sdkmanager" ] && [ ! -x "$SDK_ON_HOST/build-tools/$BUILD_TOOLS/aidl" ]; then
  echo "::warning::Build failed without build-tools; installing build-tools $BUILD_TOOLS and retrying"
  run_container --entrypoint bash "$IMAGE" -c \
    "yes | $SDK_IN_CONTAINER/tools/bin/sdkmanager --sdk_root=$SDK_IN_CONTAINER 'build-tools;$BUILD_TOOLS' > /dev/null"
  chmod -R a+rwX "$BUILDOZER_HOME"
  run_container "$IMAGE" android "$MODE"
  exit $?
fi
exit 1
