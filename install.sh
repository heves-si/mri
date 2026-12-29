#!/usr/bin/env sh
set -eu

# Universal installer for `mri` (macOS Apple Silicon, Linux x86_64, Linux arm64)
# Usage: curl -fsSL https://raw.githubusercontent.com/heves-si/mri/main/install.sh | sh

REPO="heves-si/mri"
INSTALL_DIR="${MRI_INSTALL_DIR:-$HOME/.local/bin}"

OS="$(uname -s)"
ARCH="$(uname -m)"

case "$OS" in
  Darwin)
    case "$ARCH" in
      arm64|aarch64) TARGET="macos-arm64" ;;
      *) echo "Unsupported macOS arch: $ARCH (build from source with Blood)" >&2; exit 1 ;;
    esac
    ;;
  Linux)
    case "$ARCH" in
      x86_64|amd64)  TARGET="linux-x86_64" ;;
      arm64|aarch64) TARGET="linux-arm64" ;;
      *) echo "Unsupported Linux arch: $ARCH (build from source with Blood)" >&2; exit 1 ;;
    esac
    ;;
  *)
    echo "Unsupported OS: $OS — install Blood (https://blood-lang.org) and run: blood build --release --lto=thin -o mri" >&2
    exit 1
    ;;
esac

ASSET="mri-${TARGET}.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/latest/download"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "Downloading ${ASSET} from ${REPO}..."
curl -fsSL "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}"
curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt"
EXPECTED="$(awk -v asset="$ASSET" '$2 == asset {print $1}' "$TMP_DIR/SHA256SUMS.txt")"
if command -v shasum >/dev/null 2>&1; then
  ACTUAL="$(shasum -a 256 "$TMP_DIR/$ASSET")"
elif command -v sha256sum >/dev/null 2>&1; then
  ACTUAL="$(sha256sum "$TMP_DIR/$ASSET")"
else
  echo "Install shasum or sha256sum to verify the download." >&2
  exit 1
fi
if [ -z "$EXPECTED" ] || [ "${ACTUAL%% *}" != "$EXPECTED" ]; then
  echo "Missing or incorrect SHA-256 for $ASSET. Installation stopped." >&2
  exit 1
fi
echo "Verified SHA-256: $EXPECTED"

tar -xzf "$TMP_DIR/$ASSET" -C "$TMP_DIR" mri
mkdir -p "$INSTALL_DIR"
install -m 755 "$TMP_DIR/mri" "$INSTALL_DIR/mri"
echo "Installed mri -> $INSTALL_DIR/mri"
"$INSTALL_DIR/mri" --version
case ":$PATH:" in
  *":${INSTALL_DIR}:"*) ;;
  *) echo "Add to PATH: export PATH=\"${INSTALL_DIR}:\$PATH\"" ;;
esac
