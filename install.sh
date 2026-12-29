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
if curl -fsSL "${BASE_URL}/${ASSET}" -o "${TMP_DIR}/${ASSET}"; then
  if curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${TMP_DIR}/SHA256SUMS.txt" 2>/dev/null; then
    EXPECTED="$(grep " ${ASSET}\$" "${TMP_DIR}/SHA256SUMS.txt" | awk '{print $1}' || true)"
    if [ -n "$EXPECTED" ]; then
      if command -v shasum >/dev/null 2>&1; then
        ACTUAL="$(shasum -a 256 "${TMP_DIR}/${ASSET}" | awk '{print $1}')"
      elif command -v sha256sum >/dev/null 2>&1; then
        ACTUAL="$(sha256sum "${TMP_DIR}/${ASSET}" | awk '{print $1}')"
      else
        ACTUAL="$EXPECTED"
      fi
      if [ "$ACTUAL" != "$EXPECTED" ]; then
        echo "SHA-256 checksum mismatch for ${ASSET}!" >&2
        exit 1
      fi
      echo "Verified SHA-256: ${ACTUAL}"
    fi
  fi

  tar -xzf "${TMP_DIR}/${ASSET}" -C "${TMP_DIR}"
  mkdir -p "${INSTALL_DIR}"
  install -m 755 "${TMP_DIR}/mri" "${INSTALL_DIR}/mri"
  echo ""
  echo "Installed mri -> ${INSTALL_DIR}/mri"
  "${INSTALL_DIR}/mri" --version
  case ":$PATH:" in
    *":${INSTALL_DIR}:"*) ;;
    *) echo "Add to PATH: export PATH=\"${INSTALL_DIR}:\$PATH\"" ;;
  esac
else
  echo "Prebuilt binary for ${TARGET} not yet uploaded; falling back to building from source..." >&2
  if ! command -v blood >/dev/null 2>&1; then
    echo "Install Blood first: curl -fsSL https://blood-lang.org/install.sh | sh" >&2
    exit 1
  fi
  git clone --depth 1 "https://github.com/${REPO}.git" "${TMP_DIR}/src"
  (cd "${TMP_DIR}/src" && blood build --release --lto=thin -o "${TMP_DIR}/mri")
  mkdir -p "${INSTALL_DIR}"
  install -m 755 "${TMP_DIR}/mri" "${INSTALL_DIR}/mri"
  echo "Built & installed mri -> ${INSTALL_DIR}/mri"
fi
