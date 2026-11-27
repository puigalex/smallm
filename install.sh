#!/bin/sh
#
# Installer for smallm.
#
#   curl -fsSL https://raw.githubusercontent.com/puigalex/smallm/main/install.sh | sh
#
# Environment variables:
#   VERSION      release tag to install (default: latest)
#   INSTALL_DIR  target directory (default: $HOME/.local/bin)
#
set -eu

REPO="puigalex/smallm"
BIN="smallm"

err() {
    printf 'smallm: error: %s\n' "$*" >&2
    exit 1
}

info() {
    printf 'smallm: %s\n' "$*"
}

# --- Detect platform -------------------------------------------------------
os=$(uname -s 2>/dev/null) || err "no se pudo detectar el sistema operativo"
case "$os" in
    Linux)  os=linux ;;
    Darwin) os=darwin ;;
    *) err "SO no soportado: $os (solo Linux y macOS)" ;;
esac

arch=$(uname -m 2>/dev/null) || err "no se pudo detectar la arquitectura"
case "$arch" in
    x86_64 | amd64) arch=x86_64 ;;
    arm64 | aarch64) arch=aarch64 ;;
    *) err "arquitectura no soportada: $arch" ;;
esac

asset="${BIN}-${os}-${arch}.tar.gz"

# --- Resolve release tag ---------------------------------------------------
version="${VERSION:-latest}"
if [ "$version" = "latest" ]; then
    api="https://api.github.com/repos/${REPO}/releases/latest"
    if command -v curl >/dev/null 2>&1; then
        tag=$(curl -fsSL "$api" | grep -m1 '"tag_name"' | sed -E 's/.*"tag_name"[[:space:]]*:[[:space:]]*"([^"]+)".*/\1/')
    elif command -v wget >/dev/null 2>&1; then
        tag=$(wget -qO- "$api" | grep -m1 '"tag_name"' | sed -E 's/.*"tag_name"[[:space:]]*:[[:space:]]*"([^"]+)".*/\1/')
    else
        err "se requiere curl o wget"
    fi
    [ -n "$tag" ] || err "no se pudo determinar el último release (¿existe ya algún release?)"
else
    tag="$version"
fi

url="https://github.com/${REPO}/releases/download/${tag}/${asset}"

# --- Download --------------------------------------------------------------
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

info "descargando ${url}"
if command -v curl >/dev/null 2>&1; then
    curl -fsSL "$url" -o "$tmp/package.tar.gz" || err "no se pudo descargar (¿existe el binario para ${os}-${arch}?)"
elif command -v wget >/dev/null 2>&1; then
    wget -qO "$tmp/package.tar.gz" "$url" || err "no se pudo descargar (¿existe el binario para ${os}-${arch}?)"
else
    err "se requiere curl o wget"
fi

tar -xzf "$tmp/package.tar.gz" -C "$tmp" || err "no se pudo extraer el paquete"
[ -f "$tmp/$BIN" ] || err "el paquete no contiene el binario '$BIN'"

# --- Install ---------------------------------------------------------------
install_dir="${INSTALL_DIR:-$HOME/.local/bin}"
mkdir -p "$install_dir" || err "no se pudo crear $install_dir"
install -m 0755 "$tmp/$BIN" "$install_dir/$BIN" || err "no se pudo instalar en $install_dir"

info "instalado en $install_dir/$BIN (${tag})"

case ":${PATH}:" in
    *":${install_dir}:"*) ;;
    *)
        printf '\nAviso: %s no está en tu PATH. Añade esta línea a tu shell:\n' "$install_dir"
        printf '    export PATH="%s:$PATH"\n\n' "$install_dir"
        ;;
esac

info "pruébalo con: $BIN models"
