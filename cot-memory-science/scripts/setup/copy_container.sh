#!/usr/bin/env bash
# Copia el contenedor vLLM validado de changazo a /share/data3/jcullen y arma un
# entorno Apptainer aislado y propio (binario + wrapper "patched" + hf_cache).
# Correr en el LOGIN NODE (pinky). Adaptado de pinky-cluster-use/.../install_vllm_changazo.sh
set -euo pipefail

TARGET_USER="jcullen"
SOURCE_DIR="/share/data3/changazo"
USER_DIR="/share/data3/${TARGET_USER}"
FORCE="${1:-}"

copy() {
  local src="$1" dst="$2"
  [[ -r "$src" ]] || { echo "ERROR: no puedo leer $src" >&2; exit 1; }
  if [[ -e "$dst" && "$FORCE" != "--force" ]]; then echo "OK: ya existe $dst"; return; fi
  mkdir -p "$(dirname "$dst")"; cp -a "$src" "$dst"; echo "Copiado: $src -> $dst"
}

echo "Instalando entorno vLLM aislado para ${TARGET_USER} en ${USER_DIR}"
mkdir -p "${USER_DIR}"/{containers,bin,libexec/apptainer/bin,etc/apptainer,hf_cache,benchmarks,logs,results,jobs}
# apptainer infiere su localstatedir del prefijo del binario -> hace falta el session dir.
mkdir -p "${USER_DIR}/var/lib/apptainer/mnt/session"

# Imagen validada (vLLM 0.19.1) + binario apptainer + libexec.
copy "${SOURCE_DIR}/containers/vllm.sif" "${USER_DIR}/containers/vllm.sif"
copy "${SOURCE_DIR}/bin/apptainer" "${USER_DIR}/bin/apptainer"
mkdir -p "${USER_DIR}/libexec/apptainer/bin"
cp -a "${SOURCE_DIR}/libexec/apptainer/bin/." "${USER_DIR}/libexec/apptainer/bin/" 2>/dev/null || true

# Config de apptainer del sistema (linkeada).
if compgen -G "/etc/apptainer/*" > /dev/null; then
  for item in /etc/apptainer/*; do ln -sfn "$item" "${USER_DIR}/etc/apptainer/$(basename "$item")"; done
fi

# Wrapper "patched": crea /tmp/resolv.conf (los nodos de cómputo no lo tienen) y
# exec'ea NUESTRO apptainer.
cat > "${USER_DIR}/bin/apptainer-patched" <<WRAP
#!/usr/bin/env bash
[ -r /tmp/resolv.conf ] || echo "nameserver 8.8.8.8" > /tmp/resolv.conf 2>/dev/null || true
exec ${USER_DIR}/bin/apptainer "\$@"
WRAP
chmod +x "${USER_DIR}/bin/apptainer-patched"
echo "OK: wrapper en ${USER_DIR}/bin/apptainer-patched"

echo "Listo. Próximo paso: descargar modelos y datasets (scripts/setup/download_models.py, cache_datasets.py)."
