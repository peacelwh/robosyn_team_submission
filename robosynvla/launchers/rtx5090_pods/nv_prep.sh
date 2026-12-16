#!/bin/bash
# nv_prep.sh — NVIDIA graphics userspace (GLX/EGL/Vulkan ICD + OptiX/rtcore + compute) matching the pod's kernel driver.
# Sources, in order: Ubuntu driver debs of the exact version from the tuna mirror (any suite: the libraries are the same
# binaries), NVIDIA's CUDA apt repo, then the .run installer. Result cached as /shared/robosyn/eval5090/nvidia_userspace_<drv>.tar.
set -u
R=/opt/robosyn_local/wenhao/RoboSynVLA; D=/shared/robosyn/eval5090; ROOT=$R/data/nvidia-userspace
DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1); BR=${DRV%%.*}; DRE=${DRV//./\\.}
log(){ echo "$(date '+%F %T') $*"; }
rm -rf $ROOT; mkdir -p $ROOT; cd $ROOT
T=https://mirrors.tuna.tsinghua.edu.cn/ubuntu/pool/restricted/n
getdeb(){ local pkg=$1 arch=$2 out=$3 idx f pool suite u
  for pool in nvidia-graphics-drivers-$BR nvidia-graphics-drivers-$BR-server; do
    idx=$(curl -s -m 40 $T/$pool/)
    for suite in 24.04 25.04 25.10 22.04 20.04; do
      f=$(echo "$idx" | grep -oE "${pkg}(-server)?_${DRE}-0ubuntu0\.${suite//./\\.}\.[0-9]+_${arch}\.deb" | sort -V | tail -1)
      [ -n "$f" ] && wget -q -O $out $T/$pool/$f && [ -s $out ] && { log "$out <- tuna/$pool/$f"; return 0; }
    done
  done
  for u in https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64 https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64; do
    wget -q -O $out $u/${pkg}_${DRV}-0ubuntu1_${arch}.deb && [ -s $out ] && { log "$out <- $u"; return 0; }
  done
  rm -f $out; return 1; }
LIB=$ROOT/root/usr/lib/x86_64-linux-gnu
if getdeb libnvidia-gl-$BR amd64 libnvidia-gl-${BR}_${DRV}-0ubuntu1_amd64.deb && getdeb libnvidia-common-$BR all libnvidia-common-${BR}_${DRV}-0ubuntu1_all.deb; then
  getdeb libnvidia-extra-$BR amd64 extra.deb || log "no extra deb"; getdeb libnvidia-compute-$BR amd64 compute.deb || log "no compute deb"
  ROBOSYN_NVIDIA_DISTRO=ubuntu2404 bash $R/scripts/setup_nvidia_userspace.sh || { log SETUP_FAIL; exit 2; }
  for d in extra.deb compute.deb; do [ -s $d ] && dpkg-deb -x $d root; done
else
  log "no debs found; trying the .run installer"; RUN=NVIDIA-Linux-x86_64-$DRV.run; ok=
  for u in https://download.nvidia.com/XFree86/Linux-x86_64/$DRV/$RUN https://us.download.nvidia.com/XFree86/Linux-x86_64/$DRV/$RUN https://cn.download.nvidia.com/XFree86/Linux-x86_64/$DRV/$RUN https://international.download.nvidia.com/XFree86/Linux-x86_64/$DRV/$RUN; do
    wget -q -O $RUN --user-agent='Mozilla/5.0 (X11; Linux x86_64)' $u && [ "$(stat -c %s $RUN)" -gt 100000000 ] && { ok=1; log "run <- $u ($(stat -c %s $RUN) bytes)"; break; }
  done
  [ -n "$ok" ] || { log RUN_FAIL; exit 3; }
  sh $RUN --extract-only --target nvrun > /dev/null 2>&1 || { log EXTRACT_FAIL; exit 3; }
  mkdir -p $LIB; cp -a nvrun/lib*.so.$DRV $LIB/; cp -a nvrun/libnvidia-egl-gbm.so.* nvrun/libnvidia-egl-wayland.so.* $LIB/ 2>/dev/null
  for v in $LIB/lib*.so.$DRV; do ln -sfn "$(basename $v)" "${v%.so.$DRV}.so.0"; done
  printf '{\n "file_format_version" : "1.0.0",\n "ICD": { "library_path": "%s/libGLX_nvidia.so.0", "api_version" : "1.3.242" }\n}\n' "$LIB" > nvidia_icd.json
  printf '{\n "file_format_version" : "1.0.0",\n "ICD" : { "library_path" : "%s/libEGL_nvidia.so.0" }\n}\n' "$LIB" > 10_nvidia_egl.json
  cat > env.sh <<ENV
export ROBOSYN_NVIDIA_USERSPACE_DIR="$ROOT"
export ROBOSYN_NVIDIA_USERSPACE_LIB="$LIB"
export LD_LIBRARY_PATH="$LIB\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
export VK_ICD_FILENAMES="$ROOT/nvidia_icd.json"
export VK_DRIVER_FILES="$ROOT/nvidia_icd.json"
export __EGL_VENDOR_LIBRARY_FILENAMES="$ROOT/10_nvidia_egl.json"
ENV
  rm -rf nvrun $RUN
fi
for v in $LIB/lib*.so.$DRV; do b=$(basename $v); n=${b%.so.$DRV}; [ -e $LIB/$n.so.1 ] || ln -sfn $b $LIB/$n.so.1; done
log "libs: $(ls $LIB | grep -E 'GLX_nvidia|EGL_nvidia|glcore|eglcore|glsi|glvkspirv|tls|nvoptix|rtcore|ptxjit|nvvm|libcuda\.so' | tr '\n' ' ')"
( . $ROOT/env.sh; $R/.conda/robosyn/bin/python - <<'PY'
import ctypes, os
lib = ctypes.CDLL(os.path.join(os.environ["ROBOSYN_NVIDIA_USERSPACE_LIB"], "libGLX_nvidia.so.0"))
v = ctypes.c_uint32(6); f = lib.vk_icdNegotiateLoaderICDInterfaceVersion; f.argtypes = [ctypes.POINTER(ctypes.c_uint32)]; f.restype = ctypes.c_int32
print("vk_icdNegotiate ->", f(ctypes.byref(v)), "iface", v.value)
PY
) 2>&1 | tail -2
tar -C $R/data -cf $D/nvidia_userspace_$DRV.tar.part nvidia-userspace && mv $D/nvidia_userspace_$DRV.tar.part $D/nvidia_userspace_$DRV.tar
log "NV_PREP_DONE cached $D/nvidia_userspace_$DRV.tar"
