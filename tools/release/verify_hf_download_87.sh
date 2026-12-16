#!/bin/bash
# Download Bluexxx/pi05_robosyn_all10@<rev> on 87-1 through hf-mirror into a fresh directory (the same snapshot_download
# path download_checkpoints.sh uses, with HF_HUB_DISABLE_XET=1: Xet-stored files otherwise need huggingface.co) and compare every file byte-for-byte with the evaluated export on 87.
REV=${1:?revision}; E=${2:?export name}
perl -e 'alarm 14400; exec @ARGV' ssh -o ConnectTimeout=20 -o ServerAliveInterval=30 87-1-via-4090 "cd /workspace/RoboSynVLA; D=/workspace/hf_verify_\${RANDOM}_${REV:0:8}; mkdir -p \$D
for try in 1 2 3 4 5 6; do HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 upstream/policy/pi05/.venv/bin/python - > \$D/dl_\$try.log 2>&1 <<PY && { tail -1 \$D/dl_\$try.log; break; }
from huggingface_hub import snapshot_download
p = snapshot_download('Bluexxx/pi05_robosyn_all10', revision='$REV', local_dir='\$D/snap')
print('downloaded to', p)
PY
echo \"try \$try failed at \$(date +%H:%M): \$(tail -1 \$D/dl_\$try.log | cut -c1-160)\"; sleep 600; done
cd \$D/snap && find . -type f ! -path './.cache/*' ! -name .gitattributes | sort > \$D/files.txt; n=\$(wc -l < \$D/files.txt)
bad=0; while read f; do cmp -s \"\$f\" /workspace/RoboSynVLA/exports/$E/\"\$f\" || { echo DIFF \$f; bad=\$((bad+1)); }; done < \$D/files.txt
m=\$(cd /workspace/RoboSynVLA/exports/$E && find . -type f | wc -l)
echo \"files downloaded=\$n export=\$m differing=\$bad\"; [ \$bad = 0 ] && [ \$n = \$m ] && echo DOWNLOAD_IDENTICAL; echo \"dir: \$D\""
