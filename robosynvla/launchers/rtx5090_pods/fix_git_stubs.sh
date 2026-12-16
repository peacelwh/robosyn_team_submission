#!/bin/bash
# The 87 code.tar carries submodule gitlinks without the .git/modules data; the eval scripts call git for run manifests.
R=/opt/robosyn_local/wenhao/RoboSynVLA
for d in $R $R/upstream $R/EmbodiChain; do git -C "$d" rev-parse HEAD >/dev/null 2>&1 && continue; [ -f "$d/.git" ] && rm -f "$d/.git"; git -C "$d" init -q && git -C "$d" -c user.email=pod@local -c user.name=pod commit -q --allow-empty -m "pod copy from 87 code.tar 2026-10-28 (stub history)"; done
