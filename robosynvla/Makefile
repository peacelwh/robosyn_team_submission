SHELL := /bin/bash

.PHONY: preflight preflight-network setup-core setup-act setup-dp setup-pi0 setup-pi05 test
preflight:
	bash scripts/preflight.sh
preflight-network:
	bash scripts/preflight.sh --network
setup-core:
	bash scripts/setup_env.sh core
setup-act:
	bash scripts/setup_env.sh act
setup-dp:
	bash scripts/setup_env.sh dp
setup-pi0:
	bash scripts/setup_env.sh pi0
setup-pi05:
	bash scripts/setup_env.sh pi05
test:
	.conda/robosyn/bin/python -m unittest discover -s tests -v
