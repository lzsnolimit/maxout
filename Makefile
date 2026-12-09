ENGINE ?= apple-m4pro-macos-metal/qwen4-35b-a3b
BUILD_TYPE ?= Release
BUILD_DIR := build/$(ENGINE)
# HTTP target of the speed and quality harness. An engine with a production_port in its engine.json has no default.
SERVER_URL ?=

.PHONY: help list build test clean speed quality quant scorecards setup-hooks

help:
	@echo "Maxout monorepo targets:"
	@echo "  make list                               List available <hardware>/<model> engines"
	@echo "  make build ENGINE=<hw>/<model>          Configure & build one engine into build/<hw>/<model>"
	@echo "  make test ENGINE=<hw>/<model>           Run CTest for one engine"
	@echo "  make quality ENGINE=<hw>/<model>        Run standardized quality gate"
	@echo "  make speed ENGINE=<hw>/<model>          Run standardized speed benchmark"
	@echo "  make quant ENGINE=<hw>/<model>          Run standardized quantization audit"
	@echo "  make scorecards                         Render scorecards/README.md from latest.json files"
	@echo "  make setup-hooks                        Configure local git identity and .githooks guard"

list:
	@find engines -mindepth 2 -maxdepth 2 -type d | sed 's|^engines/||' | sort

build:
	cmake -S engines/$(ENGINE) -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=$(BUILD_TYPE)
	cmake --build $(BUILD_DIR) -j

test: build
	ctest --test-dir $(BUILD_DIR) --output-on-failure

clean:
	rm -rf $(BUILD_DIR)

quality:
	python3 eval/check_quality.py --engine $(ENGINE) $(if $(SERVER_URL),--server-url $(SERVER_URL))

speed:
	python3 eval/bench_speed.py --engine $(ENGINE) $(if $(SERVER_URL),--server-url $(SERVER_URL))

quant:
	python3 eval/eval_quant.py --engine $(ENGINE)

scorecards:
	python3 eval/render_scorecards.py

setup-hooks:
	git config user.name "lzsnolimit"
	git config user.email "lzsnolimit@gmail.com"
	git config core.hooksPath .githooks
	chmod +x .githooks/pre-commit .githooks/commit-msg .githooks/pre-push .githooks/check_identity.py
	@echo "Configured local git identity (lzsnolimit) and .githooks contributor guard."
