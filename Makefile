ENGINE ?= qwen4-35b-a3b--m4pro-mac-metal
BUILD_TYPE ?= Release
BUILD_DIR := build/$(ENGINE)

.PHONY: help list build test clean speed quality quant scorecards

help:
	@echo "Pinpoint monorepo targets:"
	@echo "  make list                           List available engines"
	@echo "  make build ENGINE=<id>              Configure & build one engine into build/<id>"
	@echo "  make test ENGINE=<id>               Run CTest for one engine"
	@echo "  make quality ENGINE=<id>            Run standardized quality gate"
	@echo "  make speed ENGINE=<id>              Run standardized speed benchmark"
	@echo "  make quant ENGINE=<id>              Run standardized quantization audit"
	@echo "  make scorecards                     Render scorecards/README.md from latest.json files"

list:
	@ls -1 engines

build:
	cmake -S engines/$(ENGINE) -B $(BUILD_DIR) -DCMAKE_BUILD_TYPE=$(BUILD_TYPE)
	cmake --build $(BUILD_DIR) -j

test: build
	ctest --test-dir $(BUILD_DIR) --output-on-failure

clean:
	rm -rf $(BUILD_DIR)

quality:
	python3 eval/check_quality.py --engine $(ENGINE)

speed:
	python3 eval/bench_speed.py --engine $(ENGINE)

quant:
	python3 eval/eval_quant.py --engine $(ENGINE)

scorecards:
	python3 eval/render_scorecards.py
