# TokenSpeed settings. Sourced by setup.sh, serve.sh, stop.sh and run_rival.sh.
RV_NAME=tokenspeed
RV_PORT=${TS_PORT:-8100}
RV_HEALTH=/readiness              # TokenSpeed guides/launching: "curl ... http://127.0.0.1:8000/readiness"
RV_VARIANTS="best lossless"
RV_MARK=""                        # native OpenAI-compatible server: no "adapter" mark
TS_VENV=${TS_VENV:-$RV_ROOT/tokenspeed/venv}
