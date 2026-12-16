# Source after activating the Python environment:  source <checkout>/tools/andes/fpcf_e2e_run/env.sh
# Puts this checkout first on PYTHONPATH (SPECULA, iteras, the fpcf_e2e plugin and fpcf_lib) and the CUDA 12
# libraries of the environment (pip nvidia-*-cu12 packages) on LD_LIBRARY_PATH, as CuPy needs them.
E2E=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
CODE=$(cd "$E2E/../../.." && pwd)
export E2E CODE
export PYTHONPATH="$CODE:$E2E:$E2E/fpcf${PYTHONPATH:+:$PYTHONPATH}"
export SPECULA_CPU=0
_sp=$(python -c "import site; print(site.getsitepackages()[0])")
export LD_LIBRARY_PATH="$(ls -d "$_sp"/nvidia/*/lib 2>/dev/null | tr '\n' ':')$LD_LIBRARY_PATH"
unset _sp
echo "python: $(command -v python)   SPECULA: $CODE"
