set -e
cd /lr/mlt_meanflow
source env.sh
export CUDA_VISIBLE_DEVICES='' MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
exec nice -n 19 taskset -c 12,16,20,24,28,32,36,40,44,48,102,106,110,114,118,126,130,134,138,142 "$PY" -u src/gmm_f23.py
