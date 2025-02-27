if [ "$#" -ne 5 ]; then
  echo "Usage: $0 <model> <results_suffix> <input_tokens> <output_tokens> <parallel_requests>"
  exit 1
fi

model=$1
results_suffix=$2
input_tokens=$3
output_tokens=$4
parallel_requests=$5


results_dir="$(pwd)/result/results-$results_suffix"

LLMPERF_DIR=/pvc/data-hjkim/llmperf
cd $LLMPERF_DIR


scenario="$input_tokens.$output_tokens.$parallel_requests"

export OPENAI_API_KEY="token-abc123"
export OPENAI_API_BASE="http://localhost:8000/v1"

python token_benchmark_ray.py \
  --model $model \
  --mean-input-tokens $input_tokens \
  --stddev-input-tokens 0 \
  --mean-output-tokens $output_tokens \
  --stddev-output-tokens 0 \
  --num-concurrent-requests $parallel_requests \
  --max-num-completed-requests 2 \
  --timeout 7200 \
  --results-dir "$results_dir/$scenario" \
  --llm-api openai \
  --additional-sampling-params '{}'

cd -
