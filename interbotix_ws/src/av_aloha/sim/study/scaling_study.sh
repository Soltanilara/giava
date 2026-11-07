#!/usr/bin/env bash
# The peg-insertion data study, step by step.  PRINTS the commands; runs
# nothing unless GO=1.  Run one step at a time:
#
#     SIM_ROOT=/data/devi/giava_sim bash sim/study/scaling_study.sh pools       # look
#     SIM_ROOT=/data/devi/giava_sim GO=1 bash sim/study/scaling_study.sh pools  # do
#
# Steps (see docs/SIM_PEG_STUDY.md for the why of each):
#   check     selftest (12 checks) -- always first, and after any sim change
#   pools     simulate: 10k clean expert, 2.5k perturbed (DART), 1k play
#   render    datasets: expert 10 / 100 / 1k / 10k (nested), and expert + DART mixes
#   train     one flow-matching policy per dataset, same recipe for all
#   eval      every checkpoint on the val scenes; the chosen ones on test
#   dagger    one intervention round on top of the best small-data policy
#
# Envs: generate / render in gym_av312 or vla312; train / eval / dagger need
# vla312 (the flow policy uses CLIP from transformers).
set -euo pipefail

if [ -z "${SIM_ROOT:-}" ]; then
    echo "set SIM_ROOT to a disk with room: the 10k render alone is about 200 GB with the default"
    echo "video settings, about 50 GB with GIAVA_VIDEO_GOP=10 (lara98's / has under 10 GB free)"
    exit 1
fi
GO="${GO:-0}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAIN="$(cd "$HERE/../../../../policy_training" && pwd)/train_real.py"

POOLS="$SIM_ROOT/pools"
DATA="$SIM_ROOT/datasets"
RUNS="$SIM_ROOT/runs"
WORKERS="${WORKERS:-16}"          # CPU processes for generate / render
STEPS="${STEPS:-60000}"           # the same for every dataset size; see the doc
BATCH="${BATCH:-32}"
CAMS="top_scene low_scene right_wrist"
SIZES="10 100 1000 10000"

run() {
    echo "+ $*"
    if [ "$GO" = "1" ]; then "$@"; fi
}

step="${1:-}"
case "$step" in
check)
    run python "$HERE/selftest.py"
    ;;
pools)
    ## seeds 0..N-1 in every pool: the same scenes, so pools are paired
    run python "$HERE/generate.py" --source expert    --n 10000 --out "$POOLS/expert"    --workers "$WORKERS"
    run python "$HERE/generate.py" --source perturbed --n 2500  --out "$POOLS/perturbed" --workers "$WORKERS"
    run python "$HERE/generate.py" --source play      --n 1000  --out "$POOLS/play"      --workers "$WORKERS"
    ;;
render)
    for n in $SIZES; do
        run python "$HERE/render_dataset.py" --take "$POOLS/expert:$n" --out "$DATA/expert_$n" \
            --cameras $CAMS --workers "$WORKERS"
    done
    ## the correction-data arm: base demos + DART episodes, 4:1
    for n in 100 1000; do
        run python "$HERE/render_dataset.py" --take "$POOLS/expert:$n" --take "$POOLS/perturbed:$((n / 4))" \
            --out "$DATA/expert_${n}_dart_$((n / 4))" --cameras $CAMS --workers "$WORKERS"
    done
    ;;
train)
    for ds in "$DATA"/expert_*; do
        name="$(basename "$ds")"
        run python "$TRAIN" --root "$ds" --policy flow --steps "$STEPS" --batch-size "$BATCH" \
            --num-workers 12 --save-freq 10000 --output-dir "$RUNS/$name"
    done
    ;;
eval)
    for run_dir in "$RUNS"/*; do
        for ck in "$run_dir"/checkpoints/[0-9]*; do
            run python "$HERE/eval_policy.py" --checkpoint "$ck/pretrained_model" --split val --episodes 100
        done
    done
    echo "# pick each run's checkpoint on VAL, then score only that one on TEST:"
    echo "#   python $HERE/eval_policy.py --checkpoint <chosen>/pretrained_model --split test --episodes 200"
    echo "#   python $HERE/eval_policy.py --compare <evalA> <evalB>      # paired, same scenes"
    ;;
dagger)
    ## one intervention round: the 100-demo policy drives, the oracle takes
    ## over, the expert recovers and hands back.  Seeds 100000+ so these
    ## scenes are new to the policy too.
    base="$RUNS/expert_100/checkpoints/last/pretrained_model"
    run python "$HERE/generate.py" --source policy --checkpoint "$base" --n 200 --seed-start 100000 \
        --out "$POOLS/dagger_r1_expert100" --handback recovered --workers 2 --gpus 0 1
    run python "$HERE/render_dataset.py" --take "$POOLS/expert:100" --take "$POOLS/dagger_r1_expert100:200:all" \
        --out "$DATA/expert_100_dagger_r1" --cameras $CAMS --workers "$WORKERS"
    run python "$TRAIN" --root "$DATA/expert_100_dagger_r1" --policy flow --steps "$STEPS" \
        --batch-size "$BATCH" --num-workers 12 --save-freq 10000 --output-dir "$RUNS/expert_100_dagger_r1"
    ;;
*)
    sed -n '2,20p' "$0"
    exit 1
    ;;
esac
[ "$GO" = "1" ] || echo "# (printed only -- GO=1 to run)"
