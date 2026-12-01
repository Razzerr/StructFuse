#!/bin/bash
# Final 8M mechanism/ablation runs.
#
# Usage:
#   ./configs/experiment/launch_paper_8M.sh --gate          # 2 jobs, run first
#   ./configs/experiment/launch_paper_8M.sh --final-eval    # bs=1 reported numbers, after --core
#   ./configs/experiment/launch_paper_8M.sh --trufor-controls        # 2 jobs, headline controls
#   ./configs/experiment/launch_paper_8M.sh --final-eval-controls    # their bs=1 pass, those 2 only
#   ./configs/experiment/launch_paper_8M.sh --trufor-panel           # 3 jobs, TruFor 2x2 + loss cells
#   ./configs/experiment/launch_paper_8M.sh --final-eval-trufor-panel # their bs=1 pass, those 3 only
#   ./configs/experiment/launch_paper_8M.sh --aligner-gate           # 4 jobs, run first, validation only
#   ./configs/experiment/launch_paper_8M.sh --select-eval-aligner-gate # their bs=1 validation pass, no test
#   ./configs/experiment/launch_paper_8M.sh --select-train <experiment> <task> --code <ref>  # one candidate, no test
#   ./configs/experiment/launch_paper_8M.sh --select-eval <experiment> <task> --code <ref>   # its bs=1 validation pass
#   ./configs/experiment/launch_paper_8M.sh --select-rows <experiment> <task> --code <ref>   # per-chain validation rows, for CIs
#   ./configs/experiment/launch_paper_8M.sh --select-rows-aligner-gate                       # the same for the 4 gate cells
#   ./configs/experiment/launch_paper_8M.sh --ablations         # 6 jobs: the paper ablations on the frozen 2026cb stack
#   ./configs/experiment/launch_paper_8M.sh --final-eval-2026cb # bs=1 test of all 10 cells + raw ESM-2, after --ablations
#   ./configs/experiment/launch_paper_8M.sh --cap-check-2026cb --code 3c130f1  # 2 jobs: uncapped bs=1 test, full + control
#   ./configs/experiment/launch_paper_8M.sh --padding-2026cb --code 3c130f1     # 2 jobs: full + control at the training batch size
#   ./configs/experiment/launch_paper_8M.sh --smoke
#   ./configs/experiment/launch_paper_8M.sh --core
#   ./configs/experiment/launch_paper_8M.sh --supplementary
#   ./configs/experiment/launch_paper_8M.sh --all
# Add --skip-frontier when the canonical frontier_8M run already exists.
# Add --dry-run to print the launch matrix without submitting jobs.

set -euo pipefail

DRY_RUN=false
# Anything before this belongs to a previous data generation. Override with
# --min-ckpt-date if the panel is ever re-run on another rebuild.
MIN_CKPT_DATE="${MIN_CKPT_DATE:-2026-11-05}"
SKIP_FRONTIER=false
MODE=""
CODE_REF=""
SELECT_EXPERIMENT=""
SELECT_TASK=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --aligner-gate|--select-eval-aligner-gate|--select-rows-aligner-gate|--ablations|--final-eval-2026cb|--cap-check-2026cb|--padding-2026cb|--gate|--smoke|--core|--trufor-controls|--trufor-panel|--supplementary|--final-eval|--final-eval-controls|--final-eval-trufor-panel|--all)
            if [[ -n "${MODE}" ]]; then
                echo "Choose exactly one launch mode." >&2
                exit 2
            fi
            MODE="${1#--}"
            shift
            ;;
        --select-train|--select-eval|--select-rows)
            if [[ -n "${MODE}" || $# -lt 3 ]]; then
                echo "$1 takes <experiment> <task> and excludes other modes." >&2
                exit 2
            fi
            MODE="${1#--}"
            SELECT_EXPERIMENT="$2"
            SELECT_TASK="$3"
            shift 3
            ;;
        --code)
            CODE_REF="$2"
            shift 2
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --min-ckpt-date)
            MIN_CKPT_DATE="$2"
            shift 2
            ;;
        --skip-frontier)
            SKIP_FRONTIER=true
            shift
            ;;
        -h|--help)
            sed -n '2,27p' "$0"
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

if [[ -z "${MODE}" ]]; then
    echo "Choose --smoke, --core, --supplementary, or --all." >&2
    exit 2
fi

source "$(dirname "$0")/_launch_common.sh"
prepare_output_dirs
require_clean_worktree

# Choosing between configurations: from a snapshot, and never on the test set.
case "${MODE}" in
    # The 2026cb panel runs from a snapshot too: its jobs may wait in the queue
    # while the live checkout moves to another branch.
    aligner-gate|select-eval-aligner-gate|select-rows-aligner-gate|select-train|select-eval|select-rows|ablations|final-eval-2026cb|cap-check-2026cb|padding-2026cb)
        CODE_REF="${CODE_REF:-HEAD}"
        ;;
esac
if [[ -n "${CODE_REF}" ]]; then
    use_code_snapshot "${CODE_REF}"
fi

submit_training() {
    local experiment="$1"
    local job_name="$2"
    local time_limit="${3:-24:00:00}"
    local extra_args="${4:-}"
    local run_test="${5:-true}"
    local command="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python src/train.py experiment=${experiment} test=${run_test} task_name=${job_name} ${extra_args} 2>&1 | tee ${TEMP_DIR}/${job_name}.log"
    submit_job "${command}" "${job_name}" "${time_limit}" 16 "256G" >/dev/null
}

# Final reported numbers come from an eval-only pass at eval_batch_size=1: the
# model is padding-dependent, so batching makes runs with different dataset
# composition incomparable (measured: bs=1 is bit-identical across compositions,
# bs=12 differs on 18.8% of chains). validate_before_test=true so the F1
# threshold is calibrated under the policy it is applied in. Measured cost:
# ~22 min test + ~13 min validate per cell.
submit_final_eval() {
    local experiment="$1"
    local train_task="$2"
    local job_suffix="${3:-bs1}"
    local extra_args="${4:-}"
    local validate="${5:-true}"
    local time_limit="${6:-04:00:00}"
    # 1 for every reported number; "null" = the training batch size, used only to
    # measure what padding does (--padding-2026cb).
    local eval_bs="${7:-1}"
    # logs/ still holds runs from the 2025 data generation, and "newest .ckpt"
    # would silently pick one of those for any cell not yet re-run. Refuse
    # anything older than the rebuild.
    local ckpt
    # `|| true`: with `set -e -o pipefail` a missing log dir makes find exit
    # non-zero, which killed the whole launcher instead of reaching the SKIP
    # branch below. LOGS_DIR is absolute; ${REPO_ROOT} was never defined in
    # _launch_common.sh, so the old ${REPO_ROOT:-.} silently meant "./logs" and
    # only worked when invoked from the repo root.
    ckpt="$(find "${LOGS_DIR}/${train_task}" -name '*.ckpt' ! -name 'last.ckpt' \
            -newermt "${MIN_CKPT_DATE}" -printf '%T@ %p\n' 2>/dev/null \
            | sort -rn | head -1 | cut -d' ' -f2- || true)"
    if [[ -z "${ckpt}" ]]; then
        local stale
        stale="$(find "${LOGS_DIR}/${train_task}" -name '*.ckpt' ! -name 'last.ckpt' \
                 2>/dev/null | head -1 || true)"
        if [[ -n "${stale}" ]]; then
            echo "SKIP ${train_task}: only checkpoints older than ${MIN_CKPT_DATE} exist" \
                 "(e.g. ${stale}) — that is a previous data generation, not this panel." >&2
        else
            echo "SKIP ${train_task}: no checkpoint found (run not finished?)" >&2
        fi
        return
    fi
    local job_name="${train_task}_${job_suffix}"
    local command="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python src/eval.py \
experiment=${experiment} task_name=${job_name} ckpt_path=${ckpt} \
validate_before_test=${validate} data.eval_batch_size=${eval_bs} ${extra_args} logger=wandb 2>&1 | tee ${TEMP_DIR}/${job_name}.log"
    submit_job "${command}" "${job_name}" "${time_limit}" 16 "256G" >/dev/null
}

# Mirrors submit_core cell for cell; run after --core has finished.
submit_final_evals() {
    submit_final_eval "frontier_8M"                  "paper_8m_frontier_k4"
    submit_final_eval "ablation/tpl_contact_only"    "paper_8m_stage1_tpl_contact"
    submit_final_eval "ablation/no_triangle"         "paper_8m_stage2_no_triangle"
    submit_final_eval "ablation/no_dist"             "paper_8m_no_dist"
    submit_final_eval "ablation/no_templates"        "paper_8m_no_templates"
    submit_final_eval "ablation/random_retrieval"    "paper_8m_random_retrieval"
    submit_final_eval "ablation/bce_only"            "paper_8m_bce_only"
    # Submitted by launch_trufor_ablation_8M.sh --fusion-decision, but its reported
    # numbers must come from the SAME bs=1 pass as everything it is compared
    # against. Running it separately by hand is how cap_full_no_templates ended up
    # mixing protocols; the stage-E comparison would inherit that.
    submit_final_eval "ablation/trufor_fusion_with_dist" "paper_8m_trufor_full_k4"
    # B3 is attention-only: no trained weights, so no ckpt_path. It runs through
    # train.py in the core panel and does the same here, just at bs=1.
    local b3="paper_8m_esm2_raw_bs1"
    submit_job "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python src/train.py \
experiment=baseline/esm2_only test=true task_name=${b3} data.eval_batch_size=1 \
2>&1 | tee ${TEMP_DIR}/${b3}.log" "${b3}" "08:00:00" 16 "256G" >/dev/null
}

# bs=1 pass for the two Stage-E controls only. The nine finished cells already
# have theirs; re-evaluating them would burn ~5 GPU-hours to reproduce numbers
# that are deterministic and already recorded.
submit_final_eval_controls() {
    submit_final_eval "ablation/trufor_no_templates" "paper_8m_trufor_no_templates"
    submit_final_eval "ablation/trufor_no_dist"      "paper_8m_trufor_no_dist"
}

# bs=1 validation pass of one candidate; the test set stays unread.
submit_select_eval() {
    submit_final_eval "$1" "$2" "valbs1" "run_test=false"
}

# Per-chain validation rows for cluster-bootstrap CIs. The test loop runs on the
# validation split (data.test_ids points at it), so per_sample_metrics.tsv and the
# "test/*" keys of these runs describe VALIDATION chains; the test set is not read.
# The threshold is calibrated by the validate pass first, as everywhere else.
submit_select_rows() {
    submit_final_eval "$1" "$2" "valrows" \
        "run_test=true data.test_ids=${PROJECT_DIR}/data/output_splits_2026cb/val_holdout_ids.txt"
}

submit_select_rows_aligner_gate() {
    submit_select_rows "ablation/trufor_fusion_with_dist" "paper_8m_trufor_full_k4"
    submit_select_rows "ablation/trufor_no_templates"     "paper_8m_trufor_no_templates"
    submit_select_rows "ablation/trufor_global_alignment" "paper_8m_trufor_global_alignment"
    submit_select_rows "ablation/trufor_cosine_weights"   "paper_8m_trufor_cosine_weights"
}

submit_select_eval_aligner_gate() {
    submit_select_eval "ablation/trufor_fusion_with_dist" "paper_8m_trufor_full_k4"
    submit_select_eval "ablation/trufor_no_templates"     "paper_8m_trufor_no_templates"
    submit_select_eval "ablation/trufor_global_alignment" "paper_8m_trufor_global_alignment"
    submit_select_eval "ablation/trufor_cosine_weights"   "paper_8m_trufor_cosine_weights"
}

# bs=1 pass for the three --trufor-panel cells only (same reasoning as above).
submit_final_eval_trufor_panel() {
    submit_final_eval "ablation/trufor_no_triangle_with_dist" "paper_8m_trufor_no_triangle"
    submit_final_eval "ablation/trufor_no_dist_no_triangle"   "paper_8m_trufor_contact_only"
    submit_final_eval "ablation/trufor_bce_only_with_dist"    "paper_8m_trufor_bce_only"
}

submit_smoke() {
    local repro_cmd="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/smoke_repro_test.py 2>&1 | tee ${TEMP_DIR}/paper_smoke_repro.log"
    local repro_id
    repro_id="$(submit_job "${repro_cmd}" "paper_smoke_repro" "02:00:00" 16 "256G")"

    local eval_cmd="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python src/train.py experiment=frontier_8M task_name=paper_smoke_eval test=true ++trainer.max_epochs=1 ++trainer.limit_train_batches=0.01 ++trainer.limit_val_batches=10 ++trainer.limit_test_batches=10 data.num_workers=0 2>&1 | tee ${TEMP_DIR}/paper_smoke_eval.log"
    local eval_id
    eval_id="$(submit_job "${eval_cmd}" "paper_smoke_eval" "03:00:00" 16 "256G" "afterok:${repro_id}")"

    # Separate eval-only canary: no preceding fit(), so this exercises
    # DataModule.setup("validate") and val-threshold calibration for B1/B3.
    local eval_only_cmd="PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python src/train.py experiment=baseline/esm2_only task_name=paper_smoke_eval_only test=true ++trainer.limit_val_batches=2 ++trainer.limit_test_batches=2 data.num_workers=0 2>&1 | tee ${TEMP_DIR}/paper_smoke_eval_only.log"
    submit_job "${eval_only_cmd}" "paper_smoke_eval_only" "02:00:00" 16 "256G" "afterok:${eval_id}" >/dev/null
}

submit_core() {
    if [[ "${SKIP_FRONTIER}" == "true" ]]; then
        echo "Skipping paper_8m_frontier_k4 (--skip-frontier); using completed run iej9a561." >&2
    else
        submit_training "frontier_8M" "paper_8m_frontier_k4"
    fi
    submit_training "ablation/tpl_contact_only" "paper_8m_stage1_tpl_contact"
    submit_training "ablation/no_triangle" "paper_8m_stage2_no_triangle"
    submit_training "ablation/no_dist" "paper_8m_no_dist"
    submit_training "ablation/no_templates" "paper_8m_no_templates"
    submit_training "ablation/random_retrieval" "paper_8m_random_retrieval"
    submit_training "ablation/bce_only" "paper_8m_bce_only"
    submit_training "baseline/esm2_only" "paper_8m_esm2_raw" "08:00:00"
}

# Paired validation gate for a rebuilt data generation: real retrieval vs no
# templates, nothing else. Run this BEFORE --core so a broken rebuild costs two
# jobs instead of eight. Reports the absolute shift against the previous
# generation and the recomputed retrieval delta.
submit_gate() {
    submit_training "frontier_8M" "paper_8m_gate_frontier_k4"
    submit_training "ablation/no_templates" "paper_8m_gate_no_templates"
}

# The two controls the headline stack needs after Stage E selected TruFor+dist:
# a retrieval kill-switch and the (-dist,+triangle) cell, both on TruFor. The
# grouped panel stays as its own mechanism analysis and is NOT an ablation of
# TruFor; nothing here re-runs it.
# Measures the aligner and the template weights of 2026-11-06 on one data build.
# The full model and its no-template control keep their panel task names, so only
# the other two cells are extra; the control takes no templates, so it serves all.
submit_aligner_gate() {
    submit_training "ablation/trufor_fusion_with_dist" "paper_8m_trufor_full_k4" "24:00:00" "" false
    submit_training "ablation/trufor_no_templates"     "paper_8m_trufor_no_templates" "24:00:00" "" false
    submit_training "ablation/trufor_global_alignment" "paper_8m_trufor_global_alignment" "24:00:00" "" false
    submit_training "ablation/trufor_cosine_weights"   "paper_8m_trufor_cosine_weights" "24:00:00" "" false
}

submit_trufor_controls() {
    submit_training "ablation/trufor_no_templates" "paper_8m_trufor_no_templates"
    submit_training "ablation/trufor_no_dist"      "paper_8m_trufor_no_dist"
}

# Added 2026-10-14, AFTER Stage E selected TruFor: the grouped panel's
# triangle, distance x triangle and loss cells applied to the selected stack.
# Our own fusion x distance contrast showed that component effects depend on
# the fusion variant, so the grouped results cannot stand in for TruFor.
# Each config differs from `trufor_fusion_with_dist` exactly as its grouped
# counterpart differs from `frontier_8M` (test_train_eval_parity.py).
# Task names are fresh on purpose: the 2025 generation used
# paper_8m_trufor_{no_triangle_dist,no_dist_no_triangle,bce_only_dist}, whose
# log directories may still hold old checkpoints. No dilated head and no random
# retrieval: neither is part of the 2026 claims (unlike the old
# launch_trufor_ablation_8M.sh --architecture, which also trains a dilated head).
submit_trufor_panel() {
    submit_training "ablation/trufor_no_triangle_with_dist" "paper_8m_trufor_no_triangle"
    submit_training "ablation/trufor_no_dist_no_triangle"   "paper_8m_trufor_contact_only"
    submit_training "ablation/trufor_bce_only_with_dist"    "paper_8m_trufor_bce_only"
}

# The paper's ablations on the frozen 2026cb configuration (decision 2026-11-09):
# the selected stack's distance x triangle 2x2, the loss cell, the grouped-fusion
# comparison and the random-retrieval control. The full model and its no-template
# control already exist from --aligner-gate. Each cell differs from
# `trufor_fusion_with_dist` only in its intervention (test_train_eval_parity.py).
# No test during training: the reported numbers come from --final-eval-2026cb.
submit_ablations() {
    submit_training "ablation/trufor_no_dist"               "paper_8m_trufor_no_dist"          "24:00:00" "" false
    submit_training "ablation/trufor_no_triangle_with_dist" "paper_8m_trufor_no_triangle"      "24:00:00" "" false
    submit_training "ablation/trufor_no_dist_no_triangle"   "paper_8m_trufor_contact_only"     "24:00:00" "" false
    submit_training "ablation/trufor_bce_only_with_dist"    "paper_8m_trufor_bce_only"         "24:00:00" "" false
    submit_training "frontier_8M"                           "paper_8m_frontier_k4"             "24:00:00" "" false
    submit_training "ablation/trufor_random_retrieval"      "paper_8m_trufor_random_retrieval" "24:00:00" "" false
}

# bs=1 test pass for every 2026cb cell: the four aligner-gate cells, the six
# ablations and raw ESM-2 8M. MIN_CKPT_DATE keeps older generations out.
submit_final_eval_2026cb() {
    submit_final_eval "ablation/trufor_fusion_with_dist"      "paper_8m_trufor_full_k4"
    submit_final_eval "ablation/trufor_no_templates"          "paper_8m_trufor_no_templates"
    submit_final_eval "ablation/trufor_global_alignment"      "paper_8m_trufor_global_alignment"
    submit_final_eval "ablation/trufor_cosine_weights"        "paper_8m_trufor_cosine_weights"
    submit_final_eval "ablation/trufor_no_dist"               "paper_8m_trufor_no_dist"
    submit_final_eval "ablation/trufor_no_triangle_with_dist" "paper_8m_trufor_no_triangle"
    submit_final_eval "ablation/trufor_no_dist_no_triangle"   "paper_8m_trufor_contact_only"
    submit_final_eval "ablation/trufor_bce_only_with_dist"    "paper_8m_trufor_bce_only"
    submit_final_eval "frontier_8M"                           "paper_8m_frontier_k4"
    submit_final_eval "ablation/trufor_random_retrieval"      "paper_8m_trufor_random_retrieval"
    local b3="paper_8m_esm2_raw_bs1"
    submit_job "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python src/train.py \
experiment=baseline/esm2_only test=true task_name=${b3} data.eval_batch_size=1 \
2>&1 | tee ${TEMP_DIR}/${b3}.log" "${b3}" "08:00:00" 16 "256G" >/dev/null
}

# Pre-registered cap check (Methods; Supplementary Table S9b), redone on 2026cb
# because the data and the models changed. Same two checkpoints as
# --final-eval-2026cb, test only, every chain (no cap), no re-validation: the
# criterion is on P@L_long and the paired retrieval gain, both threshold-free.
# C=4/8/16 are then subset offline; the C=8 subset must reproduce the capped
# --final-eval-2026cb tables exactly. Use --code 3c130f1, the code of that pass.
# Expected ~2 h each (about 4.7x the capped test).
submit_cap_check_2026cb() {
    submit_final_eval "ablation/trufor_fusion_with_dist" "paper_8m_trufor_full_k4" "capfull" \
        "data.max_chains_per_cluster=null" false "08:00:00"
    submit_final_eval "ablation/trufor_no_templates" "paper_8m_trufor_no_templates" "capfull" \
        "data.max_chains_per_cluster=null" false "08:00:00"
}

# Padding dependence on 2026cb (Supplementary Table S9c): the reported checkpoints
# of the full model and its control, tested at the training batch size (12) with
# the threshold calibrated at that batch size, exactly as the training-time test
# of the previous measurement. Set against their bs=1 pass (--final-eval-2026cb).
# The 650M and 3B trainings already ran their test at the training batch size, so
# they need no job. Use --code 3c130f1, the code of the bs=1 pass.
submit_padding_2026cb() {
    submit_final_eval "ablation/trufor_fusion_with_dist" "paper_8m_trufor_full_k4"      "bs12" "" true "04:00:00" null
    submit_final_eval "ablation/trufor_no_templates"     "paper_8m_trufor_no_templates" "bs12" "" true "04:00:00" null
}

# NOTE: --supplementary is a MIXED bag, not a grouped panel and not a TruFor one:
# standard-concat fusion, the historical dist-less TruFor (A2, confounded), a
# dilated head and the k-sweep. After Stage E it is not a ready panel for the
# selected stack. Running it would only support claims — K-robustness, head
# comparison — that the manuscript has to actually make, on TruFor.
submit_supplementary() {
    submit_training "ablation/standard_fusion" "paper_8m_standard_fusion"
    submit_training "ablation/trufor_fusion" "paper_8m_trufor_fusion"
    submit_training "ablation/dilated_head" "paper_8m_dilated_head"
    submit_training "ablation/k1_templates" "paper_8m_k1"
    submit_training "ablation/k8_templates" "paper_8m_k8"
    submit_training "ablation/k16_templates" "paper_8m_k16"
}

echo "8M paper launcher, mode=${MODE}, commit=$(git_commit), dry_run=${DRY_RUN}, skip_frontier=${SKIP_FRONTIER}"
case "${MODE}" in
    aligner-gate)
        submit_aligner_gate
        ;;
    select-eval-aligner-gate)
        submit_select_eval_aligner_gate
        ;;
    select-train)
        # 72 h: the larger head with recycling runs about an hour per epoch.
        submit_training "${SELECT_EXPERIMENT}" "${SELECT_TASK}" "72:00:00" "" false
        ;;
    select-eval)
        submit_select_eval "${SELECT_EXPERIMENT}" "${SELECT_TASK}"
        ;;
    select-rows)
        submit_select_rows "${SELECT_EXPERIMENT}" "${SELECT_TASK}"
        ;;
    select-rows-aligner-gate)
        submit_select_rows_aligner_gate
        ;;
    ablations)
        submit_ablations
        ;;
    final-eval-2026cb)
        submit_final_eval_2026cb
        ;;
    cap-check-2026cb)
        submit_cap_check_2026cb
        ;;
    padding-2026cb)
        submit_padding_2026cb
        ;;
    gate)
        submit_gate
        ;;
    trufor-controls)
        submit_trufor_controls
        ;;
    final-eval)
        submit_final_evals
        ;;
    final-eval-controls)
        submit_final_eval_controls
        ;;
    trufor-panel)
        submit_trufor_panel
        ;;
    final-eval-trufor-panel)
        submit_final_eval_trufor_panel
        ;;
    smoke)
        submit_smoke
        ;;
    core)
        submit_core
        ;;
    supplementary)
        submit_supplementary
        ;;
    all)
        submit_core
        submit_supplementary
        ;;
esac
