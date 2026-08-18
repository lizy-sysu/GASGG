#!/bin/bash 

export CUDA_VISIBLE_DEVICES=0
export NUM_GUP=1

MODEL_NAME='LOBB_GASGG3_sgdet_test'
path="Checkpoints/${MODEL_NAME}/"
mkdir -p "$path"

#  "PRE_Wei/OBB_swin_L_OBD.pth" \
python3 \
  tools/relation_train_net.py \
  --config-file "configs/e2e_relation_X_101_32_8_FPN_1x_trans_base.yaml" \
  --mm_config "configs/RSOBB/STAR_obb_sgdet.py" \
  --mm_weight "/home/heda/lzy/SGG-ToolKit/Checkpoints/LOBB_GASGG_sgdet_train/GASGG_sgdet.pth" \
  MODEL.ROI_RELATION_HEAD.USE_GT_BOX False \
  MODEL.ROI_RELATION_HEAD.USE_GT_OBJECT_LABEL False \
  MODEL.ROI_RELATION_HEAD.PREDICT_USE_BIAS True \
  MODEL.ROI_RELATION_HEAD.GLOBAL_CONTEXT.ENABLED False \
  MODEL.ROI_RELATION_HEAD.PREDICT_USE_SEMANTIC_FILTER False \
  MODEL.ROI_RELATION_HEAD.PREDICT_USE_LPG_SUM_PRE_FEAT True \
  MODEL.ROI_RELATION_HEAD.PREDICTOR RPCM \
  MODEL.ROI_RELATION_HEAD.SGG_RESULT "$path" \
  DATALOADER.NUM_WORKERS 0 \
  SOLVER.WARMUP_ITERS 500 \
  DTYPE "float32" \
  GLOVE_DIR glove\
  SOLVER.IMS_PER_BATCH 1 TEST.IMS_PER_BATCH $NUM_GUP \
  SOLVER.MAX_ITER 10000 SOLVER.BASE_LR 1e-3 \
  SOLVER.SCHEDULE.TYPE WarmupMultiStepLR \
  MODEL.ROI_RELATION_HEAD.BATCH_SIZE_PER_IMAGE 512 \
  SOLVER.STEPS "(6000, 8500)" SOLVER.VAL_PERIOD 1000 \
  SOLVER.CHECKPOINT_PERIOD 1000  \
  OUTPUT_DIR "$path" \
  SOLVER.PRE_VAL False \
  SOLVER.GRAD_NORM_CLIP 5.0 \
  Type "Large_RS_OBB"  \
  filter_method "PPG" \
  Only_test True \
  test_outpath "$path";