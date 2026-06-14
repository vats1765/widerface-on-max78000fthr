/******************************************************************************
 * Copyright (C) 2023-2024 Analog Devices, Inc.
 * Licensed under the Apache License, Version 2.0 (the "License").
 ******************************************************************************/
/*
 * post_process.h -- ai85tinierssdface640 (640x480 GRAYSCALE) SSD decode, FTHR camera.
 *
 * Matches TinierSSDFace640.create_prior_boxes + detect_objects:
 *   heads (concat order): fire4, fire9, fire10, conv12_2
 *   fmap (H,W):           60x80, 30x40, 15x20, 7x10
 *   obj_scales:           0.025, 0.055, 0.12, 0.26
 *   aspect_ratios:        (1.0, 0.75)  every head
 *   priors:               60*80*2 + 30*40*2 + 15*20*2 + 7*10*2
 *                         = 9600 + 2400 + 600 + 140 = 12740
 *   classes:              2 (0=background, 1=face)
 *   decode variances:     center 0.1 (g*prior/10), size 0.2 (exp(g/5))
 *
 * IMPORTANT per-head OUTPUT SHIFTS (from the generated cnn_unload):
 *   loc heads are stored <<3  -> real offset = int8 * 8 / 128 = int8 / 16   (LOC_DIV)
 *   cls heads are stored <<4  -> real logit  = int8 * 16 / 128 = int8 / 8   (CLS_DIV)
 * These are model-specific; using /128 (as for a shift-0 net) would crush the
 * boxes and flatten the softmax. Re-derive if the network is regenerated.
 */
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

#define MIN(x, y) (((x) < (y)) ? (x) : (y))
#define MAX(x, y) (((x) > (y)) ? (x) : (y))

#define NUM_HEADS 4
#define NUM_ANCHORS 2
#define NUM_CLASSES 2 // 0=background, 1=face
#define LOC_DIM 4     // (dcx, dcy, dw, dh)

#define IMAGE_SIZE_X 640
#define IMAGE_SIZE_Y 480
#define NUM_PRIORS 12740

#define LOC_DIV 16.0f // loc int8 -> real offset (output shift <<3)
#define CLS_DIV 8.0f  // cls int8 -> real logit  (output shift <<4)

// Detection / NMS (tunable). 640gray is a confident 68.5%-mAP model, so 0.5 is a
// reasonable starting threshold (unlike v2). Lower for more recall.
#define MAX_PRIORS 24
// NOTE: live max face score only reaches ~0.12-0.22 and "detections" at thr<=0.1 are
// tiny edge-anchor NOISE that don't track the face -> the model is not meaningfully
// detecting live. Streaming/decode/addresses/luma/orientation all verified OK; the
// remaining suspect is FIFO input packing vs the generated KAT load_input, or QAT model
// quality. Resolve that before trusting this threshold.
#define MIN_FACE_SCORE 0.30f
#define MAX_ALLOWED_OVERLAP 0.45f // IoU NMS threshold

void get_priors(void);
void localize_objects(void);
