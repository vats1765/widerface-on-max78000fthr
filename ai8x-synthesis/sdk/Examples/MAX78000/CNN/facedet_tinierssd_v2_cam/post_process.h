/******************************************************************************
 * Copyright (C) 2023-2024 Analog Devices, Inc.
 * Licensed under the Apache License, Version 2.0 (the "License").
 ******************************************************************************/
/*
 * post_process.h -- v2 (ai85tinierssdfacev2) SSD decode for the FTHR camera demo.
 *
 * Adapted from the official facedet_tinierssd post_process (2-head, 1246 priors)
 * to the v2 model's FOUR detection heads / 6230 priors / 2 classes, matching
 * TinierSSDFaceV2.create_prior_boxes + detect_objects EXACTLY:
 *   heads (in concat order): fire4, fire9, fire10, conv12_2
 *   fmap (H,W):              56x42, 28x21, 14x10, 7x5
 *   obj_scales:              0.15,  0.30,  0.50,  0.75
 *   aspect_ratios:           (1.0, 0.75)  for every head
 *   priors:                  56*42*2 + 28*21*2 + 14*10*2 + 7*5*2
 *                            = 4704 + 1176 + 280 + 70 = 6230
 *   classes:                 2  (0 = background, 1 = face)
 *   decode variances:        center 0.1 (g*prior/10), size 0.2 (exp(g/5)); loc int8/128
 * The SSD decode math (gcxgcy_to_cxcy, cxcy_to_xy, softmax /128) is byte-identical
 * to the original -- only the head geometry, prior count, class count and the CNN
 * output SRAM addresses change.
 */
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

#define MULT(x, y) ((x) * (y))
#define MIN(x, y) (((x) < (y)) ? (x) : (y))
#define MAX(x, y) (((x) > (y)) ? (x) : (y))

#define NUM_HEADS 4
#define NUM_ANCHORS 2 // aspect ratios per cell
#define NUM_CLASSES 2 // 0 = background, 1 = face

#define LOC_DIM 4 // (dcx, dcy, dw, dh)

#define IMAGE_SIZE_X 168 // CNN input width  (portrait)
#define IMAGE_SIZE_Y 224 // CNN input height (portrait)

#define NUM_PRIORS 6230

// Detection: keep up to MAX_PRIORS boxes, suppress overlaps above MAX_ALLOWED_OVERLAP.
// (The original demo shipped MAX_PRIORS=1 / overlap=1 => single box, no real NMS;
//  v2 enables modest multi-box NMS. Both are tunable.)
#define MAX_PRIORS 16
#define MIN_CLASS_SCORE 32768 // face softmax >= ~0.5*65536 (Q16). Lower for more recall.
#define MAX_ALLOWED_OVERLAP 0.45f // IoU NMS threshold

void get_priors(void);
void localize_objects(void);
