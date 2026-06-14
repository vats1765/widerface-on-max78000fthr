/******************************************************************************
 * Copyright (C) 2023-2024 Analog Devices, Inc.
 * Licensed under the Apache License, Version 2.0 (the "License").
 ******************************************************************************/
/*
 * post_process.c -- v2 (ai85tinierssdfacev2) SSD decode, FTHR camera demo.
 * See post_process.h for the head/prior/class spec. Reads the CNN output heads
 * directly from accelerator SRAM (the same addresses the generated cnn_unload()
 * sources from), decodes against the v2 priors, runs NMS, prints boxes over UART.
 */
#include "post_process.h"
#include "mxc_device.h"
#include "mxc.h"

// ---- v2 head geometry (concat order: fire4, fire9, fire10, conv12_2) ----
// dims[h] = { H (rows), W (cols) }
static const int dims[NUM_HEADS][2] = { { 56, 42 }, { 28, 21 }, { 14, 10 }, { 7, 5 } };
static const float scales[NUM_HEADS] = { 0.15f, 0.30f, 0.50f, 0.75f }; // obj_scales
static const float ars[NUM_ANCHORS] = { 1.0f, 0.75f };                 // aspect ratios
// priors before head h: {0, 4704, 5880, 6160}; cells per head: {2352, 588, 140, 35}
static const int head_offset[NUM_HEADS] = { 0, 4704, 5880, 6160 };
static const int head_cells[NUM_HEADS] = { 2352, 588, 140, 35 };

// ---- CNN output SRAM addresses (from facedet_tinierssd_v2/cnn.c cnn_unload) ----
// LOC heads: 8 channels (2 anchors x 4 coords). Each anchor's 4 coords are the 4
// bytes of one 32-bit word; anchor 0 lives on procs 0-3, anchor 1 on procs 4-7
// (the +0x8000 quadrant). loc_base[h][a] + cell*4 -> [dcx,dcy,dw,dh] for that anchor.
static volatile int8_t *const loc_base[NUM_HEADS][NUM_ANCHORS] = {
    { (int8_t *)0x50400000, (int8_t *)0x50408000 }, // fire4
    { (int8_t *)0x504024c0, (int8_t *)0x5040a4c0 }, // fire9
    { (int8_t *)0x50402df0, (int8_t *)0x5040adf0 }, // fire10
    { (int8_t *)0x50403020, (int8_t *)0x5040b020 }, // conv12_2
};
// CLS heads: 4 channels (2 anchors x 2 classes) fit in one 32-bit word:
// cl_base[h] + cell*4 -> [a0_bg, a0_face, a1_bg, a1_face].
static volatile int8_t *const cl_base[NUM_HEADS] = {
    (int8_t *)0x50410000, // fire4
    (int8_t *)0x504124c0, // fire9
    (int8_t *)0x50412df0, // fire10
    (int8_t *)0x50413020, // conv12_2
};

// ---- model-output staging ----
static int8_t prior_locs[LOC_DIM * NUM_PRIORS];  // [dcx,dcy,dw,dh] per prior (int8)
static uint16_t prior_face[NUM_PRIORS];          // face softmax score, Q16 (0 if < bg)

uint8_t box[4]; // x1,y1,x2,y2 in CNN-input pixel coords (set to top survivor)
volatile uint8_t face_detected = 0;

// prior_idx <-> (head, cell, anchor). Priors are head-major, then cell (row-major
// H outer / W inner), then anchor innermost -- matching create_prior_boxes().
static inline int get_prior_idx(int head, int cell, int anchor)
{
    return head_offset[head] + cell * NUM_ANCHORS + anchor;
}

static void get_indices(int *head, int *cell, int *anchor, int prior_idx)
{
    int h = NUM_HEADS - 1;
    for (int k = 0; k < NUM_HEADS; ++k) {
        if (prior_idx < head_offset[k] + head_cells[k] * NUM_ANCHORS) {
            h = k;
            break;
        }
    }
    int local = prior_idx - head_offset[h];
    *head = h;
    *cell = local / NUM_ANCHORS;
    *anchor = local % NUM_ANCHORS;
}

// ---- read LOC heads from SRAM into prior_locs (4 int8 per prior) ----
static void get_prior_locs(void)
{
    for (int h = 0; h < NUM_HEADS; ++h) {
        for (int cell = 0; cell < head_cells[h]; ++cell) {
            for (int a = 0; a < NUM_ANCHORS; ++a) {
                int prior_idx = get_prior_idx(h, cell, a);
                // 4 consecutive bytes of word `cell` = [dcx,dcy,dw,dh] for anchor a
                memcpy(&prior_locs[LOC_DIM * prior_idx],
                       (const void *)(loc_base[h][a] + cell * 4), LOC_DIM);
            }
        }
    }
}

// ---- read CLS heads, softmax(2) per prior, store face score (Q16) ----
static void get_prior_cls(void)
{
    memset(prior_face, 0, sizeof(prior_face));
    for (int h = 0; h < NUM_HEADS; ++h) {
        for (int cell = 0; cell < head_cells[h]; ++cell) {
            const int8_t *w = (const int8_t *)(cl_base[h] + cell * 4);
            // word = [a0_bg, a0_face, a1_bg, a1_face]
            for (int a = 0; a < NUM_ANCHORS; ++a) {
                int8_t bg = w[a * 2 + 0];
                int8_t fc = w[a * 2 + 1];
                // DIAGNOSTIC BUILD: compute the 2-class softmax for EVERY prior (no
                // fc>=bg gate) so the per-frame max score below is honest. (Production:
                // re-add `if (fc < bg) continue;` to skip ~all of the 6230 exp pairs.)
                float ebg = expf(bg / 128.0f);
                float efc = expf(fc / 128.0f);
                float face = efc / (ebg + efc); // softmax over {bg, face}
                int prior_idx = get_prior_idx(h, cell, a);
                prior_face[prior_idx] = (uint16_t)(65536.0f * face);
            }
        }
    }
}

void get_priors(void)
{
    get_prior_locs();
    get_prior_cls();
}

// ---- prior box (cx,cy,w,h) for a prior index, normalized [0,1] ----
static void get_cxcy(float *cxcy, int prior_idx)
{
    int head, cell, anchor;
    get_indices(&head, &cell, &anchor, prior_idx);
    int W = dims[head][1];
    int H = dims[head][0];
    int col = cell % W;
    int row = cell / W;
    cxcy[0] = (col + 0.5f) / W;                  // cx
    cxcy[1] = (row + 0.5f) / H;                  // cy
    cxcy[2] = scales[head] * sqrtf(ars[anchor]); // w
    cxcy[3] = scales[head] / sqrtf(ars[anchor]); // h
    for (int i = 0; i < 4; ++i) {
        cxcy[i] = MAX(0.0f, cxcy[i]);
        cxcy[i] = MIN(cxcy[i], 1.0f);
    }
}

// SSD variance decode: center var 0.1 (g*prior/10), size var 0.2 (exp(g/5)); loc int8/128
static void gcxgcy_to_cxcy(float *cxcy, int prior_idx, const float *p)
{
    float g[4];
    for (int i = 0; i < 4; ++i)
        g[i] = (float)prior_locs[LOC_DIM * prior_idx + i] / 128.0f;
    cxcy[0] = p[0] + g[0] * p[2] / 10.0f;
    cxcy[1] = p[1] + g[1] * p[3] / 10.0f;
    cxcy[2] = expf(g[2] / 5.0f) * p[2];
    cxcy[3] = expf(g[3] / 5.0f) * p[3];
}

static void cxcy_to_xy(float *xy, const float *cxcy)
{
    xy[0] = cxcy[0] - cxcy[2] / 2;
    xy[1] = cxcy[1] - cxcy[3] / 2;
    xy[2] = cxcy[0] + cxcy[2] / 2;
    xy[3] = cxcy[1] + cxcy[3] / 2;
}

static float calculate_IOU(const float *b1, const float *b2)
{
    float xl = MAX(b1[0], b2[0]);
    float yt = MAX(b1[1], b2[1]);
    float xr = MIN(b1[2], b2[2]);
    float yb = MIN(b1[3], b2[3]);
    if (xr < xl || yb < yt)
        return 0.0f;
    float inter = (xr - xl) * (yb - yt);
    float a1 = (b1[2] - b1[0]) * (b1[3] - b1[1]);
    float a2 = (b2[2] - b2[0]) * (b2[3] - b2[1]);
    return inter / (a1 + a2 - inter);
}

static void box_sanity_check(float *xy)
{
    for (int i = 0; i < 4; ++i) {
        if (xy[i] < 0.0f)
            xy[i] = 0.0f;
        else if (xy[i] > 1.0f)
            xy[i] = 1.0f;
    }
}

// ---- NMS candidate list (score-sorted, decoded boxes) ----
typedef struct {
    uint16_t score;
    float xy[4];
    uint8_t removed;
} cand_t;
static cand_t cands[MAX_PRIORS];
static int n_cands;

// Insert (score, prior_idx) into the descending-sorted candidate list, capped to
// MAX_PRIORS. Decodes the box up front so NMS IoU is cheap.
static void insert_candidate(uint16_t score, int prior_idx)
{
    if (n_cands == MAX_PRIORS && score <= cands[MAX_PRIORS - 1].score)
        return;
    float prior_cxcy[4], cxcy[4], xy[4];
    get_cxcy(prior_cxcy, prior_idx);
    gcxgcy_to_cxcy(cxcy, prior_idx, prior_cxcy);
    cxcy_to_xy(xy, cxcy);
    box_sanity_check(xy);

    int pos = (n_cands < MAX_PRIORS) ? n_cands : (MAX_PRIORS - 1);
    while (pos > 0 && cands[pos - 1].score < score) {
        cands[pos] = cands[pos - 1];
        --pos;
    }
    cands[pos].score = score;
    memcpy(cands[pos].xy, xy, sizeof(xy));
    cands[pos].removed = 0;
    if (n_cands < MAX_PRIORS)
        ++n_cands;
}

void localize_objects(void)
{
    n_cands = 0;
    uint16_t dbg_max = 0;
    int dbg_over_50 = 0, dbg_over_80 = 0;
    for (int p = 0; p < NUM_PRIORS; ++p) {
        if (prior_face[p] > dbg_max)
            dbg_max = prior_face[p];
        if (prior_face[p] >= 32768)
            ++dbg_over_50;
        if (prior_face[p] >= 52428)
            ++dbg_over_80;
        if (prior_face[p] >= MIN_CLASS_SCORE)
            insert_candidate(prior_face[p], p);
    }
    // DIAGNOSTIC: max face score + how many priors fire. Point camera at a blank
    // wall (no face) vs a face and compare. If max stays ~1.00 on a blank wall ->
    // saturation (input/read bug); if it drops on the wall -> weak-model FPs (raise
    // MIN_CLASS_SCORE). of 6230 priors.
    printf("[dbg] max_face=%.2f  n>=0.5=%d  n>=0.8=%d\n",
           dbg_max / 65536.0f, dbg_over_50, dbg_over_80);

    // Greedy NMS: higher-score boxes suppress lower-score boxes they overlap.
    for (int i = 0; i < n_cands; ++i) {
        if (cands[i].removed)
            continue;
        for (int j = i + 1; j < n_cands; ++j) {
            if (cands[j].removed)
                continue;
            if (calculate_IOU(cands[i].xy, cands[j].xy) > MAX_ALLOWED_OVERLAP)
                cands[j].removed = 1;
        }
    }

    face_detected = 0;
    for (int i = 0; i < n_cands; ++i) {
        if (cands[i].removed)
            continue;
        uint8_t x1 = (uint8_t)(IMAGE_SIZE_X * cands[i].xy[0]);
        uint8_t y1 = (uint8_t)(IMAGE_SIZE_Y * cands[i].xy[1]);
        uint8_t x2 = (uint8_t)(IMAGE_SIZE_X * cands[i].xy[2]);
        uint8_t y2 = (uint8_t)(IMAGE_SIZE_Y * cands[i].xy[3]);
        printf("x1:%d y1:%d x2:%d y2:%d  score:%u\n", x1, y1, x2, y2, cands[i].score);
        if (!face_detected) { // keep the top-scoring survivor in box[] for main.c
            box[0] = x1;
            box[1] = y1;
            box[2] = x2;
            box[3] = y2;
        }
        face_detected = 1;
    }
}
