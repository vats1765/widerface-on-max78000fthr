/******************************************************************************
 * Copyright (C) 2023-2024 Analog Devices, Inc.
 * Licensed under the Apache License, Version 2.0 (the "License").
 ******************************************************************************/
/*
 * post_process.c -- ai85tinierssdface640 SSD decode (640x480 grayscale), FTHR camera.
 * Reads the CNN output heads directly from accelerator SRAM (addresses from the
 * generated cnn_unload), decodes against the 640gray priors, runs NMS, prints boxes.
 * See post_process.h for the geometry + the per-head output-shift scales.
 */
#include "post_process.h"
#include "mxc_device.h"
#include "mxc.h"

// Head geometry (concat order fire4, fire9, fire10, conv12_2); dims = {H, W}
static const int dims[NUM_HEADS][2] = { { 60, 80 }, { 30, 40 }, { 15, 20 }, { 7, 10 } };
static const float scales[NUM_HEADS] = { 0.025f, 0.055f, 0.12f, 0.26f };
static const float ars[NUM_ANCHORS] = { 1.0f, 0.75f };
static const int head_offset[NUM_HEADS] = { 0, 9600, 12000, 12600 };
static const int head_cells[NUM_HEADS] = { 4800, 1200, 300, 70 };

// CNN output SRAM addresses (from facedet640/cnn.c cnn_unload).
// LOC: 8ch = 2 anchors x 4 coords; anchor0 on procs 0-3, anchor1 on +0x8000.
// loc_base[h][a] + cell*4 -> [dcx,dcy,dw,dh] for that anchor.
static volatile int8_t *const loc_base[NUM_HEADS][NUM_ANCHORS] = {
    { (int8_t *)0x50400000, (int8_t *)0x50408000 }, // fire4   60x80
    { (int8_t *)0x50404b00, (int8_t *)0x5040cb00 }, // fire9   30x40
    { (int8_t *)0x50406000, (int8_t *)0x5040e000 }, // fire10  15x20
    { (int8_t *)0x504064b0, (int8_t *)0x5040e4b0 }, // conv12_2 7x10
};
// CLS: 4ch = 2 anchors x 2 classes in one word. cl_base[h] + cell*4 ->
// [a0_bg, a0_face, a1_bg, a1_face]. (Addresses are NOT contiguous -- alignment gaps.)
static volatile int8_t *const cl_base[NUM_HEADS] = {
    (int8_t *)0x50410000, // fire4
    (int8_t *)0x50414b00, // fire9
    (int8_t *)0x50416000, // fire10
    (int8_t *)0x504164b0, // conv12_2
};

static uint16_t prior_face[NUM_PRIORS]; // face softmax score, Q16
uint8_t box[4];                         // top survivor, CNN-input pixel coords
volatile uint8_t face_detected = 0;

// SWD-readable diagnostics (UART is dead on this board): peak face softmax + counts.
volatile float g_maxface = 0.0f;
volatile int g_d50 = 0, g_d80 = 0;

static inline int get_prior_idx(int h, int cell, int a)
{
    return head_offset[h] + cell * NUM_ANCHORS + a;
}

static void get_indices(int *h, int *cell, int *a, int p)
{
    int hh = NUM_HEADS - 1;
    for (int k = 0; k < NUM_HEADS; ++k)
        if (p < head_offset[k] + head_cells[k] * NUM_ANCHORS) { hh = k; break; }
    int loc = p - head_offset[hh];
    *h = hh; *cell = loc / NUM_ANCHORS; *a = loc % NUM_ANCHORS;
}

// face softmax over {bg, face} for every prior (cls int8 / CLS_DIV -> real logit)
void get_priors(void)
{
    memset(prior_face, 0, sizeof(prior_face));
    for (int h = 0; h < NUM_HEADS; ++h) {
        for (int cell = 0; cell < head_cells[h]; ++cell) {
            const int8_t *w = (const int8_t *)(cl_base[h] + cell * 4);
            for (int a = 0; a < NUM_ANCHORS; ++a) {
                float bg = w[a * 2 + 0] / CLS_DIV;
                float fc = w[a * 2 + 1] / CLS_DIV;
                float ebg = expf(bg), efc = expf(fc);
                prior_face[get_prior_idx(h, cell, a)] = (uint16_t)(65536.0f * efc / (ebg + efc));
            }
        }
    }
}

// read this prior's loc on demand (saves a 50KB array) and decode to corner xy [0,1]
static void decode_box(int p, float *xy)
{
    int h, cell, a;
    get_indices(&h, &cell, &a, p);
    const int8_t *l = (const int8_t *)(loc_base[h][a] + cell * 4); // [dcx,dcy,dw,dh]
    float gcx = l[0] / LOC_DIV, gcy = l[1] / LOC_DIV, gw = l[2] / LOC_DIV, gh = l[3] / LOC_DIV;
    int W = dims[h][1], H = dims[h][0];
    float pcx = (cell % W + 0.5f) / W, pcy = (cell / W + 0.5f) / H;
    float pw = scales[h] * sqrtf(ars[a]), ph = scales[h] / sqrtf(ars[a]);
    float cx = pcx + gcx * pw / 10.0f, cy = pcy + gcy * ph / 10.0f; // var 0.1
    float bw = expf(gw / 5.0f) * pw, bh = expf(gh / 5.0f) * ph;     // var 0.2
    xy[0] = cx - bw / 2; xy[1] = cy - bh / 2; xy[2] = cx + bw / 2; xy[3] = cy + bh / 2;
    for (int i = 0; i < 4; ++i) { if (xy[i] < 0) xy[i] = 0; else if (xy[i] > 1) xy[i] = 1; }
}

static float iou(const float *a, const float *b)
{
    float xl = MAX(a[0], b[0]), yt = MAX(a[1], b[1]);
    float xr = MIN(a[2], b[2]), yb = MIN(a[3], b[3]);
    if (xr < xl || yb < yt) return 0.0f;
    float inter = (xr - xl) * (yb - yt);
    float aa = (a[2] - a[0]) * (a[3] - a[1]), ab = (b[2] - b[0]) * (b[3] - b[1]);
    return inter / (aa + ab - inter);
}

typedef struct { uint16_t score; float xy[4]; uint8_t removed; } cand_t;
static cand_t cands[MAX_PRIORS];
static int n_cands;

static void insert_candidate(uint16_t score, int p)
{
    if (n_cands == MAX_PRIORS && score <= cands[MAX_PRIORS - 1].score) return;
    float xy[4];
    decode_box(p, xy);
    int pos = (n_cands < MAX_PRIORS) ? n_cands : (MAX_PRIORS - 1);
    while (pos > 0 && cands[pos - 1].score < score) { cands[pos] = cands[pos - 1]; --pos; }
    cands[pos].score = score;
    memcpy(cands[pos].xy, xy, sizeof(xy));
    cands[pos].removed = 0;
    if (n_cands < MAX_PRIORS) ++n_cands;
}

void localize_objects(void)
{
    uint16_t thr = (uint16_t)(MIN_FACE_SCORE * 65536.0f);
    uint16_t dmax = 0; int d50 = 0, d80 = 0;
    n_cands = 0;
    for (int p = 0; p < NUM_PRIORS; ++p) {
        uint16_t s = prior_face[p];
        if (s > dmax) dmax = s;
        if (s >= 32768) ++d50;
        if (s >= 52428) ++d80;
        if (s >= thr) insert_candidate(s, p);
    }
    // DIAGNOSTIC: max score + how many priors fire (blank wall vs face should differ).
    g_maxface = dmax / 65536.0f; g_d50 = d50; g_d80 = d80;
    printf("[dbg] max_face=%.2f  n>=0.5=%d  n>=0.8=%d\n", dmax / 65536.0f, d50, d80);

    for (int i = 0; i < n_cands; ++i) {
        if (cands[i].removed) continue;
        for (int j = i + 1; j < n_cands; ++j)
            if (!cands[j].removed && iou(cands[i].xy, cands[j].xy) > MAX_ALLOWED_OVERLAP)
                cands[j].removed = 1;
    }

    face_detected = 0;
    for (int i = 0; i < n_cands; ++i) {
        if (cands[i].removed) continue;
        uint8_t x1 = (uint8_t)(IMAGE_SIZE_X * cands[i].xy[0] / 4); // print in 160x120 space
        uint8_t y1 = (uint8_t)(IMAGE_SIZE_Y * cands[i].xy[1] / 4); // (uint8 can't hold 640)
        uint8_t x2 = (uint8_t)(IMAGE_SIZE_X * cands[i].xy[2] / 4);
        uint8_t y2 = (uint8_t)(IMAGE_SIZE_Y * cands[i].xy[3] / 4);
        printf("  face nx1:%.3f ny1:%.3f nx2:%.3f ny2:%.3f score:%u\n",
               cands[i].xy[0], cands[i].xy[1], cands[i].xy[2], cands[i].xy[3], cands[i].score);
        if (!face_detected) { box[0] = x1; box[1] = y1; box[2] = x2; box[3] = y2; }
        face_detected = 1;
    }
}
