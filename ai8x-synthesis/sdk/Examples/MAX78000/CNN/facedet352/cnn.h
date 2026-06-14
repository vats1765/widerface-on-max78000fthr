/**************************************************************************************************
* Copyright (C) 2019-2021 Maxim Integrated Products, Inc. All Rights Reserved.
*
* Maxim Integrated Products, Inc. Default Copyright Notice:
* https://www.maximintegrated.com/en/aboutus/legal/copyrights.html
**************************************************************************************************/

/*
 * This header file was automatically @generated for the facedet352 network from a template.
 * Please do not edit; instead, edit the template and regenerate.
 */

#ifndef __CNN_H__
#define __CNN_H__

#include <stdint.h>
typedef int32_t q31_t;
typedef int16_t q15_t;

/* Return codes */
#define CNN_FAIL 0
#define CNN_OK 1

/*
  SUMMARY OF OPS
  Hardware: 110,358,656 ops (108,930,816 macc; 1,427,840 comp; 0 add; 0 mul; 0 bitwise)
    Layer 0: 3,694,592 ops (3,244,032 macc; 450,560 comp; 0 add; 0 mul; 0 bitwise)
    Layer 1: 26,492,928 ops (25,952,256 macc; 540,672 comp; 0 add; 0 mul; 0 bitwise)
    Layer 2: 13,201,408 ops (12,976,128 macc; 225,280 comp; 0 add; 0 mul; 0 bitwise)
    Layer 3 (backbone_conv4): 13,021,184 ops (12,976,128 macc; 45,056 comp; 0 add; 0 mul; 0 bitwise)
    Layer 4: 6,555,648 ops (6,488,064 macc; 67,584 comp; 0 add; 0 mul; 0 bitwise)
    Layer 5: 12,998,656 ops (12,976,128 macc; 22,528 comp; 0 add; 0 mul; 0 bitwise)
    Layer 6: 12,998,656 ops (12,976,128 macc; 22,528 comp; 0 add; 0 mul; 0 bitwise)
    Layer 7: 6,499,328 ops (6,488,064 macc; 11,264 comp; 0 add; 0 mul; 0 bitwise)
    Layer 8 (backbone_conv9): 4,882,944 ops (4,866,048 macc; 16,896 comp; 0 add; 0 mul; 0 bitwise)
    Layer 9 (backbone_conv10): 1,845,888 ops (1,824,768 macc; 21,120 comp; 0 add; 0 mul; 0 bitwise)
    Layer 10 (conv12_1): 914,496 ops (912,384 macc; 2,112 comp; 0 add; 0 mul; 0 bitwise)
    Layer 11 (conv12_2): 71,360 ops (69,120 macc; 2,240 comp; 0 add; 0 mul; 0 bitwise)
    Layer 12: 3,244,032 ops (3,244,032 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 13: 1,216,512 ops (1,216,512 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 14: 304,128 ops (304,128 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 15: 23,040 ops (23,040 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 16: 1,622,016 ops (1,622,016 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 17: 608,256 ops (608,256 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 18: 152,064 ops (152,064 macc; 0 comp; 0 add; 0 mul; 0 bitwise)
    Layer 19: 11,520 ops (11,520 macc; 0 comp; 0 add; 0 mul; 0 bitwise)

  RESOURCE USAGE
  Weight memory: 197,712 bytes out of 442,368 bytes total (44.7%)
  Bias memory:   440 bytes out of 2,048 bytes total (21.5%)
*/

/* Number of outputs for this network */
#define CNN_NUM_OUTPUTS 11208

/* Use this timer to time the inference */
#define CNN_INFERENCE_TIMER MXC_TMR0

/* Port pin actions used to signal that processing is active */

#define CNN_START LED_On(1)
#define CNN_COMPLETE LED_Off(1)
#define SYS_START LED_On(0)
#define SYS_COMPLETE LED_Off(0)

/* Run software SoftMax on unloaded data */
void softmax_q17p14_q15(const q31_t * vec_in, const uint16_t dim_vec, q15_t * p_out);
/* Shift the input, then calculate SoftMax */
void softmax_shift_q17p14_q15(q31_t * vec_in, const uint16_t dim_vec, uint8_t in_shift, q15_t * p_out);

/* Stopwatch - holds the runtime when accelerator finishes */
extern volatile uint32_t cnn_time;

/* Custom memcopy routines used for weights and data */
void memcpy32(uint32_t *dst, const uint32_t *src, int n);
void memcpy32_const(uint32_t *dst, int n);

/* Enable clocks and power to accelerator, enable interrupt */
int cnn_enable(uint32_t clock_source, uint32_t clock_divider);

/* Disable clocks and power to accelerator */
int cnn_disable(void);

/* Perform minimum accelerator initialization so it can be configured */
int cnn_init(void);

/* Configure accelerator for the given network */
int cnn_configure(void);

/* Load accelerator weights */
int cnn_load_weights(void);

/* Verify accelerator weights (debug only) */
int cnn_verify_weights(void);

/* Load accelerator bias values (if needed) */
int cnn_load_bias(void);

/* Start accelerator processing */
int cnn_start(void);

/* Force stop accelerator */
int cnn_stop(void);

/* Continue accelerator after stop */
int cnn_continue(void);

/* Unload results from accelerator */
int cnn_unload(uint32_t *out_buf);

/* Turn on the boost circuit */
int cnn_boost_enable(mxc_gpio_regs_t *port, uint32_t pin);

/* Turn off the boost circuit */
int cnn_boost_disable(mxc_gpio_regs_t *port, uint32_t pin);

#endif // __CNN_H__
