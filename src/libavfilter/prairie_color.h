/*
 * Prairie unified HDR-to-SDR color science core.
 *
 * Implements ITU-R BT.2408 (203-nit SDR reference white), ITU-R BT.2100
 * PQ/HLG OOTF, Dolby Vision Profile 5/8 RPU reshaping (polynomial + MMR),
 * SMPTE ST 2094-40 (HDR10+) dynamic Bezier tone mapping, perceptual IPT
 * tone mapping and gamut mapping, and 12 selectable tone-mapping curves.
 *
 * Shared single source of truth across CPU (AVX-512/AVX2/NEON), CUDA,
 * OpenCL, and Apple Metal filters.
 *
 * Copyright (c) 2026 Silo Contributors
 *
 * Portions adapted from libplacebo v7.351 (src/tone_mapping.c,
 * src/gamut_mapping.c, src/colorspace.c),
 * https://code.videolan.org/videolan/libplacebo, which carries this notice:
 *
 *   This file is part of libplacebo.
 *
 *   libplacebo is free software; you can redistribute it and/or
 *   modify it under the terms of the GNU Lesser General Public
 *   License as published by the Free Software Foundation; either
 *   version 2.1 of the License, or (at your option) any later version.
 *
 * Modified for prairie-ffmpeg in 2026.
 *
 * SPDX-License-Identifier: LGPL-2.1-or-later
 */

#ifndef AVFILTER_PRAIRIE_COLOR_H
#define AVFILTER_PRAIRIE_COLOR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PRAIRIE_SDR_WHITE_NITS    203.0f
#define PRAIRIE_SDR_CONTRAST      1000.0f
#define PRAIRIE_HDR_BLACK_NITS    1e-6f
#define PRAIRIE_HLG_PEAK_NITS     1000.0f

#define PRAIRIE_EETF_LUT_SIZE     256
#define PRAIRIE_HUE_LUT_SIZE      256
#define PRAIRIE_DOVI_MAX_PIVOTS   9
#define PRAIRIE_DOVI_MAX_SEGMENTS 8

typedef enum PrairieTonemapCurve {
    PRAIRIE_TM_NONE = 0,
    PRAIRIE_TM_LINEAR,
    PRAIRIE_TM_GAMMA,
    PRAIRIE_TM_CLIP,
    PRAIRIE_TM_REINHARD,
    PRAIRIE_TM_HABLE,
    PRAIRIE_TM_MOBIUS,
    PRAIRIE_TM_BT2390,
    PRAIRIE_TM_ST2094_40,
    PRAIRIE_TM_ST2094_10,
    PRAIRIE_TM_BT2446A,
    PRAIRIE_TM_SPLINE,
    PRAIRIE_TM_COUNT
} PrairieTonemapCurve;

typedef enum PrairieGamutMode {
    PRAIRIE_GAMUT_PERCEPTUAL = 0,
    PRAIRIE_GAMUT_SOFTCLIP,
    PRAIRIE_GAMUT_DESATURATE,
    PRAIRIE_GAMUT_CLIP
} PrairieGamutMode;

typedef enum PrairieInputTransfer {
    PRAIRIE_TRC_PQ = 0,
    PRAIRIE_TRC_HLG,
    PRAIRIE_TRC_DOVI_IPT,
    PRAIRIE_TRC_BT709
} PrairieInputTransfer;

typedef enum PrairiePrimaries {
    PRAIRIE_PRIM_BT709 = 0,
    PRAIRIE_PRIM_BT2020,
    PRAIRIE_PRIM_P3D65
} PrairiePrimaries;

typedef enum PrairieMatrix {
    PRAIRIE_MAT_BT709 = 0,
    PRAIRIE_MAT_BT2020NC,
    PRAIRIE_MAT_DOVI_IPT
} PrairieMatrix;

typedef enum PrairieRange {
    PRAIRIE_RANGE_LIMITED = 0,
    PRAIRIE_RANGE_FULL
} PrairieRange;

typedef enum PrairieOutputTransfer {
    PRAIRIE_OUT_TRC_BT1886 = 0, /* Matches libplacebo AVCOL_TRC_BT709 */
    PRAIRIE_OUT_TRC_BT709,
    PRAIRIE_OUT_TRC_SRGB,
    PRAIRIE_OUT_TRC_GAMMA22
} PrairieOutputTransfer;

typedef struct PrairiePrimariesXY {
    float rx, ry;
    float gx, gy;
    float bx, by;
    float wx, wy;
} PrairiePrimariesXY;

typedef struct PrairieDoviComp {
    int num_pivots;
    float pivots[PRAIRIE_DOVI_MAX_PIVOTS];
    uint8_t method[PRAIRIE_DOVI_MAX_SEGMENTS];      /* 0 = poly, 1 = mmr */
    uint8_t mmr_order[PRAIRIE_DOVI_MAX_SEGMENTS];   /* 1..3 */
    float poly_coeffs[PRAIRIE_DOVI_MAX_SEGMENTS][3];
    float mmr_constant[PRAIRIE_DOVI_MAX_SEGMENTS];
    float mmr_coeffs[PRAIRIE_DOVI_MAX_SEGMENTS][3][7];
} PrairieDoviComp;

typedef struct PrairieDoviParams {
    int active;
    int profile;
    int bl_full_range;
    int has_mmr;
    float source_min_pq;
    float source_max_pq;
    float l1_min_pq;
    float l1_max_pq;
    float l1_avg_pq;
    float ycc_to_rgb[3][3];
    float ycc_to_rgb_offset[3];
    float rgb_to_lms[3][3];
    PrairieDoviComp comp[3];
} PrairieDoviParams;

typedef struct PrairieHDR10PlusParams {
    int active;
    float scene_max[3];        /* nits */
    float scene_avg;           /* nits */
    float ootf_target_luma;    /* nits */
    float ootf_knee_x;         /* [0, 1] */
    float ootf_knee_y;         /* [0, 1] */
    int ootf_num_anchors;      /* 0..15 */
    float ootf_anchors[15];    /* [0, 1] */
} PrairieHDR10PlusParams;

typedef struct PrairieFrameColorDesc {
    PrairieInputTransfer src_trc;
    PrairiePrimaries src_prim;
    PrairieMatrix src_matrix;
    PrairieRange src_range;
    int src_bit_depth; /* 8, 10, 12 */

    PrairiePrimaries dst_prim;
    PrairieOutputTransfer dst_trc;
    PrairieMatrix dst_matrix;
    PrairieRange dst_range;

    PrairieTonemapCurve curve;
    PrairieGamutMode gamut_mode;
    float curve_param;        /* NAN for curve default */
    float peak_override_nits; /* 0 = auto from metadata */

    /* Static HDR10 metadata (nits, 0 = unset) */
    float mdcv_min_nits;
    float mdcv_max_nits;
    float max_cll_nits;
    float max_fall_nits;
    int has_mdcv_primaries;
    PrairiePrimariesXY mdcv_prim;

    int apply_dovi;
    int apply_hdr10p;

    PrairieHDR10PlusParams hdr10p;
    PrairieDoviParams dovi;
} PrairieFrameColorDesc;

/*
 * Compact POD parameter block shared byte-for-byte with GPU LUT-generation
 * kernels (CUDA, OpenCL, Metal) and CPU LUT builders.
 */
typedef struct PrairieColorResolved {
    uint64_t hash;

    int src_trc;
    int src_is_dovi_ipt;
    int gamut_mode;
    int dst_trc;
    int need_tone_map;
    int need_gamut_map;
    int dovi_active;

    /* Input YCbCr [0..1] -> R'G'B' (or DV reshaped -> LMS_PQ) */
    float yuv_to_rgb[3][3];
    float yuv_to_rgb_offset[3];

    /* Linear BT.2020 -> LMS (HPE + 4% crosstalk) */
    float src_rgb_to_lms[3][3];
    /* LMS -> linear dst RGB (BT.709) */
    float dst_lms_to_rgb[3][3];
    /* Linear dst RGB -> LMS (for perceptual gamut mapping) */
    float dst_rgb_to_lms[3][3];
    /* LMS -> linear src RGB (for perceptual gamut mapping) */
    float src_lms_to_rgb[3][3];

    /* Dolby Vision linear LMS -> linear BT.2020 RGB: k_dovi_lms2rgb * dovi.rgb_to_lms */
    float dovi_lms_to_bt2020[3][3];
    /* Full DV reshaping metadata */
    PrairieDoviParams dovi;

    /* Tight LUT input domain [lut_min[c] .. lut_max[c]] -> [0..1] via fma(v, lut_scale, lut_offset) */
    float lut_min[3];
    float lut_max[3];
    float lut_scale[3];
    float lut_offset[3];

    /* Output R'G'B' [0..1] -> YCbCr [0..1] */
    float rgb_to_yuv[3][3];
    float rgb_to_yuv_offset[3];

    /* BT.2020 / source linear luma weights (for HLG OOTF) */
    float src_luma_coeffs[3];
    float hlg_gamma;
    float hlg_black_lift;
    float hlg_peak_norm; /* csp_max in SDR-white-normalized units */

    /* Output BT.1886 transfer params */
    float dst_min_norm;
    float dst_max_norm;
    float bt1886_inv_a;
    float bt1886_b;

    /* Tone-mapping LUT in PQ space */
    float tm_input_min_pq;
    float tm_input_max_pq;
    float tm_output_min_pq;
    float tm_output_max_pq;
    float tm_lut_scale;
    float tm_lut_offset;
    float eetf_lut[PRAIRIE_EETF_LUT_SIZE];

    /* Perceptual gamut mapping parameters & precomputed hue peak table */
    float gamut_min_pq;
    float gamut_max_pq;
    float gamut_min_rgb; /* 10k normalized */
    float gamut_max_rgb; /* 10k normalized */
    float perceptual_deadzone;
    float perceptual_strength;
    float softclip_knee;
    float hue_max_c[PRAIRIE_HUE_LUT_SIZE];
    uint32_t _pad; /* Explicit 8-byte alignment tail padding (must be 0 before hashing) */
} PrairieColorResolved;

#if defined(__cplusplus)
static_assert(sizeof(PrairieColorResolved) == 5192, "PrairieColorResolved ABI size mismatch");
static_assert(offsetof(PrairieColorResolved, dovi) == 264, "PrairieColorResolved.dovi offset mismatch");
static_assert(offsetof(PrairieColorResolved, eetf_lut) == 3112, "PrairieColorResolved.eetf_lut offset mismatch");
static_assert(offsetof(PrairieColorResolved, hue_max_c) == 4164, "PrairieColorResolved.hue_max_c offset mismatch");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(PrairieColorResolved) == 5192, "PrairieColorResolved ABI size mismatch");
_Static_assert(offsetof(PrairieColorResolved, dovi) == 264, "PrairieColorResolved.dovi offset mismatch");
_Static_assert(offsetof(PrairieColorResolved, eetf_lut) == 3112, "PrairieColorResolved.eetf_lut offset mismatch");
_Static_assert(offsetof(PrairieColorResolved, hue_max_c) == 4164, "PrairieColorResolved.hue_max_c offset mismatch");
#endif

/* Static cache for expensive one-time gamut hue tables */
typedef struct PrairieColorState {
    int initialized;
    PrairiePrimariesXY cached_src_prim_xy;
    PrairiePrimaries cached_dst_prim;
    float cached_dst_min_pq;
    float cached_dst_max_pq;
    float hue_max_c[PRAIRIE_HUE_LUT_SIZE];
} PrairieColorState;

void prairie_color_state_init(PrairieColorState *st);

/* Resolves metadata, matrices, tone-map EETF LUT, perceptual hue table, and hash. */
void prairie_color_resolve(PrairieColorState *st,
                        const PrairieFrameColorDesc *desc,
                        PrairieColorResolved *out);

/* Recomputes deterministic 64-bit hash after any post-resolve LUT domain override. */
uint64_t prairie_color_rehash(PrairieColorResolved *r);

/* Evaluates one normalized [0..1] input YCbCr triple -> normalized [0..1] output YCbCr. */
void prairie_color_eval_ycbcr(const PrairieColorResolved *r,
                           float y_in, float cb_in, float cr_in,
                           float *y_out, float *cb_out, float *cr_out);

/*
 * Builds a 3D YCbCr LUT of dimensions (ny x nc x nc).
 * Memory layout: index = ((iy * nc + icr) * nc + icb) * 4
 * Channels: [Y_out, Cb_out, Cr_out, 0].
 *   - f32: normalized [0..1] floats
 *   - f16: IEEE 754 half-precision floats (for GPU RGBA16F 3D textures)
 *   - u16: Q15 fixed-point [0..32767] (for fast SIMD integer tetrahedral lookup)
 */
void prairie_color_build_lut3d_f32_slice(const PrairieColorResolved *r,
                                      int ny, int nc, int y_start, int y_end,
                                      float *out_rgba);
void prairie_color_build_lut3d_f32(const PrairieColorResolved *r,
                                int ny, int nc, float *out_rgba);
void prairie_color_build_lut3d_f16(const PrairieColorResolved *r,
                                int ny, int nc, uint16_t *out_rgba16f);
void prairie_color_build_lut3d_u16_slice(const PrairieColorResolved *r,
                                      int ny, int nc, int y_start, int y_end,
                                      uint16_t *out_rgba16);
void prairie_color_build_lut3d_u16(const PrairieColorResolved *r,
                                int ny, int nc, uint16_t *out_rgba16);

/* Helper: float32 -> IEEE 754 binary16 (round-to-nearest-even) */
uint16_t prairie_float_to_f16(float f);

#ifdef __cplusplus
}
#endif

#endif /* AVFILTER_PRAIRIE_COLOR_H */
