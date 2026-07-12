/*
 * Copyright (c) 2025 by SpargeAttn team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * lvm_optimizer vendoring note
 * ----------------------------
 * This is a *trimmed* pybind for the Hopper-only (sm_90) SpargeAttn build. Upstream's
 * ``csrc/qattn/pybind.cpp`` exposes the sm80/sm89/sm90 block-sparse entry points behind
 * ``#ifdef`` guards; the ``spargeattn2`` lever's tuning-free ``topk`` path only ever calls
 * the sm90 fused-v-scale + pv-threshold kernel, so we bind exactly that one symbol and
 * compile only the sm90 sources (see ``loader.py``). This mirrors how the vendored
 * SageAttention backend ships a per-arch ``pybind_sm90.cpp`` rather than the multi-arch
 * upstream ``pybind.cpp``. The bound symbol is defined in ``qk_int_sv_f8_cuda_sm90.cu``
 * (declared in ``attn_cuda.h``).
 */

#include <pybind11/pybind11.h>
#include "attn_cuda.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
  m.def(
      "qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold_sm90",
      &qk_int8_sv_f8_accum_f32_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold_sm90);
}
