/* SPDX-License-Identifier: MIT */
/*
 * a740_cl_runtime.c - Native Adreno 740 OpenCL 3.0 / 1.2 Runtime Implementation
 *
 * Implements the full OpenCL 3.0 / 1.2 runtime directly over Adreno740-KMD (Adreno740.sys)
 * via WDDM D3DKMTEscape + A740 PM4 compute command streams + native A740 ISA kernels.
 * Zero Vulkan dependency.
 */
#include "a740_cl_runtime.h"
#include "a740_pm4_compute.h"
#include "a740_isa.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <time.h>
#endif

/* Opt-in local diagnostics for GUI applications that discard stderr. Only
 * record build diagnostics and event metadata, never source or buffer data. */
static void trace_cl_event(const char *stage, cl_int status, size_t bytes, const char *detail) {
#ifdef _WIN32
    if (GetEnvironmentVariableW(L"A740_CL_DIAGNOSTICS", NULL, 0) != 2) return;
    wchar_t enabled[2], path[MAX_PATH];
    if (GetEnvironmentVariableW(L"A740_CL_DIAGNOSTICS", enabled, 2) != 1 || enabled[0] != L'1') return;
    DWORD n = GetTempPathW(MAX_PATH, path);
    if (!n || n > MAX_PATH - 48) return;
    if (swprintf(path+n, MAX_PATH-n, L"Sheng-OpenCL-%lu.log", GetCurrentProcessId()) < 0) return;
    FILE *f = _wfopen(path, L"ab");
    if (!f) return;
    if (fseek(f, 0, SEEK_END) == 0 && (unsigned long)ftell(f) < 262144UL)
        fprintf(f, "%llu %s status=%d bytes=%zu %.512s\n", (unsigned long long)GetTickCount64(),
                stage, (int)status, bytes, detail ? detail : "");
    fclose(f);
#else
    (void)stage; (void)status; (void)bytes; (void)detail;
#endif
}

/* Use a conservative device cap for clients that size their reductions
 * from the device limit alone. Never resize an explicit NDRange. */
#define A740_DEVICE_WG_MAX 512u

static bool prefer_wave128(const a740_cl_compiled_kernel_t *ck) {
    return ck->full_regs <= 12u;
}

/* Workgroup barriers require the whole group to be resident. A740 has
 * 96 vec4 units per pair of 64-lane waves, and a 256-entry branch stack.
 * Double-width waves consume twice the register budget. See Freedreno
 * ir3_get_reg_dependent_max_waves and ir3_get_waves_per_wg. */
static uint32_t kernel_wg_limit(const a740_cl_compiled_kernel_t *ck) {
    if (!ck->uses_barrier) return A740_DEVICE_WG_MAX;
    if (!ck->full_regs || ck->full_regs > 48u || ck->half_regs > 48u || ck->branchstack > 64u)
        return 0;
    uint32_t width = prefer_wave128(ck) ? 2u : 1u;
    uint32_t regs = ck->full_regs + (ck->half_regs + 1u) / 2u;
    uint32_t pairs = 96u / (regs * width);
    uint32_t stack = (ck->branchstack + 1u) & ~1u;
    if (stack && pairs > 256u / (2u * stack)) pairs = 256u / (2u * stack);
    uint32_t capacity = pairs * 128u * width;
    /* A power of two also works for pairwise reductions. */
    uint32_t limit = A740_DEVICE_WG_MAX;
    while (limit > capacity) limit >>= 1;
    return limit;
}

/* ---- Global Platform & Device Singleton ---- */
static struct _cl_platform_id g_platform;
static struct _cl_device_id   g_device;
static bool                   g_initialized = false;
static a740_mutex_t           g_init_lock;
static bool                   g_init_lock_ready = false;

static void ensure_init_lock(void) {
    if (!g_init_lock_ready) {
        a740_mutex_init(&g_init_lock);
        g_init_lock_ready = true;
    }
}

uint64_t a740_cl_now_ns(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, cnt;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&cnt);
    if (freq.QuadPart <= 0) return 0;
    return (uint64_t)((double)cnt.QuadPart * 1e9 / (double)freq.QuadPart);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

cl_platform_id a740_cl_get_platform(void) {
    ensure_init_lock();
    a740_mutex_lock(&g_init_lock);
    if (!g_initialized) {
        a740_kmd_dev_t *kmd = a740_kmd_open();
        if (kmd) {
            memset(&g_platform, 0, sizeof(g_platform));
            memset(&g_device, 0, sizeof(g_device));
            g_platform.dispatch = &g_a740_icd_dispatch;
            g_platform.magic = A740_CL_MAGIC_PLATFORM;
            g_platform.device = &g_device;

            g_device.dispatch = &g_a740_icd_dispatch;
            g_device.magic = A740_CL_MAGIC_DEVICE;
            g_device.platform = &g_platform;
            g_device.kmd = kmd;
            a740_kmd_get_info(kmd, &g_device.kmd_info);
            a740_mutex_init(&g_device.lock);
            atomic_init(&g_device.lost, false);

            /* Query system memory to report realistic global_mem_size (half of RAM, min 2 GiB) */
            uint64_t total_ram = 8ULL * 1024ULL * 1024ULL * 1024ULL;
#ifdef _WIN32
            MEMORYSTATUSEX ms;
            ms.dwLength = sizeof(ms);
            if (GlobalMemoryStatusEx(&ms) && ms.ullTotalPhys > 0) {
                total_ram = ms.ullTotalPhys;
            }
#endif
            g_device.global_mem_size = total_ram / 2ULL;
            if (g_device.global_mem_size < 2ULL * 1024ULL * 1024ULL * 1024ULL)
                g_device.global_mem_size = 2ULL * 1024ULL * 1024ULL * 1024ULL;
            g_device.max_alloc_size = A740_CL_MAX_BUFFER_BYTES;
            g_initialized = true;
        }
    }
    a740_mutex_unlock(&g_init_lock);
    return g_initialized ? &g_platform : NULL;
}

/* ---- Info Return Helper ---- */
static cl_int ret_info(const void *src, size_t src_sz, size_t dst_sz, void *dst, size_t *ret_sz) {
    if (ret_sz) *ret_sz = src_sz;
    if (dst) {
        if (dst_sz < src_sz) return CL_INVALID_VALUE;
        if (src_sz > 0) memcpy(dst, src, src_sz);
    }
    return CL_SUCCESS;
}

static cl_int ret_str(const char *s, size_t dst_sz, void *dst, size_t *ret_sz) {
    return ret_info(s, strlen(s) + 1u, dst_sz, dst, ret_sz);
}

static cl_int ret_u32(cl_uint v, size_t dst_sz, void *dst, size_t *ret_sz) {
    return ret_info(&v, sizeof(v), dst_sz, dst, ret_sz);
}

static cl_int ret_u64(cl_ulong v, size_t dst_sz, void *dst, size_t *ret_sz) {
    return ret_info(&v, sizeof(v), dst_sz, dst, ret_sz);
}

static cl_int ret_sz(size_t v, size_t dst_sz, void *dst, size_t *ret_sz) {
    return ret_info(&v, sizeof(v), dst_sz, dst, ret_sz);
}

static cl_int ret_ptr(const void *p, size_t dst_sz, void *dst, size_t *ret_sz) {
    return ret_info(&p, sizeof(p), dst_sz, dst, ret_sz);
}

/* ---- Event Helpers ---- */
static cl_event event_create(cl_context ctx, cl_command_queue q, cl_command_type type, bool is_user) {
    cl_event ev = (cl_event)calloc(1, sizeof(*ev));
    if (!ev) return NULL;
    ev->dispatch = &g_a740_icd_dispatch;
    ev->magic = A740_CL_MAGIC_EVENT;
    atomic_init(&ev->refcnt, 1);
    ev->context = ctx;
    if (ctx) atomic_fetch_add(&ctx->refcnt, 1);
    ev->queue = q;
    if (q) atomic_fetch_add(&q->refcnt, 1);
    ev->cmd_type = type;
    ev->is_user_event = is_user;
    atomic_init(&ev->status, is_user ? CL_SUBMITTED : CL_QUEUED);
    uint64_t now = a740_cl_now_ns();
    ev->t_queued = now;
    ev->t_submit = now;
    ev->t_start = now;
    ev->t_end = now;
    a740_mutex_init(&ev->lock);
    return ev;
}

static void event_complete(cl_event ev, cl_int status) {
    if (!ev) return;
    a740_mutex_lock(&ev->lock);
    ev->t_end = a740_cl_now_ns();
    atomic_store(&ev->status, status);
    a740_event_cb_t *cbs = ev->callbacks;
    ev->callbacks = NULL;
    a740_mutex_unlock(&ev->lock);

    while (cbs) {
        a740_event_cb_t *next = cbs->next;
        if (cbs->pfn) cbs->pfn(ev, status, cbs->user_data);
        free(cbs);
        cbs = next;
    }
}

static cl_int wait_event_list(cl_uint n, const cl_event *list) {
    if (n == 0 && !list) return CL_SUCCESS;
    if ((n > 0 && !list) || (n == 0 && list)) return CL_INVALID_EVENT_WAIT_LIST;
    for (cl_uint i = 0; i < n; i++) {
        cl_event ev = list[i];
        if (!ev || ev->magic != A740_CL_MAGIC_EVENT) return CL_INVALID_EVENT_WAIT_LIST;
        cl_int st = atomic_load(&ev->status);
        if (st < 0) return CL_EXEC_STATUS_ERROR_FOR_EVENTS_IN_WAIT_LIST;
    }
    return CL_SUCCESS;
}

static size_t image_element_size(const cl_image_format *fmt) {
    if (!fmt) return 4u;
    size_t ch = 4u;
    switch (fmt->image_channel_order) {
        case CL_R: case CL_A: case CL_INTENSITY: case CL_LUMINANCE: ch = 1u; break;
        case CL_RG: case CL_RA: ch = 2u; break;
        case CL_RGB: ch = 3u; break;
        default: ch = 4u; break;
    }
    size_t comp = 1u;
    switch (fmt->image_channel_data_type) {
        case CL_SNORM_INT8: case CL_UNORM_INT8: case CL_SIGNED_INT8: case CL_UNSIGNED_INT8: comp = 1u; break;
        case CL_SNORM_INT16: case CL_UNORM_INT16: case CL_SIGNED_INT16: case CL_UNSIGNED_INT16: case CL_HALF_FLOAT: comp = 2u; break;
        default: comp = 4u; break;
    }
    return ch * comp;
}

static cl_mem mem_root(cl_mem m) {
    return m->parent ? m->parent : m; /* nested sub-buffers are rejected */
}

struct a740_map {
    struct a740_map *next;
    void *ptr;
    size_t offset, size;
    bool staged, owns_ptr, write;
};

static bool mem_range(cl_mem m, size_t off, size_t size) {
    return size && off <= m->size && size <= m->size - off;
}

/* A single GPU range may have two unrelated CPU mappings. The root owns
 * both handles and each submission must reference both for its lifetime. */
static bool mem_valid(cl_mem m) {
    cl_mem r = mem_root(m);
    if (!r->bo.gpu_va || !r->bo.handle || !r->bo.cpu_ptr || !mem_range(r, m->offset, m->size) ||
        r->bo.gpu_va > UINT64_MAX - r->size) return false;
    if (!r->tail.handle) return r->size <= r->bo.size;
    return r->bo.size == A740_GEM_MAX_BYTES && r->size > r->bo.size && r->tail.cpu_ptr &&
           r->tail.gpu_va == r->bo.gpu_va + r->bo.size && r->size - r->bo.size <= r->tail.size;
}

static bool mem_begin(cl_mem root, uint32_t op) {
    a740_kmd_dev_t *dev = root->context->device->kmd;
    if (a740_kmd_bo_cpu_prep(dev, &root->bo, op, 30000)) return false;
    if (root->tail.handle && a740_kmd_bo_cpu_prep(dev, &root->tail, op, 30000)) {
        a740_kmd_bo_cpu_fini(dev, &root->bo);
        return false;
    }
    return true;
}

static bool mem_end(cl_mem root) {
    a740_kmd_dev_t *dev = root->context->device->kmd;
    int err = root->tail.handle ? a740_kmd_bo_cpu_fini(dev, &root->tail) : 0;
    return !a740_kmd_bo_cpu_fini(dev, &root->bo) && !err;
}

/* Callers validate the complete range before walking individual spans. */
static uint8_t *mem_span(cl_mem root, size_t off, size_t *chunk) {
    if (off >= root->bo.size) return (uint8_t *)root->tail.cpu_ptr + (off - root->bo.size);
    size_t avail = (size_t)root->bo.size - off;
    if (*chunk > avail) *chunk = avail;
    return (uint8_t *)root->bo.cpu_ptr + off;
}

static void mem_transfer(cl_mem root, size_t off, void *host, size_t size, bool write) {
    uint8_t *p = host;
    while (size) {
        size_t n = size;
        uint8_t *data = mem_span(root, off, &n);
        if (write) memmove(data, p, n);
        else memmove(p, data, n);
        size -= n; off += n; p += n;
    }
}

static void mem_free_bos(cl_mem r) {
    if (r->tail.handle) a740_kmd_bo_free(r->context->device->kmd, &r->tail);
    if (r->bo.handle) a740_kmd_bo_free(r->context->device->kmd, &r->bo);
}

/* =========================================================================
 * Platform & Device API
 * ========================================================================= */

cl_int CL_API_CALL a740_clGetPlatformIDs(cl_uint num_entries, cl_platform_id *platforms, cl_uint *num_platforms) {
    if ((!platforms && !num_platforms) || (platforms && num_entries == 0))
        return CL_INVALID_VALUE;
    cl_platform_id p = a740_cl_get_platform();
    if (!p) {
        if (num_platforms) *num_platforms = 0;
        return CL_SUCCESS;
    }
    if (num_platforms) *num_platforms = 1;
    if (platforms) platforms[0] = p;
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clIcdGetPlatformIDsKHR(cl_uint num_entries, cl_platform_id *platforms, cl_uint *num_platforms) {
    cl_platform_id p = a740_cl_get_platform();
    if (!p) return CL_PLATFORM_NOT_FOUND_KHR;
    return a740_clGetPlatformIDs(num_entries, platforms, num_platforms);
}

static const char *kPlatformExtensions =
    "cl_khr_icd cl_khr_il_program cl_khr_global_int32_base_atomics cl_khr_global_int32_extended_atomics "
    "cl_khr_local_int32_base_atomics cl_khr_local_int32_extended_atomics cl_khr_byte_addressable_store "
    "cl_khr_3d_image_writes";

cl_int CL_API_CALL a740_clGetPlatformInfo(cl_platform_id platform, cl_platform_info param_name,
                                          size_t param_value_size, void *param_value, size_t *param_value_size_ret) {
    if (!platform) platform = a740_cl_get_platform();
    if (!platform || platform->magic != A740_CL_MAGIC_PLATFORM) return CL_INVALID_PLATFORM;
    switch (param_name) {
        case CL_PLATFORM_PROFILE:    return ret_str("FULL_PROFILE", param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_VERSION:    return ret_str("OpenCL 3.0 Xiaomi Pad 6S Pro Adreno 740 Native", param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_NAME:       return ret_str("Xiaomi Pad 6S Pro Adreno 740 OpenCL", param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_VENDOR:     return ret_str("Qualcomm / Xiaomi", param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_EXTENSIONS: return ret_str(kPlatformExtensions, param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_ICD_SUFFIX_KHR: return ret_str("A740", param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_NUMERIC_VERSION: return ret_u32(CL_MAKE_VERSION(3, 0, 0), param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_HOST_TIMER_RESOLUTION: return ret_u64(1ULL, param_value_size, param_value, param_value_size_ret);
        case CL_PLATFORM_EXTENSIONS_WITH_VERSION: {
            static const cl_name_version exts[] = {
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_icd" },
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_il_program" },
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_global_int32_base_atomics" },
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_local_int32_base_atomics" },
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_byte_addressable_store" },
            };
            return ret_info(exts, sizeof(exts), param_value_size, param_value, param_value_size_ret);
        }
        default: return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clGetDeviceIDs(cl_platform_id platform, cl_device_type device_type,
                                       cl_uint num_entries, cl_device_id *devices, cl_uint *num_devices) {
    if (!platform) platform = a740_cl_get_platform();
    if (!platform || platform->magic != A740_CL_MAGIC_PLATFORM) return CL_INVALID_PLATFORM;
    if ((devices && num_entries == 0) || (!devices && !num_devices)) return CL_INVALID_VALUE;
    cl_device_type valid_mask = CL_DEVICE_TYPE_DEFAULT | CL_DEVICE_TYPE_CPU | CL_DEVICE_TYPE_GPU |
                                CL_DEVICE_TYPE_ACCELERATOR | CL_DEVICE_TYPE_CUSTOM;
    if (device_type != CL_DEVICE_TYPE_ALL && (device_type & ~valid_mask)) return CL_INVALID_DEVICE_TYPE;
    if (!(device_type & (CL_DEVICE_TYPE_GPU | CL_DEVICE_TYPE_DEFAULT))) {
        if (num_devices) *num_devices = 0;
        return CL_DEVICE_NOT_FOUND;
    }
    if (num_devices) *num_devices = 1;
    if (devices) devices[0] = platform->device;
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clGetDeviceInfo(cl_device_id device, cl_device_info param_name,
                                        size_t param_value_size, void *param_value, size_t *param_value_size_ret) {
    if (!device || device->magic != A740_CL_MAGIC_DEVICE) return CL_INVALID_DEVICE;
    switch (param_name) {
        case CL_DEVICE_TYPE: return ret_u64(CL_DEVICE_TYPE_GPU, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_VENDOR_ID: return ret_u32(0x5143u, param_value_size, param_value, param_value_size_ret); /* Qualcomm */
        case CL_DEVICE_MAX_COMPUTE_UNITS: return ret_u32(device->kmd_info.num_compute_units ? device->kmd_info.num_compute_units : 6u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS: return ret_u32(3u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_WORK_GROUP_SIZE: return ret_sz(A740_DEVICE_WG_MAX, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_WORK_ITEM_SIZES: {
            size_t sizes[3] = { A740_DEVICE_WG_MAX, A740_DEVICE_WG_MAX, 64u };
            return ret_info(sizes, sizeof(sizes), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_PREFERRED_VECTOR_WIDTH_CHAR:
        case CL_DEVICE_NATIVE_VECTOR_WIDTH_CHAR:   return ret_u32(4u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PREFERRED_VECTOR_WIDTH_SHORT:
        case CL_DEVICE_NATIVE_VECTOR_WIDTH_SHORT:  return ret_u32(2u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PREFERRED_VECTOR_WIDTH_INT:
        case CL_DEVICE_NATIVE_VECTOR_WIDTH_INT:
        case CL_DEVICE_PREFERRED_VECTOR_WIDTH_LONG:
        case CL_DEVICE_NATIVE_VECTOR_WIDTH_LONG:
        case CL_DEVICE_PREFERRED_VECTOR_WIDTH_FLOAT:
        case CL_DEVICE_NATIVE_VECTOR_WIDTH_FLOAT:  return ret_u32(1u, param_value_size, param_value, param_value_size_ret);
        /* The source compiler cannot yet lower half2 arithmetic. */
        case CL_DEVICE_PREFERRED_VECTOR_WIDTH_HALF:
        case CL_DEVICE_NATIVE_VECTOR_WIDTH_HALF:   return ret_u32(0u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PREFERRED_VECTOR_WIDTH_DOUBLE:
        case CL_DEVICE_NATIVE_VECTOR_WIDTH_DOUBLE: return ret_u32(0u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_CLOCK_FREQUENCY: return ret_u32((cl_uint)(device->kmd_info.max_freq_hz / 1000000ULL), param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_ADDRESS_BITS: return ret_u32(64u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_MEM_ALLOC_SIZE: return ret_u64(device->max_alloc_size, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_IMAGE_SUPPORT: return ret_u32(CL_TRUE, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_READ_IMAGE_ARGS: return ret_u32(128u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_WRITE_IMAGE_ARGS:
        case CL_DEVICE_MAX_READ_WRITE_IMAGE_ARGS: return ret_u32(64u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_IMAGE2D_MAX_WIDTH:
        case CL_DEVICE_IMAGE2D_MAX_HEIGHT: return ret_sz(16384u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_IMAGE3D_MAX_WIDTH:
        case CL_DEVICE_IMAGE3D_MAX_HEIGHT:
        case CL_DEVICE_IMAGE3D_MAX_DEPTH: return ret_sz(2048u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_IMAGE_MAX_BUFFER_SIZE: return ret_sz(134217728u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_IMAGE_MAX_ARRAY_SIZE: return ret_sz(2048u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_IMAGE_PITCH_ALIGNMENT:
        case CL_DEVICE_IMAGE_BASE_ADDRESS_ALIGNMENT: return ret_u32(64u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_SAMPLERS: return ret_u32(16u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_PARAMETER_SIZE: return ret_sz(1024u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MEM_BASE_ADDR_ALIGN: return ret_u32(4096u * 8u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MIN_DATA_TYPE_ALIGN_SIZE: return ret_u32(128u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_HALF_FP_CONFIG: return ret_u64(0, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_SINGLE_FP_CONFIG:
        case CL_DEVICE_DOUBLE_FP_CONFIG:
            return ret_u64(CL_FP_INF_NAN | CL_FP_ROUND_TO_NEAREST | CL_FP_FMA, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_GLOBAL_MEM_CACHE_TYPE: return ret_u32(CL_READ_WRITE_CACHE, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_GLOBAL_MEM_CACHELINE_SIZE: return ret_u32(64u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_GLOBAL_MEM_CACHE_SIZE: return ret_u64(1024ULL * 1024ULL, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_GLOBAL_MEM_SIZE: return ret_u64(device->global_mem_size, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_CONSTANT_BUFFER_SIZE: return ret_u64(65536ULL, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_MAX_CONSTANT_ARGS: return ret_u32(8u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_LOCAL_MEM_TYPE: return ret_u32(CL_LOCAL, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_LOCAL_MEM_SIZE: return ret_u64(32768ULL, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_ERROR_CORRECTION_SUPPORT: return ret_u32(CL_FALSE, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_HOST_UNIFIED_MEMORY: return ret_u32(CL_TRUE, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PROFILING_TIMER_RESOLUTION: return ret_sz(52u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_AVAILABLE: {
            a740_mutex_lock(&device->lock);
            cl_bool available = !atomic_load(&device->lost) || !device->active_contexts;
            a740_mutex_unlock(&device->lock);
            return ret_u32(available, param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_ENDIAN_LITTLE:
        case CL_DEVICE_COMPILER_AVAILABLE:
        case CL_DEVICE_LINKER_AVAILABLE: return ret_u32(CL_TRUE, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_EXECUTION_CAPABILITIES: return ret_u64(CL_EXEC_KERNEL | CL_EXEC_NATIVE_KERNEL, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_QUEUE_ON_HOST_PROPERTIES: return ret_u64(CL_QUEUE_PROFILING_ENABLE | CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_NAME: return ret_str("Qualcomm(R) Adreno(TM) 740", param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_VENDOR: return ret_str("Qualcomm / Xiaomi", param_value_size, param_value, param_value_size_ret);
        case CL_DRIVER_VERSION: return ret_str("1.0.8-a740-native", param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PROFILE: return ret_str("FULL_PROFILE", param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_VERSION: return ret_str("OpenCL 3.0 Adreno740 Native", param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_OPENCL_C_VERSION: return ret_str("OpenCL C 1.2 ", param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_EXTENSIONS: return ret_str(kPlatformExtensions, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PLATFORM: return ret_ptr(device->platform, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_BUILT_IN_KERNELS: return ret_str("", param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PARENT_DEVICE: return ret_ptr(NULL, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PARTITION_MAX_SUB_DEVICES: return ret_u32(0u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PARTITION_PROPERTIES:
        case CL_DEVICE_PARTITION_TYPE: {
            cl_device_partition_property z = 0;
            return ret_info(&z, sizeof(z), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_PARTITION_AFFINITY_DOMAIN: return ret_u64(0ULL, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_REFERENCE_COUNT: return ret_u32(1u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PREFERRED_INTEROP_USER_SYNC: return ret_u32(CL_TRUE, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PRINTF_BUFFER_SIZE: return ret_sz(1048576u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_SVM_CAPABILITIES: return ret_u64(0, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_IL_VERSION: return ret_str("SPIR-V_1.2", param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_NUMERIC_VERSION: return ret_u32(CL_MAKE_VERSION(3, 0, 0), param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_ATOMIC_MEMORY_CAPABILITIES:
        case CL_DEVICE_ATOMIC_FENCE_CAPABILITIES:
            return ret_u64(CL_DEVICE_ATOMIC_ORDER_RELAXED | CL_DEVICE_ATOMIC_ORDER_ACQ_REL |
                           CL_DEVICE_ATOMIC_SCOPE_WORK_GROUP | CL_DEVICE_ATOMIC_SCOPE_DEVICE,
                           param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_NON_UNIFORM_WORK_GROUP_SUPPORT:
        case CL_DEVICE_WORK_GROUP_COLLECTIVE_FUNCTIONS_SUPPORT:
        case CL_DEVICE_GENERIC_ADDRESS_SPACE_SUPPORT:
        case CL_DEVICE_PIPE_SUPPORT:
            return ret_u32(CL_FALSE, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_DEVICE_ENQUEUE_CAPABILITIES:
        case CL_DEVICE_QUEUE_ON_DEVICE_PROPERTIES:
            return ret_u64(0ULL, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_PREFERRED_WORK_GROUP_SIZE_MULTIPLE:
            return ret_sz(64u, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_OPENCL_C_ALL_VERSIONS: {
            static const cl_name_version vers[] = {
                { CL_MAKE_VERSION(1, 0, 0), "OpenCL C" },
                { CL_MAKE_VERSION(1, 1, 0), "OpenCL C" },
                { CL_MAKE_VERSION(1, 2, 0), "OpenCL C" },
                { CL_MAKE_VERSION(3, 0, 0), "OpenCL C" },
            };
            return ret_info(vers, sizeof(vers), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_OPENCL_C_FEATURES: {
            static const cl_name_version feats[] = {
                { CL_MAKE_VERSION(3, 0, 0), "__opencl_c_images" },
                { CL_MAKE_VERSION(3, 0, 0), "__opencl_c_3d_image_writes" },
            };
            return ret_info(feats, sizeof(feats), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_EXTENSIONS_WITH_VERSION: {
            static const cl_name_version exts[] = {
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_icd" },
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_il_program" },
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_global_int32_base_atomics" },
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_local_int32_base_atomics" },
                { CL_MAKE_VERSION(1, 0, 0), "cl_khr_byte_addressable_store" },
            };
            return ret_info(exts, sizeof(exts), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_ILS_WITH_VERSION: {
            static const cl_name_version ils[] = {
                { CL_MAKE_VERSION(1, 2, 0), "SPIR-V" },
            };
            return ret_info(ils, sizeof(ils), param_value_size, param_value, param_value_size_ret);
        }
        case CL_DEVICE_BUILT_IN_KERNELS_WITH_VERSION:
            return ret_info(NULL, 0, param_value_size, param_value, param_value_size_ret);
        case CL_DEVICE_LATEST_CONFORMANCE_VERSION_PASSED:
            return ret_str("", param_value_size, param_value, param_value_size_ret);
        default:
            return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clRetainDevice(cl_device_id device) {
    return (device && device->magic == A740_CL_MAGIC_DEVICE) ? CL_SUCCESS : CL_INVALID_DEVICE;
}

cl_int CL_API_CALL a740_clReleaseDevice(cl_device_id device) {
    return (device && device->magic == A740_CL_MAGIC_DEVICE) ? CL_SUCCESS : CL_INVALID_DEVICE;
}

cl_int CL_API_CALL a740_clCreateSubDevices(cl_device_id in_device, const cl_device_partition_property *properties,
                                           cl_uint num_devices, cl_device_id *out_devices, cl_uint *num_devices_ret) {
    (void)properties; (void)num_devices; (void)out_devices; (void)num_devices_ret;
    if (!in_device || in_device->magic != A740_CL_MAGIC_DEVICE) return CL_INVALID_DEVICE;
    return CL_DEVICE_PARTITION_FAILED;
}

/* =========================================================================
 * Context API
 * ========================================================================= */

/* All queues use a single WDDM device. An uncertain fence invalidates every
 * context sharing that device. Keep the old handle until all dependent BOs,
 * programs and queues have been released. Never replay a failed submission. */
static bool acquire_context_device(cl_device_id dev) {
    bool ok = true;
    a740_mutex_lock(&dev->lock);
    if (atomic_load(&dev->lost)) {
        a740_kmd_dev_t *fresh = dev->active_contexts ? NULL : a740_kmd_open();
        a740_kmd_info_t info;
        if (fresh && !a740_kmd_get_info(fresh, &info) && info.chip_id == dev->kmd_info.chip_id &&
            info.gpu_id == dev->kmd_info.gpu_id) {
            a740_kmd_close(dev->kmd);
            dev->kmd = fresh;
            atomic_store(&dev->lost, false);
            trace_cl_event("device-reopened", CL_SUCCESS, 0, NULL);
        } else {
            if (fresh) a740_kmd_close(fresh);
            ok = false;
        }
    }
    if (ok) ++dev->active_contexts;
    a740_mutex_unlock(&dev->lock);
    return ok;
}

cl_context CL_API_CALL a740_clCreateContext(const cl_context_properties *properties, cl_uint num_devices,
                                            const cl_device_id *devices,
                                            void (CL_API_CALL *pfn_notify)(const char *, const void *, size_t, void *),
                                            void *user_data, cl_int *errcode_ret) {
    if (num_devices == 0 || !devices) {
        if (errcode_ret) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
    if (!devices[0] || devices[0]->magic != A740_CL_MAGIC_DEVICE) {
        if (errcode_ret) *errcode_ret = CL_INVALID_DEVICE;
        return NULL;
    }
    cl_context ctx = (cl_context)calloc(1, sizeof(*ctx));
    if (!ctx) {
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    if (!acquire_context_device(devices[0])) {
        free(ctx);
        if (errcode_ret) *errcode_ret = CL_DEVICE_NOT_AVAILABLE;
        return NULL;
    }
    ctx->dispatch = &g_a740_icd_dispatch;
    ctx->magic = A740_CL_MAGIC_CONTEXT;
    atomic_init(&ctx->refcnt, 1);
    ctx->device = devices[0];
    ctx->pfn_notify = pfn_notify;
    ctx->user_data = user_data;
    a740_mutex_init(&ctx->lock);
    if (properties) {
        size_t n = 0;
        while (properties[n] != 0) n += 2;
        n++;
        ctx->properties = (cl_context_properties *)malloc(n * sizeof(cl_context_properties));
        if (ctx->properties) {
            memcpy(ctx->properties, properties, n * sizeof(cl_context_properties));
            ctx->num_properties = n;
        }
    }
    if (errcode_ret) *errcode_ret = CL_SUCCESS;
    return ctx;
}

cl_context CL_API_CALL a740_clCreateContextFromType(const cl_context_properties *properties, cl_device_type device_type,
                                                    void (CL_API_CALL *pfn_notify)(const char *, const void *, size_t, void *),
                                                    void *user_data, cl_int *errcode_ret) {
    cl_platform_id p = a740_cl_get_platform();
    cl_device_id dev = NULL;
    cl_int rc = a740_clGetDeviceIDs(p, device_type, 1, &dev, NULL);
    if (rc != CL_SUCCESS) {
        if (errcode_ret) *errcode_ret = rc;
        return NULL;
    }
    return a740_clCreateContext(properties, 1, &dev, pfn_notify, user_data, errcode_ret);
}

cl_int CL_API_CALL a740_clRetainContext(cl_context context) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) return CL_INVALID_CONTEXT;
    atomic_fetch_add(&context->refcnt, 1);
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clReleaseContext(cl_context context) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) return CL_INVALID_CONTEXT;
    if (atomic_fetch_sub(&context->refcnt, 1) == 1) {
        a740_dtor_cb_t *cb = context->dtors;
        while (cb) {
            a740_dtor_cb_t *next = cb->next;
            if (cb->pfn) cb->pfn(context, cb->user_data);
            free(cb);
            cb = next;
        }
        a740_mutex_lock(&context->device->lock);
        --context->device->active_contexts;
        a740_mutex_unlock(&context->device->lock);
        a740_mutex_destroy(&context->lock);
        free(context->properties);
        context->magic = 0;
        free(context);
    }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clGetContextInfo(cl_context context, cl_context_info param_name,
                                         size_t param_value_size, void *param_value, size_t *param_value_size_ret) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) return CL_INVALID_CONTEXT;
    switch (param_name) {
        case CL_CONTEXT_REFERENCE_COUNT: return ret_u32((cl_uint)atomic_load(&context->refcnt), param_value_size, param_value, param_value_size_ret);
        case CL_CONTEXT_NUM_DEVICES:     return ret_u32(1u, param_value_size, param_value, param_value_size_ret);
        case CL_CONTEXT_DEVICES:         return ret_ptr(context->device, param_value_size, param_value, param_value_size_ret);
        case CL_CONTEXT_PROPERTIES:
            return ret_info(context->properties, context->num_properties * sizeof(cl_context_properties),
                            param_value_size, param_value, param_value_size_ret);
        default: return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clSetContextDestructorCallback(cl_context context,
                                                       void (CL_API_CALL *pfn_notify)(cl_context, void *),
                                                       void *user_data) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) return CL_INVALID_CONTEXT;
    if (!pfn_notify) return CL_INVALID_VALUE;
    a740_dtor_cb_t *cb = (a740_dtor_cb_t *)malloc(sizeof(*cb));
    if (!cb) return CL_OUT_OF_HOST_MEMORY;
    cb->pfn = (void (CL_API_CALL *)(void *, void *))(void *)pfn_notify;
    cb->user_data = user_data;
    a740_mutex_lock(&context->lock);
    cb->next = context->dtors;
    context->dtors = cb;
    a740_mutex_unlock(&context->lock);
    return CL_SUCCESS;
}

/* =========================================================================
 * Command Queue API
 * ========================================================================= */

cl_command_queue CL_API_CALL a740_clCreateCommandQueue(cl_context context, cl_device_id device,
                                                       cl_command_queue_properties properties, cl_int *errcode_ret) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) {
        if (errcode_ret) *errcode_ret = CL_INVALID_CONTEXT;
        return NULL;
    }
    if (!device || device != context->device) {
        if (errcode_ret) *errcode_ret = CL_INVALID_DEVICE;
        return NULL;
    }
    if (atomic_load(&device->lost)) {
        if (errcode_ret) *errcode_ret = CL_OUT_OF_RESOURCES;
        return NULL;
    }
    cl_command_queue q = (cl_command_queue)calloc(1, sizeof(*q));
    if (!q) {
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    q->dispatch = &g_a740_icd_dispatch;
    q->magic = A740_CL_MAGIC_QUEUE;
    atomic_init(&q->refcnt, 1);
    q->context = context;
    atomic_fetch_add(&context->refcnt, 1);
    q->device = device;
    q->properties = properties;
    a740_mutex_init(&q->lock);
    if (errcode_ret) *errcode_ret = CL_SUCCESS;
    return q;
}

cl_command_queue CL_API_CALL a740_clCreateCommandQueueWithProperties(cl_context context, cl_device_id device,
                                                                     const cl_queue_properties *properties, cl_int *errcode_ret) {
    cl_command_queue_properties props = 0;
    if (properties) {
        for (size_t i = 0; properties[i] != 0; i += 2) {
            if (properties[i] == CL_QUEUE_PROPERTIES) props = properties[i + 1];
        }
    }
    return a740_clCreateCommandQueue(context, device, props, errcode_ret);
}

cl_int CL_API_CALL a740_clRetainCommandQueue(cl_command_queue q) {
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    atomic_fetch_add(&q->refcnt, 1);
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clReleaseCommandQueue(cl_command_queue q) {
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    if (atomic_fetch_sub(&q->refcnt, 1) == 1) {
        a740_mutex_destroy(&q->lock);
        a740_clReleaseContext(q->context);
        q->magic = 0;
        free(q);
    }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clGetCommandQueueInfo(cl_command_queue q, cl_command_queue_info param_name,
                                              size_t param_value_size, void *param_value, size_t *param_value_size_ret) {
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    switch (param_name) {
        case CL_QUEUE_CONTEXT:         return ret_ptr(q->context, param_value_size, param_value, param_value_size_ret);
        case CL_QUEUE_DEVICE:          return ret_ptr(q->device, param_value_size, param_value, param_value_size_ret);
        case CL_QUEUE_REFERENCE_COUNT: return ret_u32((cl_uint)atomic_load(&q->refcnt), param_value_size, param_value, param_value_size_ret);
        case CL_QUEUE_PROPERTIES:      return ret_u64(q->properties, param_value_size, param_value, param_value_size_ret);
        default: return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clFinish(cl_command_queue q) {
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    /* Synchronous dispatch holds this lock through the only fence wait. */
    a740_mutex_lock(&q->lock);
    cl_int rc = atomic_load(&q->device->lost) ? CL_OUT_OF_RESOURCES : q->dispatch_error;
    a740_mutex_unlock(&q->lock);
    return rc;
}

cl_int CL_API_CALL a740_clFlush(cl_command_queue q) {
    return a740_clFinish(q);
}

static cl_int wait_queue(cl_command_queue q, cl_uint n, const cl_event *list) {
    cl_int rc = wait_event_list(n, list);
    return rc == CL_SUCCESS ? a740_clFinish(q) : rc;
}

/* =========================================================================
 * Memory Objects (Buffers, Sub-Buffers, Images, SVM)
 * ========================================================================= */

cl_mem CL_API_CALL a740_clCreateBuffer(cl_context context, cl_mem_flags flags, size_t size,
                                       void *host_ptr, cl_int *errcode_ret) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) {
        if (errcode_ret) *errcode_ret = CL_INVALID_CONTEXT;
        return NULL;
    }
    if (size == 0 || size > context->device->max_alloc_size) {
        trace_cl_event("buffer", CL_INVALID_BUFFER_SIZE, size, NULL);
        if (errcode_ret) *errcode_ret = CL_INVALID_BUFFER_SIZE;
        return NULL;
    }
    if (atomic_load(&context->device->lost)) {
        trace_cl_event("buffer", CL_OUT_OF_RESOURCES, size, "lost device, release stale contexts");
        if (errcode_ret) *errcode_ret = CL_OUT_OF_RESOURCES;
        return NULL;
    }
    bool use_hp = (flags & CL_MEM_USE_HOST_PTR) != 0;
    bool copy_hp = (flags & CL_MEM_COPY_HOST_PTR) != 0;
    if ((use_hp || copy_hp) && !host_ptr) {
        if (errcode_ret) *errcode_ret = CL_INVALID_HOST_PTR;
        return NULL;
    }
    if (!use_hp && !copy_hp && host_ptr) {
        if (errcode_ret) *errcode_ret = CL_INVALID_HOST_PTR;
        return NULL;
    }

    cl_mem m = (cl_mem)calloc(1, sizeof(*m));
    if (!m) {
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    m->context = context;
    m->size = size;
    size_t head = size > A740_GEM_MAX_BYTES ? (size_t)A740_GEM_MAX_BYTES : size;
    if (a740_kmd_bo_alloc(context->device->kmd, head, A740_MSM_BO_CACHED_COHERENT, &m->bo) != 0 ||
        (size > head && (m->bo.gpu_va > UINT64_MAX - size ||
         a740_kmd_bo_alloc_at(context->device->kmd, size-head, m->bo.flags, m->bo.gpu_va+head, &m->tail))) ||
        !mem_valid(m)) {
        trace_cl_event("buffer", CL_MEM_OBJECT_ALLOCATION_FAILURE, size, "GPU mapping unavailable");
        mem_free_bos(m);
        free(m);
        if (errcode_ret) *errcode_ret = CL_MEM_OBJECT_ALLOCATION_FAILURE;
        return NULL;
    }
    if (use_hp || copy_hp) {
        bool ok = mem_begin(m, A740_MSM_PREP_WRITE);
        if (ok) {
            mem_transfer(m, 0, host_ptr, size, true);
            ok = mem_end(m);
        }
        if (!ok) {
            mem_free_bos(m);
            free(m);
            if (errcode_ret) *errcode_ret = CL_OUT_OF_RESOURCES;
            return NULL;
        }
    }
    m->dispatch = &g_a740_icd_dispatch;
    m->magic = A740_CL_MAGIC_MEM;
    atomic_init(&m->refcnt, 1);
    atomic_fetch_add(&context->refcnt, 1);
    m->type = CL_MEM_OBJECT_BUFFER;
    m->flags = flags;
    m->host_ptr = use_hp ? host_ptr : NULL;
    m->owns_bo = true;
    a740_mutex_init(&m->lock);

    if (errcode_ret) *errcode_ret = CL_SUCCESS;
    return m;
}

cl_mem CL_API_CALL a740_clCreateBufferWithProperties(cl_context context, const cl_mem_properties *properties,
                                                     cl_mem_flags flags, size_t size, void *host_ptr, cl_int *errcode_ret) {
    (void)properties;
    return a740_clCreateBuffer(context, flags, size, host_ptr, errcode_ret);
}

cl_mem CL_API_CALL a740_clCreateSubBuffer(cl_mem buffer, cl_mem_flags flags, cl_buffer_create_type create_type,
                                          const void *create_info, cl_int *errcode_ret) {
    if (!buffer || buffer->magic != A740_CL_MAGIC_MEM || buffer->parent) {
        if (errcode_ret) *errcode_ret = CL_INVALID_MEM_OBJECT;
        return NULL;
    }
    if (create_type != CL_BUFFER_CREATE_TYPE_REGION || !create_info) {
        if (errcode_ret) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
    const cl_buffer_region *reg = (const cl_buffer_region *)create_info;
    if (reg->size == 0 || reg->origin > buffer->size || reg->size > buffer->size - reg->origin) {
        if (errcode_ret) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
    cl_mem sub = (cl_mem)calloc(1, sizeof(*sub));
    if (!sub) {
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    sub->dispatch = &g_a740_icd_dispatch;
    sub->magic = A740_CL_MAGIC_MEM;
    atomic_init(&sub->refcnt, 1);
    sub->context = buffer->context;
    atomic_fetch_add(&buffer->context->refcnt, 1);
    sub->type = CL_MEM_OBJECT_BUFFER;
    sub->flags = flags ? flags : buffer->flags;
    sub->size = reg->size;
    sub->parent = buffer;
    atomic_fetch_add(&buffer->refcnt, 1);
    sub->offset = reg->origin;
    sub->owns_bo = false;
    a740_mutex_init(&sub->lock);
    if (errcode_ret) *errcode_ret = CL_SUCCESS;
    return sub;
}

cl_int CL_API_CALL a740_clReleaseMemObject(cl_mem memobj);

cl_mem CL_API_CALL a740_clCreateImage(cl_context context, cl_mem_flags flags, const cl_image_format *image_format,
                                      const cl_image_desc *image_desc, void *host_ptr, cl_int *errcode_ret) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) {
        if (errcode_ret) *errcode_ret = CL_INVALID_CONTEXT;
        return NULL;
    }
    if (!image_format || !image_desc || image_desc->image_width == 0) {
        if (errcode_ret) *errcode_ret = CL_INVALID_IMAGE_DESCRIPTOR;
        return NULL;
    }
    size_t esz = image_element_size(image_format);
    size_t w = image_desc->image_width;
    size_t h = image_desc->image_height ? image_desc->image_height : 1u;
    size_t d = image_desc->image_depth ? image_desc->image_depth : 1u;
    if (!esz || w > (SIZE_MAX - 63u) / esz) {
        if (errcode_ret) *errcode_ret = CL_INVALID_IMAGE_SIZE;
        return NULL;
    }
    size_t row_pitch = image_desc->image_row_pitch ? image_desc->image_row_pitch : ((w * esz + 63u) & ~(size_t)63);
    if (row_pitch < w * esz || h > SIZE_MAX / row_pitch) {
        if (errcode_ret) *errcode_ret = CL_INVALID_IMAGE_SIZE;
        return NULL;
    }
    size_t slice_pitch = image_desc->image_slice_pitch ? image_desc->image_slice_pitch : (row_pitch * h);
    if (slice_pitch < row_pitch * h || d > context->device->max_alloc_size / slice_pitch) {
        if (errcode_ret) *errcode_ret = CL_INVALID_IMAGE_SIZE;
        return NULL;
    }
    size_t total = slice_pitch * d;

    cl_mem m = a740_clCreateBuffer(context, flags & ~(CL_MEM_COPY_HOST_PTR | CL_MEM_USE_HOST_PTR), total, NULL, errcode_ret);
    if (!m) return NULL;
    m->type = image_desc->image_type;
    m->flags = flags;
    m->img_format = *image_format;
    m->img_desc = *image_desc;
    m->img_desc.image_height = h;
    m->img_desc.image_depth = d;
    m->img_desc.image_row_pitch = row_pitch;
    m->img_desc.image_slice_pitch = slice_pitch;
    m->element_size = esz;
    if ((flags & (CL_MEM_COPY_HOST_PTR | CL_MEM_USE_HOST_PTR)) && host_ptr && m->bo.cpu_ptr) {
        if (!mem_begin(m, A740_MSM_PREP_WRITE)) {
            a740_clReleaseMemObject(m);
            if (errcode_ret) *errcode_ret = CL_OUT_OF_RESOURCES;
            return NULL;
        }
        size_t src_rp = image_desc->image_row_pitch ? image_desc->image_row_pitch : (w * esz);
        for (size_t z = 0; z < d; z++) {
            for (size_t y = 0; y < h; y++) {
                size_t src_sp = image_desc->image_slice_pitch ? image_desc->image_slice_pitch : h * src_rp;
                mem_transfer(m, z * slice_pitch + y * row_pitch,
                             (uint8_t *)host_ptr + z * src_sp + y * src_rp, w * esz, true);
            }
        }
        if (!mem_end(m)) {
            a740_clReleaseMemObject(m);
            if (errcode_ret) *errcode_ret = CL_OUT_OF_RESOURCES;
            return NULL;
        }
    }
    return m;
}

cl_mem CL_API_CALL a740_clCreateImageWithProperties(cl_context context, const cl_mem_properties *properties,
                                                    cl_mem_flags flags, const cl_image_format *image_format,
                                                    const cl_image_desc *image_desc, void *host_ptr, cl_int *errcode_ret) {
    (void)properties;
    return a740_clCreateImage(context, flags, image_format, image_desc, host_ptr, errcode_ret);
}

cl_mem CL_API_CALL a740_clCreateImage2D(cl_context context, cl_mem_flags flags, const cl_image_format *image_format,
                                        size_t w, size_t h, size_t row_pitch, void *host_ptr, cl_int *errcode_ret) {
    cl_image_desc d;
    memset(&d, 0, sizeof(d));
    d.image_type = CL_MEM_OBJECT_IMAGE2D;
    d.image_width = w; d.image_height = h; d.image_depth = 1; d.image_row_pitch = row_pitch;
    return a740_clCreateImage(context, flags, image_format, &d, host_ptr, errcode_ret);
}

cl_mem CL_API_CALL a740_clCreateImage3D(cl_context context, cl_mem_flags flags, const cl_image_format *image_format,
                                        size_t w, size_t h, size_t depth, size_t row_pitch, size_t slice_pitch,
                                        void *host_ptr, cl_int *errcode_ret) {
    cl_image_desc d;
    memset(&d, 0, sizeof(d));
    d.image_type = CL_MEM_OBJECT_IMAGE3D;
    d.image_width = w; d.image_height = h; d.image_depth = depth;
    d.image_row_pitch = row_pitch; d.image_slice_pitch = slice_pitch;
    return a740_clCreateImage(context, flags, image_format, &d, host_ptr, errcode_ret);
}

cl_int CL_API_CALL a740_clRetainMemObject(cl_mem memobj) {
    if (!memobj || memobj->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    atomic_fetch_add(&memobj->refcnt, 1);
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clReleaseMemObject(cl_mem memobj) {
    if (!memobj || memobj->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    if (atomic_fetch_sub(&memobj->refcnt, 1) == 1) {
        a740_dtor_cb_t *cb = memobj->dtors;
        while (cb) {
            a740_dtor_cb_t *next = cb->next;
            if (cb->pfn) cb->pfn(memobj, cb->user_data);
            free(cb);
            cb = next;
        }
        while (memobj->maps) {
            struct a740_map *map = memobj->maps;
            memobj->maps = map->next;
            if (map->owns_ptr) free(map->ptr);
            mem_end(mem_root(memobj));
            free(map);
        }
        if (memobj->owns_bo) mem_free_bos(memobj);
        if (memobj->parent) a740_clReleaseMemObject(memobj->parent);
        a740_mutex_destroy(&memobj->lock);
        a740_clReleaseContext(memobj->context);
        memobj->magic = 0;
        free(memobj);
    }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clGetSupportedImageFormats(cl_context context, cl_mem_flags flags, cl_mem_object_type image_type,
                                                   cl_uint num_entries, cl_image_format *image_formats, cl_uint *num_image_formats) {
    (void)flags; (void)image_type;
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) return CL_INVALID_CONTEXT;
    static const cl_image_format fmts[] = {
        { CL_RGBA, CL_UNORM_INT8 }, { CL_RGBA, CL_FLOAT }, { CL_RGBA, CL_HALF_FLOAT },
        { CL_RGBA, CL_UNSIGNED_INT32 }, { CL_RGBA, CL_SIGNED_INT32 },
        { CL_BGRA, CL_UNORM_INT8 }, { CL_R, CL_UNORM_INT8 }, { CL_R, CL_FLOAT },
        { CL_RG, CL_UNORM_INT8 }, { CL_RG, CL_FLOAT },
    };
    cl_uint cnt = (cl_uint)(sizeof(fmts) / sizeof(fmts[0]));
    if (num_image_formats) *num_image_formats = cnt;
    if (image_formats && num_entries > 0) {
        cl_uint n = num_entries < cnt ? num_entries : cnt;
        memcpy(image_formats, fmts, n * sizeof(cl_image_format));
    }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clGetMemObjectInfo(cl_mem m, cl_mem_info param_name, size_t sz, void *val, size_t *ret) {
    if (!m || m->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    switch (param_name) {
        case CL_MEM_TYPE: return ret_u32(m->type, sz, val, ret);
        case CL_MEM_FLAGS: return ret_u64(m->flags, sz, val, ret);
        case CL_MEM_SIZE: return ret_sz(m->size, sz, val, ret);
        case CL_MEM_HOST_PTR: return ret_ptr(m->host_ptr, sz, val, ret);
        case CL_MEM_MAP_COUNT: return ret_u32(m->map_count, sz, val, ret);
        case CL_MEM_REFERENCE_COUNT: return ret_u32((cl_uint)atomic_load(&m->refcnt), sz, val, ret);
        case CL_MEM_CONTEXT: return ret_ptr(m->context, sz, val, ret);
        case CL_MEM_ASSOCIATED_MEMOBJECT: return ret_ptr(m->parent, sz, val, ret);
        case CL_MEM_OFFSET: return ret_sz(m->offset, sz, val, ret);
        case CL_MEM_USES_SVM_POINTER: return ret_u32(CL_FALSE, sz, val, ret);
        default: return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clGetImageInfo(cl_mem m, cl_image_info param_name, size_t sz, void *val, size_t *ret) {
    if (!m || m->magic != A740_CL_MAGIC_MEM || m->type == CL_MEM_OBJECT_BUFFER) return CL_INVALID_MEM_OBJECT;
    switch (param_name) {
        case CL_IMAGE_FORMAT: return ret_info(&m->img_format, sizeof(m->img_format), sz, val, ret);
        case CL_IMAGE_ELEMENT_SIZE: return ret_sz(m->element_size, sz, val, ret);
        case CL_IMAGE_ROW_PITCH: return ret_sz(m->img_desc.image_row_pitch, sz, val, ret);
        case CL_IMAGE_SLICE_PITCH: return ret_sz(m->img_desc.image_slice_pitch, sz, val, ret);
        case CL_IMAGE_WIDTH: return ret_sz(m->img_desc.image_width, sz, val, ret);
        case CL_IMAGE_HEIGHT: return ret_sz(m->img_desc.image_height, sz, val, ret);
        case CL_IMAGE_DEPTH: return ret_sz(m->img_desc.image_depth, sz, val, ret);
        case CL_IMAGE_ARRAY_SIZE: return ret_sz(m->img_desc.image_array_size, sz, val, ret);
        case CL_IMAGE_NUM_MIP_LEVELS: return ret_u32(m->img_desc.num_mip_levels, sz, val, ret);
        case CL_IMAGE_NUM_SAMPLES: return ret_u32(m->img_desc.num_samples, sz, val, ret);
        default: return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clSetMemObjectDestructorCallback(cl_mem m, void (CL_API_CALL *pfn)(cl_mem, void *), void *ud) {
    if (!m || m->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    if (!pfn) return CL_INVALID_VALUE;
    a740_dtor_cb_t *cb = (a740_dtor_cb_t *)malloc(sizeof(*cb));
    if (!cb) return CL_OUT_OF_HOST_MEMORY;
    cb->pfn = (void (CL_API_CALL *)(void *, void *))(void *)pfn;
    cb->user_data = ud;
    a740_mutex_lock(&m->lock);
    cb->next = m->dtors;
    m->dtors = cb;
    a740_mutex_unlock(&m->lock);
    return CL_SUCCESS;
}

void *CL_API_CALL a740_clSVMAlloc(cl_context context, cl_svm_mem_flags flags, size_t size, cl_uint alignment) {
    /* CPU allocations have no SMMU mapping in this backend. */
    (void)context; (void)flags; (void)size; (void)alignment;
    return NULL;
}

void CL_API_CALL a740_clSVMFree(cl_context context, void *svm_pointer) {
    (void)context; (void)svm_pointer;
}

/* =========================================================================
 * Sampler API
 * ========================================================================= */

cl_sampler CL_API_CALL a740_clCreateSampler(cl_context context, cl_bool normalized_coords,
                                            cl_addressing_mode addressing_mode, cl_filter_mode filter_mode,
                                            cl_int *errcode_ret) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) {
        if (errcode_ret) *errcode_ret = CL_INVALID_CONTEXT;
        return NULL;
    }
    cl_sampler s = (cl_sampler)calloc(1, sizeof(*s));
    if (!s) {
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    s->dispatch = &g_a740_icd_dispatch;
    s->magic = A740_CL_MAGIC_SAMPLER;
    atomic_init(&s->refcnt, 1);
    s->context = context;
    atomic_fetch_add(&context->refcnt, 1);
    s->normalized_coords = normalized_coords;
    s->addressing_mode = addressing_mode;
    s->filter_mode = filter_mode;
    if (errcode_ret) *errcode_ret = CL_SUCCESS;
    return s;
}

cl_sampler CL_API_CALL a740_clCreateSamplerWithProperties(cl_context context, const cl_sampler_properties *props, cl_int *err) {
    cl_bool norm = CL_TRUE;
    cl_addressing_mode addr = CL_ADDRESS_CLAMP;
    cl_filter_mode filt = CL_FILTER_NEAREST;
    if (props) {
        for (size_t i = 0; props[i] != 0; i += 2) {
            if (props[i] == CL_SAMPLER_NORMALIZED_COORDS) norm = (cl_bool)props[i + 1];
            else if (props[i] == CL_SAMPLER_ADDRESSING_MODE) addr = (cl_addressing_mode)props[i + 1];
            else if (props[i] == CL_SAMPLER_FILTER_MODE) filt = (cl_filter_mode)props[i + 1];
        }
    }
    return a740_clCreateSampler(context, norm, addr, filt, err);
}

cl_int CL_API_CALL a740_clRetainSampler(cl_sampler s) {
    if (!s || s->magic != A740_CL_MAGIC_SAMPLER) return CL_INVALID_SAMPLER;
    atomic_fetch_add(&s->refcnt, 1);
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clReleaseSampler(cl_sampler s) {
    if (!s || s->magic != A740_CL_MAGIC_SAMPLER) return CL_INVALID_SAMPLER;
    if (atomic_fetch_sub(&s->refcnt, 1) == 1) {
        a740_clReleaseContext(s->context);
        s->magic = 0;
        free(s);
    }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clGetSamplerInfo(cl_sampler s, cl_sampler_info param, size_t sz, void *val, size_t *ret) {
    if (!s || s->magic != A740_CL_MAGIC_SAMPLER) return CL_INVALID_SAMPLER;
    switch (param) {
        case CL_SAMPLER_REFERENCE_COUNT:   return ret_u32((cl_uint)atomic_load(&s->refcnt), sz, val, ret);
        case CL_SAMPLER_CONTEXT:           return ret_ptr(s->context, sz, val, ret);
        case CL_SAMPLER_NORMALIZED_COORDS: return ret_u32(s->normalized_coords, sz, val, ret);
        case CL_SAMPLER_ADDRESSING_MODE:   return ret_u32(s->addressing_mode, sz, val, ret);
        case CL_SAMPLER_FILTER_MODE:       return ret_u32(s->filter_mode, sz, val, ret);
        default: return CL_INVALID_VALUE;
    }
}

/* =========================================================================
 * Program & Compiler API
 * ========================================================================= */

static void program_free_kernel_bos(cl_program p) {
    if (!p->kernel_bos) return;
    for (uint32_t i = 0; i < p->num_kernel_bos; i++) {
        a740_kmd_bo_free(p->device->kmd, &p->kernel_bos[i]);
    }
    free(p->kernel_bos);
    p->kernel_bos = NULL;
    p->num_kernel_bos = 0;
}

static int program_upload_kernels(cl_program p) {
    program_free_kernel_bos(p);
    if (atomic_load(&p->device->lost)) return -1;
    if (p->compiled.num_kernels == 0) return 0;
    p->kernel_bos = (a740_kmd_bo_t *)calloc(p->compiled.num_kernels, sizeof(a740_kmd_bo_t));
    if (!p->kernel_bos) return -1;
    p->num_kernel_bos = p->compiled.num_kernels;
    for (uint32_t i = 0; i < p->compiled.num_kernels; i++) {
        size_t bytes = (size_t)p->compiled.kernels[i].isa_word_count * sizeof(uint64_t);
        if (bytes < 128u) bytes = 128u;
        if (a740_kmd_bo_alloc(p->device->kmd, bytes, A740_MSM_BO_CACHED_COHERENT, &p->kernel_bos[i]) != 0) {
            program_free_kernel_bos(p);
            return -1;
        }
        if (!p->kernel_bos[i].cpu_ptr || !p->kernel_bos[i].gpu_va ||
            a740_kmd_bo_cpu_prep(p->device->kmd, &p->kernel_bos[i], A740_MSM_PREP_WRITE, 5000ULL)) {
            program_free_kernel_bos(p);
            return -1;
        }
        memcpy(p->kernel_bos[i].cpu_ptr, p->compiled.kernels[i].isa_words,
               (size_t)p->compiled.kernels[i].isa_word_count * sizeof(uint64_t));
        if (a740_kmd_bo_cpu_fini(p->device->kmd, &p->kernel_bos[i])) {
            program_free_kernel_bos(p);
            return -1;
        }
    }
    return 0;
}

cl_program CL_API_CALL a740_clCreateProgramWithSource(cl_context context, cl_uint count, const char **strings,
                                                      const size_t *lengths, cl_int *errcode_ret) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) {
        if (errcode_ret) *errcode_ret = CL_INVALID_CONTEXT;
        return NULL;
    }
    if (count == 0 || !strings) {
        if (errcode_ret) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
    size_t total = 0;
    for (cl_uint i = 0; i < count; i++) {
        if (!strings[i]) {
            if (errcode_ret) *errcode_ret = CL_INVALID_VALUE;
            return NULL;
        }
        total += (lengths && lengths[i] > 0) ? lengths[i] : strlen(strings[i]);
    }
    char *buf = (char *)malloc(total + 1u);
    if (!buf) {
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    size_t pos = 0;
    for (cl_uint i = 0; i < count; i++) {
        size_t l = (lengths && lengths[i] > 0) ? lengths[i] : strlen(strings[i]);
        memcpy(buf + pos, strings[i], l);
        pos += l;
    }
    buf[total] = '\0';

    cl_program p = (cl_program)calloc(1, sizeof(*p));
    if (!p) {
        free(buf);
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    p->dispatch = &g_a740_icd_dispatch;
    p->magic = A740_CL_MAGIC_PROGRAM;
    atomic_init(&p->refcnt, 1);
    p->context = context;
    atomic_fetch_add(&context->refcnt, 1);
    p->device = context->device;
    p->source = buf;
    p->source_len = total;
    p->build_status = CL_BUILD_NONE;
    p->binary_type = CL_PROGRAM_BINARY_TYPE_NONE;
    a740_mutex_init(&p->lock);
    if (errcode_ret) *errcode_ret = CL_SUCCESS;
    return p;
}

cl_program CL_API_CALL a740_clCreateProgramWithIL(cl_context context, const void *il, size_t length, cl_int *errcode_ret) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) {
        if (errcode_ret) *errcode_ret = CL_INVALID_CONTEXT;
        return NULL;
    }
    if (!il || length == 0) {
        if (errcode_ret) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
    cl_program p = (cl_program)calloc(1, sizeof(*p));
    if (!p) {
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    p->il = (uint8_t *)malloc(length);
    if (!p->il) {
        free(p);
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    memcpy(p->il, il, length);
    p->il_len = length;
    p->dispatch = &g_a740_icd_dispatch;
    p->magic = A740_CL_MAGIC_PROGRAM;
    atomic_init(&p->refcnt, 1);
    p->context = context;
    atomic_fetch_add(&context->refcnt, 1);
    p->device = context->device;
    p->build_status = CL_BUILD_NONE;
    p->binary_type = CL_PROGRAM_BINARY_TYPE_NONE;
    a740_mutex_init(&p->lock);
    if (errcode_ret) *errcode_ret = CL_SUCCESS;
    return p;
}

cl_int CL_API_CALL a740_clReleaseProgram(cl_program p);

cl_program CL_API_CALL a740_clCreateProgramWithBinary(cl_context context, cl_uint num_devices, const cl_device_id *device_list,
                                                      const size_t *lengths, const unsigned char **binaries,
                                                      cl_int *binary_status, cl_int *errcode_ret) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) {
        if (errcode_ret) *errcode_ret = CL_INVALID_CONTEXT;
        return NULL;
    }
    if (num_devices == 0 || !device_list || !lengths || !binaries || !binaries[0] || lengths[0] == 0) {
        if (errcode_ret) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
    cl_program p = (cl_program)calloc(1, sizeof(*p));
    if (!p) {
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    if (a740_cl_deserialize_program(binaries[0], lengths[0], &p->compiled) != 0) {
        free(p);
        if (binary_status) binary_status[0] = CL_INVALID_BINARY;
        if (errcode_ret) *errcode_ret = CL_INVALID_BINARY;
        return NULL;
    }
    p->dispatch = &g_a740_icd_dispatch;
    p->magic = A740_CL_MAGIC_PROGRAM;
    atomic_init(&p->refcnt, 1);
    p->context = context;
    atomic_fetch_add(&context->refcnt, 1);
    p->device = context->device;
    p->build_status = CL_BUILD_SUCCESS;
    p->binary_type = CL_PROGRAM_BINARY_TYPE_EXECUTABLE;
    a740_mutex_init(&p->lock);
    if (binary_status) binary_status[0] = CL_SUCCESS;
    if (program_upload_kernels(p)) {
        a740_clReleaseProgram(p);
        if (errcode_ret) *errcode_ret = CL_OUT_OF_RESOURCES;
        return NULL;
    }
    if (errcode_ret) *errcode_ret = CL_SUCCESS;
    return p;
}

cl_int CL_API_CALL a740_clRetainProgram(cl_program p) {
    if (!p || p->magic != A740_CL_MAGIC_PROGRAM) return CL_INVALID_PROGRAM;
    atomic_fetch_add(&p->refcnt, 1);
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clReleaseProgram(cl_program p) {
    if (!p || p->magic != A740_CL_MAGIC_PROGRAM) return CL_INVALID_PROGRAM;
    if (atomic_fetch_sub(&p->refcnt, 1) == 1) {
        program_free_kernel_bos(p);
        a740_cl_compiled_program_free(&p->compiled);
        free(p->source);
        free(p->il);
        free(p->build_options);
        a740_mutex_destroy(&p->lock);
        a740_clReleaseContext(p->context);
        p->magic = 0;
        free(p);
    }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clBuildProgram(cl_program p, cl_uint num_devices, const cl_device_id *device_list,
                                       const char *options,
                                       void (CL_API_CALL *pfn_notify)(cl_program, void *), void *user_data) {
    (void)num_devices; (void)device_list;
    if (!p || p->magic != A740_CL_MAGIC_PROGRAM) return CL_INVALID_PROGRAM;

    a740_mutex_lock(&p->lock);
    free(p->build_options);
    p->build_options = options ? strdup(options) : strdup("");

    cl_int rc = CL_SUCCESS;
    if (atomic_load(&p->device->lost)) {
        p->build_status = CL_BUILD_ERROR;
        rc = CL_OUT_OF_RESOURCES;
    } else if (p->source) {
        a740_cl_compiled_program_free(&p->compiled);
        if (a740_cl_compile_source(p->source, options, &p->compiled) != 0) {
            p->build_status = CL_BUILD_ERROR;
            rc = CL_BUILD_PROGRAM_FAILURE;
        } else if (program_upload_kernels(p) != 0) {
            p->build_status = CL_BUILD_ERROR;
            rc = CL_OUT_OF_RESOURCES;
        } else {
            p->build_status = CL_BUILD_SUCCESS;
            p->binary_type = CL_PROGRAM_BINARY_TYPE_EXECUTABLE;
        }
    } else if (p->il) {
        a740_cl_compiled_program_free(&p->compiled);
        if (a740_cl_compile_spirv(p->il, p->il_len, options, &p->compiled) != 0) {
            p->build_status = CL_BUILD_ERROR;
            rc = CL_BUILD_PROGRAM_FAILURE;
        } else if (program_upload_kernels(p) != 0) {
            p->build_status = CL_BUILD_ERROR;
            rc = CL_OUT_OF_RESOURCES;
        } else {
            p->build_status = CL_BUILD_SUCCESS;
            p->binary_type = CL_PROGRAM_BINARY_TYPE_EXECUTABLE;
        }
    } else if (p->binary_type == CL_PROGRAM_BINARY_TYPE_EXECUTABLE) {
        p->build_status = CL_BUILD_SUCCESS;
    } else {
        p->build_status = CL_BUILD_ERROR;
        rc = CL_INVALID_PROGRAM;
    }
    if (rc != CL_SUCCESS) trace_cl_event("build", rc, 0, atomic_load(&p->device->lost)
                                        ? "lost device, release stale contexts" : p->compiled.build_log);
    else if (p->compiled.num_kernels) trace_cl_event("built", rc, 0, p->compiled.kernels[0].name);
    a740_mutex_unlock(&p->lock);

    if (pfn_notify) pfn_notify(p, user_data);
    return rc;
}

cl_int CL_API_CALL a740_clCompileProgram(cl_program p, cl_uint num_devices, const cl_device_id *device_list,
                                         const char *options, cl_uint num_input_headers, const cl_program *input_headers,
                                         const char **header_include_names,
                                         void (CL_API_CALL *pfn_notify)(cl_program, void *), void *user_data) {
    (void)num_input_headers; (void)input_headers; (void)header_include_names;
    cl_int rc = a740_clBuildProgram(p, num_devices, device_list, options, pfn_notify, user_data);
    if (rc == CL_SUCCESS) p->binary_type = CL_PROGRAM_BINARY_TYPE_COMPILED_OBJECT;
    return rc == CL_BUILD_PROGRAM_FAILURE ? CL_COMPILE_PROGRAM_FAILURE : rc;
}

cl_program CL_API_CALL a740_clLinkProgram(cl_context context, cl_uint num_devices, const cl_device_id *device_list,
                                          const char *options, cl_uint num_input_programs, const cl_program *input_programs,
                                          void (CL_API_CALL *pfn_notify)(cl_program, void *), void *user_data, cl_int *errcode_ret) {
    (void)num_devices; (void)device_list; (void)options;
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) {
        if (errcode_ret) *errcode_ret = CL_INVALID_CONTEXT;
        return NULL;
    }
    if (num_input_programs == 0 || !input_programs || !input_programs[0]) {
        if (errcode_ret) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
    uint8_t *bin = NULL;
    size_t bin_sz = 0;
    if (a740_cl_serialize_program(&input_programs[0]->compiled, &bin, &bin_sz) != 0) {
        if (errcode_ret) *errcode_ret = CL_LINK_PROGRAM_FAILURE;
        return NULL;
    }
    const unsigned char *bins[1] = { bin };
    cl_program out = a740_clCreateProgramWithBinary(context, 1, &context->device, &bin_sz, bins, NULL, errcode_ret);
    free(bin);
    if (out && pfn_notify) pfn_notify(out, user_data);
    return out;
}

cl_int CL_API_CALL a740_clGetProgramInfo(cl_program p, cl_program_info param, size_t sz, void *val, size_t *ret) {
    if (!p || p->magic != A740_CL_MAGIC_PROGRAM) return CL_INVALID_PROGRAM;
    switch (param) {
        case CL_PROGRAM_REFERENCE_COUNT: return ret_u32((cl_uint)atomic_load(&p->refcnt), sz, val, ret);
        case CL_PROGRAM_CONTEXT:         return ret_ptr(p->context, sz, val, ret);
        case CL_PROGRAM_NUM_DEVICES:     return ret_u32(1u, sz, val, ret);
        case CL_PROGRAM_DEVICES:         return ret_ptr(p->device, sz, val, ret);
        case CL_PROGRAM_SOURCE:          return ret_str(p->source ? p->source : "", sz, val, ret);
        case CL_PROGRAM_IL:              return ret_info(p->il, p->il_len, sz, val, ret);
        case CL_PROGRAM_NUM_KERNELS:     return ret_sz(p->compiled.num_kernels, sz, val, ret);
        case CL_PROGRAM_KERNEL_NAMES: {
            char names[4096];
            names[0] = '\0';
            size_t pos = 0;
            for (uint32_t i = 0; i < p->compiled.num_kernels; i++) {
                int n = snprintf(names + pos, sizeof(names) - pos, "%s%s", i ? ";" : "", p->compiled.kernels[i].name);
                if (n > 0 && pos + (size_t)n < sizeof(names)) pos += (size_t)n;
            }
            return ret_str(names, sz, val, ret);
        }
        case CL_PROGRAM_BINARY_SIZES: {
            uint8_t *bin = NULL; size_t bsz = 0;
            if (p->build_status == CL_BUILD_SUCCESS && a740_cl_serialize_program(&p->compiled, &bin, &bsz) == 0) {
                free(bin);
            }
            return ret_sz(bsz, sz, val, ret);
        }
        case CL_PROGRAM_BINARIES: {
            if (ret) *ret = sizeof(unsigned char *);
            if (val && sz >= sizeof(unsigned char *)) {
                unsigned char **ptrs = (unsigned char **)val;
                if (ptrs[0]) {
                    uint8_t *bin = NULL; size_t bsz = 0;
                    if (a740_cl_serialize_program(&p->compiled, &bin, &bsz) == 0) {
                        memcpy(ptrs[0], bin, bsz);
                        free(bin);
                    }
                }
            }
            return CL_SUCCESS;
        }
        default: return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clGetProgramBuildInfo(cl_program p, cl_device_id dev, cl_program_build_info param,
                                              size_t sz, void *val, size_t *ret) {
    if (!p || p->magic != A740_CL_MAGIC_PROGRAM) return CL_INVALID_PROGRAM;
    if (!dev || dev != p->device) return CL_INVALID_DEVICE;
    switch (param) {
        case CL_PROGRAM_BUILD_STATUS:  return ret_info(&p->build_status, sizeof(p->build_status), sz, val, ret);
        case CL_PROGRAM_BUILD_OPTIONS: return ret_str(p->build_options ? p->build_options : "", sz, val, ret);
        case CL_PROGRAM_BUILD_LOG:     return ret_str(p->compiled.build_log ? p->compiled.build_log : "", sz, val, ret);
        case CL_PROGRAM_BINARY_TYPE:   return ret_u32(p->binary_type, sz, val, ret);
        default: return CL_INVALID_VALUE;
    }
}

/* =========================================================================
 * Kernel API
 * ========================================================================= */

cl_kernel CL_API_CALL a740_clCreateKernel(cl_program p, const char *kernel_name, cl_int *errcode_ret) {
    if (!p || p->magic != A740_CL_MAGIC_PROGRAM) {
        if (errcode_ret) *errcode_ret = CL_INVALID_PROGRAM;
        return NULL;
    }
    if (p->build_status != CL_BUILD_SUCCESS) {
        if (errcode_ret) *errcode_ret = CL_INVALID_PROGRAM_EXECUTABLE;
        return NULL;
    }
    if (!kernel_name) {
        if (errcode_ret) *errcode_ret = CL_INVALID_VALUE;
        return NULL;
    }
    uint32_t found = UINT32_MAX;
    for (uint32_t i = 0; i < p->compiled.num_kernels; i++) {
        if (strcmp(p->compiled.kernels[i].name, kernel_name) == 0) {
            found = i;
            break;
        }
    }
    if (found == UINT32_MAX) {
        trace_cl_event("kernel", CL_INVALID_KERNEL_NAME, 0, kernel_name);
        if (errcode_ret) *errcode_ret = CL_INVALID_KERNEL_NAME;
        return NULL;
    }
    cl_kernel k = (cl_kernel)calloc(1, sizeof(*k));
    if (!k) {
        if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY;
        return NULL;
    }
    k->dispatch = &g_a740_icd_dispatch;
    k->magic = A740_CL_MAGIC_KERNEL;
    atomic_init(&k->traced_group, false);
    atomic_init(&k->refcnt, 1);
    k->program = p;
    atomic_fetch_add(&p->refcnt, 1);
    k->kernel_index = found;
    a740_mutex_init(&k->lock);
    if (errcode_ret) *errcode_ret = CL_SUCCESS;
    return k;
}

cl_int CL_API_CALL a740_clCreateKernelsInProgram(cl_program p, cl_uint num_kernels, cl_kernel *kernels, cl_uint *num_kernels_ret) {
    if (!p || p->magic != A740_CL_MAGIC_PROGRAM) return CL_INVALID_PROGRAM;
    if (p->build_status != CL_BUILD_SUCCESS) return CL_INVALID_PROGRAM_EXECUTABLE;
    if (num_kernels_ret) *num_kernels_ret = p->compiled.num_kernels;
    if (kernels) {
        if (num_kernels < p->compiled.num_kernels) return CL_INVALID_VALUE;
        for (uint32_t i = 0; i < p->compiled.num_kernels; i++) {
            cl_int err = CL_SUCCESS;
            kernels[i] = a740_clCreateKernel(p, p->compiled.kernels[i].name, &err);
            if (!kernels[i]) return err;
        }
    }
    return CL_SUCCESS;
}

cl_kernel CL_API_CALL a740_clCloneKernel(cl_kernel src, cl_int *err) {
    if (!src || src->magic != A740_CL_MAGIC_KERNEL) {
        if (err) *err = CL_INVALID_KERNEL;
        return NULL;
    }
    const char *name = src->program->compiled.kernels[src->kernel_index].name;
    cl_kernel dst = a740_clCreateKernel(src->program, name, err);
    if (!dst) return NULL;
    a740_mutex_lock(&src->lock);
    memcpy(dst->arg_vals, src->arg_vals, sizeof(dst->arg_vals));
    a740_mutex_unlock(&src->lock);
    return dst;
}

cl_int CL_API_CALL a740_clRetainKernel(cl_kernel k) {
    if (!k || k->magic != A740_CL_MAGIC_KERNEL) return CL_INVALID_KERNEL;
    atomic_fetch_add(&k->refcnt, 1);
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clReleaseKernel(cl_kernel k) {
    if (!k || k->magic != A740_CL_MAGIC_KERNEL) return CL_INVALID_KERNEL;
    if (atomic_fetch_sub(&k->refcnt, 1) == 1) {
        a740_mutex_destroy(&k->lock);
        a740_clReleaseProgram(k->program);
        k->magic = 0;
        free(k);
    }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clSetKernelArg(cl_kernel k, cl_uint arg_index, size_t arg_size, const void *arg_value) {
    if (!k || k->magic != A740_CL_MAGIC_KERNEL) return CL_INVALID_KERNEL;
    const a740_cl_compiled_kernel_t *ck = &k->program->compiled.kernels[k->kernel_index];
    if (arg_index >= ck->num_args) return CL_INVALID_ARG_INDEX;

    const a740_cl_arg_meta_t *am = &ck->args[arg_index];
    /* Commit only validated arguments. A rejected update must not erase a
     * previous binding or leave a partially initialized GPU address. */
    a740_kernel_arg_val_t arg = {0};
    if (am->kind == A740_ARG_LOCAL_PTR) {
        if (arg_value) return CL_INVALID_ARG_VALUE;
        if (!arg_size) return CL_INVALID_ARG_SIZE;
        arg.local_size = arg_size;
    } else if (am->kind == A740_ARG_GLOBAL_PTR || am->kind == A740_ARG_CONSTANT_PTR || am->kind == A740_ARG_IMAGE) {
        if (arg_size != sizeof(cl_mem)) return CL_INVALID_ARG_SIZE;
        if (arg_value) memcpy(&arg.mem_obj, arg_value, sizeof(cl_mem));
        cl_mem mem = arg.mem_obj;
        /* OpenCL allows NULL global/constant buffer arguments. */
        if (!mem && am->kind == A740_ARG_IMAGE) return CL_INVALID_MEM_OBJECT;
        if (mem && (mem->magic != A740_CL_MAGIC_MEM || mem->context != k->program->context ||
                    (mem->type == CL_MEM_OBJECT_BUFFER) != (am->kind != A740_ARG_IMAGE)))
            return CL_INVALID_MEM_OBJECT;
    } else if (am->kind == A740_ARG_SAMPLER) {
        if (arg_size != sizeof(cl_sampler)) return CL_INVALID_ARG_SIZE;
        if (arg_value) memcpy(&arg.sampler, arg_value, sizeof(cl_sampler));
        if (!arg.sampler || arg.sampler->magic != A740_CL_MAGIC_SAMPLER ||
            arg.sampler->context != k->program->context) return CL_INVALID_SAMPLER;
    } else {
        if (!arg_value) return CL_INVALID_ARG_VALUE;
        if (!arg_size || arg_size != am->size_bytes || arg_size > sizeof(arg.scalar_bytes))
            return CL_INVALID_ARG_SIZE;
        memcpy(arg.scalar_bytes, arg_value, arg_size);
        arg.scalar_size = arg_size;
    }
    arg.is_set = true;
    a740_mutex_lock(&k->lock);
    k->arg_vals[arg_index] = arg;
    a740_mutex_unlock(&k->lock);
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clSetKernelArgSVMPointer(cl_kernel k, cl_uint arg_index, const void *arg_value) {
    (void)arg_value;
    if (!k || k->magic != A740_CL_MAGIC_KERNEL) return CL_INVALID_KERNEL;
    const a740_cl_compiled_kernel_t *ck = &k->program->compiled.kernels[k->kernel_index];
    if (arg_index >= ck->num_args) return CL_INVALID_ARG_INDEX;
    return CL_INVALID_OPERATION;
}

cl_int CL_API_CALL a740_clGetKernelInfo(cl_kernel k, cl_kernel_info param, size_t sz, void *val, size_t *ret) {
    if (!k || k->magic != A740_CL_MAGIC_KERNEL) return CL_INVALID_KERNEL;
    const a740_cl_compiled_kernel_t *ck = &k->program->compiled.kernels[k->kernel_index];
    switch (param) {
        case CL_KERNEL_FUNCTION_NAME:   return ret_str(ck->name, sz, val, ret);
        case CL_KERNEL_NUM_ARGS:        return ret_u32(ck->num_args, sz, val, ret);
        case CL_KERNEL_REFERENCE_COUNT: return ret_u32((cl_uint)atomic_load(&k->refcnt), sz, val, ret);
        case CL_KERNEL_CONTEXT:         return ret_ptr(k->program->context, sz, val, ret);
        case CL_KERNEL_PROGRAM:         return ret_ptr(k->program, sz, val, ret);
        case CL_KERNEL_ATTRIBUTES:      return ret_str("", sz, val, ret);
        default: return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clGetKernelArgInfo(cl_kernel k, cl_uint idx, cl_kernel_arg_info param, size_t sz, void *val, size_t *ret) {
    if (!k || k->magic != A740_CL_MAGIC_KERNEL) return CL_INVALID_KERNEL;
    const a740_cl_compiled_kernel_t *ck = &k->program->compiled.kernels[k->kernel_index];
    if (idx >= ck->num_args) return CL_INVALID_ARG_INDEX;
    const a740_cl_arg_meta_t *am = &ck->args[idx];
    switch (param) {
        case CL_KERNEL_ARG_ADDRESS_QUALIFIER: return ret_u32(am->addr_qual, sz, val, ret);
        case CL_KERNEL_ARG_ACCESS_QUALIFIER:  return ret_u32(am->access_qual, sz, val, ret);
        case CL_KERNEL_ARG_TYPE_NAME:         return ret_str(am->type_name, sz, val, ret);
        case CL_KERNEL_ARG_TYPE_QUALIFIER:    return ret_u64(am->type_qual, sz, val, ret);
        case CL_KERNEL_ARG_NAME:              return ret_str(am->name, sz, val, ret);
        default: return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clGetKernelWorkGroupInfo(cl_kernel k, cl_device_id dev, cl_kernel_work_group_info param,
                                                 size_t sz, void *val, size_t *ret) {
    (void)dev;
    if (!k || k->magic != A740_CL_MAGIC_KERNEL) return CL_INVALID_KERNEL;
    const a740_cl_compiled_kernel_t *ck = &k->program->compiled.kernels[k->kernel_index];
    switch (param) {
        case CL_KERNEL_WORK_GROUP_SIZE: return ret_sz(kernel_wg_limit(ck), sz, val, ret);
        case CL_KERNEL_COMPILE_WORK_GROUP_SIZE: {
            size_t r[3] = { ck->reqd_wg_size[0], ck->reqd_wg_size[1], ck->reqd_wg_size[2] };
            return ret_info(r, sizeof(r), sz, val, ret);
        }
        case CL_KERNEL_LOCAL_MEM_SIZE: return ret_u64(ck->static_local_bytes, sz, val, ret);
        case CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE: return ret_sz(64u, sz, val, ret);
        case CL_KERNEL_PRIVATE_MEM_SIZE: return ret_u64(0ULL, sz, val, ret);
        default: return CL_INVALID_VALUE;
    }
}

/* =========================================================================
 * Enqueue Operations (Buffer/Image Transfers, Map/Unmap, NDRangeKernel!)
 * ========================================================================= */

cl_int CL_API_CALL a740_clEnqueueReadBuffer(cl_command_queue q, cl_mem buffer, cl_bool blocking_read,
                                            size_t offset, size_t size, void *ptr,
                                            cl_uint n_wait, const cl_event *wait_list, cl_event *event) {
    (void)blocking_read;
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    if (!buffer || buffer->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    if (!ptr || !mem_range(buffer, offset, size)) return CL_INVALID_VALUE;
    cl_int wrc = wait_queue(q, n_wait, wait_list);
    if (wrc != CL_SUCCESS) return wrc;

    cl_mem root = mem_root(buffer);
    if (!mem_begin(root, A740_MSM_PREP_READ)) return CL_OUT_OF_RESOURCES;
    mem_transfer(root, buffer->offset + offset, (void *)ptr, size, false);
    if (!mem_end(root)) return CL_OUT_OF_RESOURCES;
    cl_event ev = event ? event_create(q->context, q, CL_COMMAND_READ_BUFFER, false) : NULL;
    if (ev) { event_complete(ev, CL_COMPLETE); *event = ev; }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clEnqueueWriteBuffer(cl_command_queue q, cl_mem buffer, cl_bool blocking_write,
                                             size_t offset, size_t size, const void *ptr,
                                             cl_uint n_wait, const cl_event *wait_list, cl_event *event) {
    (void)blocking_write;
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    if (!buffer || buffer->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    if (!ptr || !mem_range(buffer, offset, size)) return CL_INVALID_VALUE;
    cl_int wrc = wait_queue(q, n_wait, wait_list);
    if (wrc != CL_SUCCESS) return wrc;

    cl_mem root = mem_root(buffer);
    if (!mem_begin(root, A740_MSM_PREP_WRITE)) return CL_OUT_OF_RESOURCES;
    mem_transfer(root, buffer->offset + offset, (void *)ptr, size, true);
    if (!mem_end(root)) return CL_OUT_OF_RESOURCES;
    cl_event ev = event ? event_create(q->context, q, CL_COMMAND_WRITE_BUFFER, false) : NULL;
    if (ev) { event_complete(ev, CL_COMPLETE); *event = ev; }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clEnqueueCopyBuffer(cl_command_queue q, cl_mem src_buffer, cl_mem dst_buffer,
                                            size_t src_offset, size_t dst_offset, size_t size,
                                            cl_uint n_wait, const cl_event *wait_list, cl_event *event) {
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    if (!src_buffer || src_buffer->magic != A740_CL_MAGIC_MEM || !dst_buffer || dst_buffer->magic != A740_CL_MAGIC_MEM)
        return CL_INVALID_MEM_OBJECT;
    if (!mem_range(src_buffer, src_offset, size) || !mem_range(dst_buffer, dst_offset, size)) return CL_INVALID_VALUE;
    cl_int wrc = wait_queue(q, n_wait, wait_list);
    if (wrc != CL_SUCCESS) return wrc;
    cl_mem src = mem_root(src_buffer), dst = mem_root(dst_buffer);
    size_t so = src_buffer->offset + src_offset, d = dst_buffer->offset + dst_offset;
    if (src == dst && so < d + size && d < so + size) return CL_MEM_COPY_OVERLAP;
    if (!mem_begin(src, A740_MSM_PREP_READ | (src == dst ? A740_MSM_PREP_WRITE : 0u))) return CL_OUT_OF_RESOURCES;
    if (dst != src && !mem_begin(dst, A740_MSM_PREP_WRITE)) {
        mem_end(src);
        return CL_OUT_OF_RESOURCES;
    }
    while (size) {
        size_t n = size;
        const void *p = mem_span(src, so, &n);
        void *out = mem_span(dst, d, &n);
        memcpy(out, p, n);
        so += n; d += n; size -= n;
    }
    bool ok = dst == src || mem_end(dst);
    if (!mem_end(src) || !ok) return CL_OUT_OF_RESOURCES;
    cl_event ev = event ? event_create(q->context, q, CL_COMMAND_COPY_BUFFER, false) : NULL;
    if (ev) { event_complete(ev, CL_COMPLETE); *event = ev; }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clEnqueueFillBuffer(cl_command_queue q, cl_mem buffer, const void *pattern,
                                            size_t pattern_size, size_t offset, size_t size,
                                            cl_uint n_wait, const cl_event *wait_list, cl_event *event) {
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    if (!buffer || buffer->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    if (!pattern || !pattern_size || pattern_size > 128 || (pattern_size & (pattern_size - 1)) ||
        offset % pattern_size || size % pattern_size || !mem_range(buffer, offset, size)) return CL_INVALID_VALUE;
    cl_int wrc = wait_queue(q, n_wait, wait_list);
    if (wrc != CL_SUCCESS) return wrc;
    cl_mem root = mem_root(buffer);
    if (!mem_begin(root, A740_MSM_PREP_WRITE)) return CL_OUT_OF_RESOURCES;
    uint8_t tile[1024];
    for (size_t j = 0; j < sizeof(tile); j += pattern_size) memcpy(tile+j, pattern, pattern_size);
    for (size_t i = 0; i < size; i += sizeof(tile))
        mem_transfer(root, buffer->offset + offset + i, tile, size-i < sizeof(tile) ? size-i : sizeof(tile), true);
    if (!mem_end(root)) return CL_OUT_OF_RESOURCES;
    cl_event ev = event ? event_create(q->context, q, CL_COMMAND_FILL_BUFFER, false) : NULL;
    if (ev) { event_complete(ev, CL_COMPLETE); *event = ev; }
    return CL_SUCCESS;
}

void *CL_API_CALL a740_clEnqueueMapBuffer(cl_command_queue q, cl_mem buffer, cl_bool blocking_map,
                                          cl_map_flags map_flags, size_t offset, size_t size,
                                          cl_uint n_wait, const cl_event *wait_list, cl_event *event, cl_int *errcode_ret) {
    (void)blocking_map;
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) { if (errcode_ret) *errcode_ret = CL_INVALID_COMMAND_QUEUE; return NULL; }
    if (!buffer || buffer->magic != A740_CL_MAGIC_MEM) { if (errcode_ret) *errcode_ret = CL_INVALID_MEM_OBJECT; return NULL; }
    if (!mem_range(buffer, offset, size)) { if (errcode_ret) *errcode_ret = CL_INVALID_VALUE; return NULL; }
    cl_int wrc = wait_queue(q, n_wait, wait_list);
    if (wrc != CL_SUCCESS) { if (errcode_ret) *errcode_ret = wrc; return NULL; }
    cl_mem root = mem_root(buffer);
    struct a740_map *item = calloc(1, sizeof(*item));
    if (!item) { if (errcode_ret) *errcode_ret = CL_OUT_OF_HOST_MEMORY; return NULL; }
    item->offset = buffer->offset + offset;
    item->size = size;
    item->write = (map_flags & (CL_MAP_WRITE | CL_MAP_WRITE_INVALIDATE_REGION)) != 0;
    size_t n = size;
    item->ptr = mem_span(root, item->offset, &n);
    item->staged = n < size || root->host_ptr != NULL;
    item->owns_ptr = item->staged && !root->host_ptr;
    if (root->host_ptr) item->ptr = (uint8_t *)root->host_ptr + item->offset;
    else if (item->owns_ptr) item->ptr = malloc(size);
    uint32_t op = (item->write ? A740_MSM_PREP_WRITE : 0u) |
                  ((map_flags & CL_MAP_WRITE_INVALIDATE_REGION) ? 0u : A740_MSM_PREP_READ);
    if (!item->ptr || !mem_begin(root, op)) {
        if (item->owns_ptr) free(item->ptr);
        free(item);
        if (errcode_ret) *errcode_ret = CL_MAP_FAILURE;
        return NULL;
    }
    if (item->staged && (op & A740_MSM_PREP_READ)) mem_transfer(root, item->offset, item->ptr, size, false);
    void *mapped = item->ptr;
    a740_mutex_lock(&buffer->lock);
    item->next = buffer->maps;
    buffer->maps = item;
    buffer->map_count++;
    a740_mutex_unlock(&buffer->lock);
    cl_event ev = event ? event_create(q->context, q, CL_COMMAND_MAP_BUFFER, false) : NULL;
    if (ev) { event_complete(ev, CL_COMPLETE); *event = ev; }
    if (errcode_ret) *errcode_ret = CL_SUCCESS;
    return mapped;
}

cl_int CL_API_CALL a740_clEnqueueUnmapMemObject(cl_command_queue q, cl_mem memobj, void *mapped_ptr,
                                                cl_uint n_wait, const cl_event *wait_list, cl_event *event) {
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    if (!memobj || memobj->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    cl_int wrc = wait_queue(q, n_wait, wait_list);
    if (wrc != CL_SUCCESS) return wrc;

    a740_mutex_lock(&memobj->lock);
    struct a740_map **link = &memobj->maps;
    while (*link && (*link)->ptr != mapped_ptr) link = &(*link)->next;
    struct a740_map *item = *link;
    if (item) {
        *link = item->next;
        memobj->map_count--;
    }
    a740_mutex_unlock(&memobj->lock);
    if (!item) return CL_INVALID_VALUE;
    cl_mem root = mem_root(memobj);
    if (item->staged) {
        if (item->write) mem_transfer(root, item->offset, item->ptr, item->size, true);
        if (item->owns_ptr) free(item->ptr);
    }
    free(item);
    if (!mem_end(root)) return CL_OUT_OF_RESOURCES;
    cl_event ev = event ? event_create(q->context, q, CL_COMMAND_UNMAP_MEM_OBJECT, false) : NULL;
    if (ev) { event_complete(ev, CL_COMPLETE); *event = ev; }
    return CL_SUCCESS;
}

static uint32_t cl_image_fmt_to_a740_fmt6(const cl_image_format *fmt) {
    if (!fmt) return A740_FMT6_8_8_8_8_UNORM;
    cl_channel_order ord = fmt->image_channel_order;
    cl_channel_type dt = fmt->image_channel_data_type;
    if (ord == CL_R || ord == CL_A || ord == CL_INTENSITY || ord == CL_LUMINANCE) {
        if (dt == CL_FLOAT) return A740_FMT6_32_FLOAT;
        if (dt == CL_UNSIGNED_INT32) return A740_FMT6_32_UINT;
        if (dt == CL_SIGNED_INT32) return A740_FMT6_32_SINT;
        if (dt == CL_HALF_FLOAT) return A740_FMT6_16_FLOAT;
        return A740_FMT6_8_UNORM;
    }
    if (ord == CL_RG) {
        if (dt == CL_FLOAT) return A740_FMT6_32_32_FLOAT;
        if (dt == CL_HALF_FLOAT) return A740_FMT6_16_16_FLOAT;
        return A740_FMT6_8_8_UNORM;
    }
    /* CL_RGBA / CL_BGRA / CL_ARGB */
    if (dt == CL_FLOAT) return A740_FMT6_32_32_32_32_FLOAT;
    if (dt == CL_UNSIGNED_INT32) return A740_FMT6_32_32_32_32_UINT;
    if (dt == CL_SIGNED_INT32) return A740_FMT6_32_32_32_32_SINT;
    if (dt == CL_HALF_FLOAT) return A740_FMT6_16_16_16_16_FLOAT;
    if (dt == CL_UNSIGNED_INT8) return A740_FMT6_8_8_8_8_UINT;
    if (dt == CL_SIGNED_INT8) return A740_FMT6_8_8_8_8_SINT;
    return A740_FMT6_8_8_8_8_UNORM;
}

cl_int CL_API_CALL a740_clReleaseEvent(cl_event ev);

/* Native Adreno 740 PM4 Compute Dispatch (Zero Vulkan!) */
cl_int CL_API_CALL a740_clEnqueueNDRangeKernel(cl_command_queue q, cl_kernel k, cl_uint work_dim,
                                               const size_t *global_work_offset,
                                               const size_t *global_work_size,
                                               const size_t *local_work_size,
                                               cl_uint n_wait, const cl_event *wait_list, cl_event *event) {
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    if (!k || k->magic != A740_CL_MAGIC_KERNEL) return CL_INVALID_KERNEL;
    if (work_dim < 1u || work_dim > 3u || !global_work_size) return CL_INVALID_WORK_DIMENSION;
    cl_int wrc = wait_queue(q, n_wait, wait_list);
    if (wrc != CL_SUCCESS) return wrc;

    if (k->program->context != q->context) return CL_INVALID_CONTEXT;
    if (k->kernel_index >= k->program->num_kernel_bos || k->kernel_index >= k->program->compiled.num_kernels)
        return CL_INVALID_PROGRAM_EXECUTABLE;
    const a740_cl_compiled_kernel_t *ck = &k->program->compiled.kernels[k->kernel_index];
    if (ck->static_local_bytes > 32768u || ck->num_tex > 16u || ck->num_samp > 16u || ck->num_uav > 16u)
        return CL_OUT_OF_RESOURCES;

    uint32_t limit = kernel_wg_limit(ck);
    if (!limit) return CL_OUT_OF_RESOURCES;
    uint32_t gsz[3] = { 1u, 1u, 1u };
    uint32_t lsz[3] = { 1u, 1u, 1u };
    uint32_t goff[3] = { 0u, 0u, 0u };
    for (cl_uint d = 0; d < work_dim; d++) {
        if (!global_work_size[d] || global_work_size[d] > UINT32_MAX) return CL_INVALID_GLOBAL_WORK_SIZE;
        gsz[d] = (uint32_t)global_work_size[d];
        if (global_work_offset) {
            if (global_work_offset[d] > UINT32_MAX - gsz[d]) return CL_INVALID_GLOBAL_OFFSET;
            goff[d] = (uint32_t)global_work_offset[d];
        }
        if (local_work_size) {
            if (local_work_size[d] > UINT32_MAX) return CL_INVALID_WORK_ITEM_SIZE;
            if (!local_work_size[d]) return CL_INVALID_WORK_GROUP_SIZE;
            lsz[d] = (uint32_t)local_work_size[d];
        } else if (ck->reqd_wg_size[d] > 0) {
            lsz[d] = ck->reqd_wg_size[d];
        } else {
            uint32_t lim = (d == 0) ? 64u : 1u;
            uint32_t best = 1u;
            for (uint32_t t = lim; t >= 1u; t--) {
                if ((gsz[d] % t) == 0) { best = t; break; }
            }
            lsz[d] = best;
        }
    }
    cl_int group_error = CL_SUCCESS;
    uint32_t items = 1;
    for (unsigned d = 0; d < 3; ++d) {
        if (lsz[d] > (d == 2 ? 64u : A740_DEVICE_WG_MAX)) {
            group_error = CL_INVALID_WORK_ITEM_SIZE;
            break;
        }
        items *= lsz[d];
        if (gsz[d] % lsz[d] || (ck->reqd_wg_size[d] && ck->reqd_wg_size[d] != lsz[d]))
            return CL_INVALID_WORK_GROUP_SIZE;
    }
    if (items > limit && group_error == CL_SUCCESS) group_error = CL_INVALID_WORK_GROUP_SIZE;
    if (group_error != CL_SUCCESS) {
        char detail[256];
        snprintf(detail, sizeof(detail), "%.127s local=%u,%u,%u limit=%u regs=%u barrier=%u",
                 ck->name, lsz[0], lsz[1], lsz[2], limit, ck->full_regs, (unsigned)ck->uses_barrier);
        trace_cl_event("group-rejected", group_error, 0, detail);
        return group_error;
    }

    uint32_t ngroups[3] = { gsz[0] / lsz[0], gsz[1] / lsz[1], gsz[2] / lsz[2] };

    uint32_t const_dwords[256];
    memset(const_dwords, 0, sizeof(const_dwords));
    const_dwords[A740_C_LOCAL_SIZE_X]  = lsz[0];
    const_dwords[A740_C_LOCAL_SIZE_Y]  = lsz[1];
    const_dwords[A740_C_LOCAL_SIZE_Z]  = lsz[2];
    const_dwords[A740_C_WORK_DIM]      = work_dim;
    const_dwords[A740_C_GLOBAL_OFF_X]  = goff[0];
    const_dwords[A740_C_GLOBAL_OFF_Y]  = goff[1];
    const_dwords[A740_C_GLOBAL_OFF_Z]  = goff[2];
    const_dwords[A740_C_GLOBAL_SIZE_X] = gsz[0];
    const_dwords[A740_C_GLOBAL_SIZE_Y] = gsz[1];
    const_dwords[A740_C_GLOBAL_SIZE_Z] = gsz[2];
    const_dwords[A740_C_NUM_GROUPS_X]  = ngroups[0];
    const_dwords[A740_C_NUM_GROUPS_Y]  = ngroups[1];
    const_dwords[A740_C_NUM_GROUPS_Z]  = ngroups[2];

    a740_kmd_bo_ref_t bo_refs[2u * A740_CL_MAX_ARGS + 4u];
    uint32_t nr_refs = 0;

    const a740_kmd_bo_t *shader_bo = &k->program->kernel_bos[k->kernel_index];
    if (!shader_bo->gpu_va || !shader_bo->handle) return CL_INVALID_PROGRAM_EXECUTABLE;
    bo_refs[nr_refs].handle = shader_bo->handle;
    bo_refs[nr_refs].gpu_va = shader_bo->gpu_va;
    bo_refs[nr_refs].flags = A740_MSM_SUBMIT_BO_READ;
    nr_refs++;

    /* Optional hardware Texture / Sampler / UAV descriptor BO for OpenCL images */
    bool has_descs = (ck->num_tex > 0 || ck->num_samp > 0 || ck->num_uav > 0);
    a740_kmd_bo_t desc_bo;
    memset(&desc_bo, 0, sizeof(desc_bo));
    if (has_descs) {
        if (a740_kmd_bo_alloc(q->device->kmd, 4096u, A740_MSM_BO_CACHED_COHERENT, &desc_bo) != 0)
            return CL_OUT_OF_RESOURCES;
        if (!desc_bo.gpu_va || !desc_bo.cpu_ptr ||
            a740_kmd_bo_cpu_prep(q->device->kmd, &desc_bo, A740_MSM_PREP_WRITE, 5000ULL) != 0) {
            a740_kmd_bo_free(q->device->kmd, &desc_bo);
            return CL_OUT_OF_RESOURCES;
        }
        memset(desc_bo.cpu_ptr, 0, 4096u);
        for (uint32_t i = 0; i < ck->num_samp; ++i) {
            if (!ck->inline_samplers[i].filter) continue;
            uint32_t *slot = (uint32_t *)((uint8_t *)desc_bo.cpu_ptr + 2048u) + 4u * i;
            a740_pack_tex_sampler_desc(slot, ck->inline_samplers[i].normalized,
                                       ck->inline_samplers[i].address, ck->inline_samplers[i].filter);
        }
        bo_refs[nr_refs].handle = desc_bo.handle;
        bo_refs[nr_refs].gpu_va = desc_bo.gpu_va;
        bo_refs[nr_refs].flags = A740_MSM_SUBMIT_BO_READ;
        nr_refs++;
    }

    uint32_t max_const_scalar = A740_C_ARG_BASE_SCALAR;
    uint32_t total_local_bytes = ck->static_local_bytes;

    a740_mutex_lock(&k->lock);
    for (uint32_t i = 0; i < ck->num_args; i++) {
        const a740_cl_arg_meta_t *am = &ck->args[i];
        const a740_kernel_arg_val_t *av = &k->arg_vals[i];
        uint32_t cidx = am->const_scalar;
        cl_int arg_error = CL_SUCCESS;
        if (!av->is_set) arg_error = CL_INVALID_KERNEL_ARGS;
        else if (cidx < A740_C_ARG_BASE_SCALAR || cidx >= 256u || !am->const_dwords ||
                 am->const_dwords > 256u - cidx || av->scalar_size > am->const_dwords * 4u ||
                 (am->kind == A740_ARG_IMAGE && am->const_dwords != 4u) ||
                 ((am->kind == A740_ARG_GLOBAL_PTR || am->kind == A740_ARG_CONSTANT_PTR) && am->const_dwords != 2u))
            arg_error = CL_INVALID_PROGRAM_EXECUTABLE;
        else if (am->kind == A740_ARG_LOCAL_PTR && av->local_size > 32768u - ((total_local_bytes + 15u) & ~15u))
            arg_error = CL_OUT_OF_RESOURCES;
        else if (av->mem_obj && !mem_valid(av->mem_obj)) arg_error = CL_INVALID_MEM_OBJECT;
        if (arg_error != CL_SUCCESS) {
            trace_cl_event("argument", arg_error, 0, ck->name);
            a740_mutex_unlock(&k->lock);
            if (has_descs) { a740_kmd_bo_cpu_fini(q->device->kmd, &desc_bo); a740_kmd_bo_free(q->device->kmd, &desc_bo); }
            return arg_error;
        }
        if (am->kind == A740_ARG_LOCAL_PTR) {
            uint32_t aligned_off = (total_local_bytes + 15u) & ~15u;
            if (cidx < 256u) const_dwords[cidx] = aligned_off;
            total_local_bytes = aligned_off + (uint32_t)av->local_size;
        } else if (am->kind == A740_ARG_IMAGE) {
            if (av->mem_obj) {
                size_t roff = av->mem_obj->offset;
                cl_mem root = mem_root(av->mem_obj);
                a740_kmd_bo_t *mbo = &root->bo;
                uint64_t va = mbo->gpu_va + roff;
                bo_refs[nr_refs].handle = mbo->handle;
                bo_refs[nr_refs].gpu_va = mbo->gpu_va;
                bo_refs[nr_refs].flags = A740_MSM_SUBMIT_BO_READ | (am->is_image_write ? A740_MSM_SUBMIT_BO_WRITE : 0u);
                if (root->tail.handle) {
                    bo_refs[nr_refs+1] = (a740_kmd_bo_ref_t){root->tail.handle, root->tail.gpu_va, bo_refs[nr_refs].flags};
                    nr_refs++;
                }
                nr_refs++;
                uint32_t w = (uint32_t)(av->mem_obj->img_desc.image_width ? av->mem_obj->img_desc.image_width : 1u);
                uint32_t h = (uint32_t)(av->mem_obj->img_desc.image_height ? av->mem_obj->img_desc.image_height : 1u);
                uint32_t dp = (uint32_t)(av->mem_obj->img_desc.image_depth ? av->mem_obj->img_desc.image_depth : 1u);
                uint32_t rp = (uint32_t)(av->mem_obj->img_desc.image_row_pitch ? av->mem_obj->img_desc.image_row_pitch : (w * av->mem_obj->element_size));
                uint32_t sp = (uint32_t)(av->mem_obj->img_desc.image_slice_pitch ? av->mem_obj->img_desc.image_slice_pitch : (rp * h));
                if (cidx + 3u < 256u) {
                    const_dwords[cidx + 0u] = w;
                    const_dwords[cidx + 1u] = h;
                    const_dwords[cidx + 2u] = dp;
                    const_dwords[cidx + 3u] = rp;
                }
                if (has_descs && am->hw_slot < 16u) {
                    uint32_t *slot_ptr = am->is_image_write
                        ? ((uint32_t *)((uint8_t *)desc_bo.cpu_ptr + 1024u) + am->hw_slot * 16u)
                        : ((uint32_t *)desc_bo.cpu_ptr + am->hw_slot * 16u);
                    a740_pack_tex_memobj_desc(slot_ptr, va, cl_image_fmt_to_a740_fmt6(&av->mem_obj->img_format),
                                              w, h, dp, rp, sp, am->is_image_3d);
                }
            }
        } else if (am->kind == A740_ARG_SAMPLER) {
            if (has_descs && av->sampler && am->hw_slot < 16u) {
                uint32_t *slot_ptr = (uint32_t *)((uint8_t *)desc_bo.cpu_ptr + 2048u) + am->hw_slot * 4u;
                a740_pack_tex_sampler_desc(slot_ptr, av->sampler->normalized_coords != 0,
                                           av->sampler->addressing_mode, av->sampler->filter_mode);
            }
        } else if (am->kind == A740_ARG_GLOBAL_PTR || am->kind == A740_ARG_CONSTANT_PTR) {
            uint64_t va = 0;
            if (av->mem_obj) {
                size_t roff = av->mem_obj->offset;
                cl_mem root = mem_root(av->mem_obj);
                a740_kmd_bo_t *mbo = &root->bo;
                va = mbo->gpu_va + roff;
                bo_refs[nr_refs].handle = mbo->handle;
                bo_refs[nr_refs].gpu_va = mbo->gpu_va;
                bo_refs[nr_refs].flags = A740_MSM_SUBMIT_BO_READ | A740_MSM_SUBMIT_BO_WRITE;
                if (root->tail.handle) {
                    bo_refs[nr_refs+1] = (a740_kmd_bo_ref_t){root->tail.handle, root->tail.gpu_va, bo_refs[nr_refs].flags};
                    nr_refs++;
                }
                nr_refs++;
            }
            if (cidx + 1u < 256u) {
                const_dwords[cidx] = (uint32_t)(va & 0xFFFFFFFFULL);
                const_dwords[cidx + 1u] = (uint32_t)(va >> 32);
            }
        } else {
            uint32_t nbytes = (uint32_t)av->scalar_size;
            if (cidx * 4u + nbytes <= sizeof(const_dwords)) {
                memcpy(&const_dwords[cidx], av->scalar_bytes, nbytes);
            }
        }
        if (cidx + am->const_dwords > max_const_scalar) max_const_scalar = cidx + am->const_dwords;
    }
    a740_mutex_unlock(&k->lock);
    if (has_descs && a740_kmd_bo_cpu_fini(q->device->kmd, &desc_bo) != 0) {
        a740_kmd_bo_free(q->device->kmd, &desc_bo);
        return CL_OUT_OF_RESOURCES;
    }

    a740_kmd_bo_t cmd_bo;
    if (a740_kmd_bo_alloc(q->device->kmd, 4096u, A740_MSM_BO_CACHED_COHERENT, &cmd_bo) != 0) {
        if (has_descs) a740_kmd_bo_free(q->device->kmd, &desc_bo);
        return CL_OUT_OF_RESOURCES;
    }

    a740_cs_dispatch_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.shader_va = shader_bo->gpu_va;
    desc.shader_size_bytes = ck->isa_word_count * (uint32_t)sizeof(uint64_t);
    desc.full_regs = ck->full_regs;
    desc.half_regs = ck->half_regs;
    desc.branchstack = ck->branchstack;
    desc.local_mem_bytes = total_local_bytes;
    desc.constlen_vec4s = (max_const_scalar + 3u) / 4u;
    desc.thread128 = prefer_wave128(ck);
    if (has_descs) {
        desc.tex_desc_va = desc_bo.gpu_va;
        desc.num_tex = ck->num_tex;
        desc.uav_desc_va = desc_bo.gpu_va + 1024u;
        desc.num_uav = ck->num_uav;
        desc.samp_desc_va = desc_bo.gpu_va + 2048u;
        /* Mesa fd6_texture.cc: emit 1 dummy zeroed sampler when num_tex > 0 && num_samp == 0 */
        desc.num_samp = (ck->num_samp == 0 && ck->num_tex > 0) ? 1u : ck->num_samp;
    }
    desc.work_dim = work_dim;
    desc.num_groups[0] = ngroups[0]; desc.num_groups[1] = ngroups[1]; desc.num_groups[2] = ngroups[2];
    desc.local_size[0] = lsz[0];     desc.local_size[1] = lsz[1];     desc.local_size[2] = lsz[2];
    desc.global_offset[0] = goff[0]; desc.global_offset[1] = goff[1]; desc.global_offset[2] = goff[2];
    desc.const_dwords = const_dwords;
    desc.const_dword_count = desc.constlen_vec4s * 4u;

    a740_pm4_buf_t pm4 = { (uint32_t *)cmd_bo.cpu_ptr, 1024u, 0u };
    cl_event ev = event ? event_create(q->context, q, CL_COMMAND_NDRANGE_KERNEL, false) : NULL;
    cl_int rc = CL_OUT_OF_RESOURCES;
    a740_mutex_lock(&q->lock);
    if (q->dispatch_error != CL_SUCCESS || atomic_load(&q->device->lost)) goto done;
    if (event && !ev) {
        rc = CL_OUT_OF_HOST_MEMORY;
        goto done;
    }
    desc.emit_cold_start = !q->cold_start_emitted;
    if (a740_kmd_bo_cpu_prep(q->device->kmd, &cmd_bo, A740_MSM_PREP_WRITE, 5000ULL) != 0) goto done;
    int em_rc = a740_pm4_emit_compute_dispatch(&pm4, &desc);
    if (a740_kmd_bo_cpu_fini(q->device->kmd, &cmd_bo) != 0 || em_rc != 0) goto done;

    if (ev) ev->t_submit = a740_cl_now_ns();
    /* Opt-in only. Flush before submission so a reset leaves a useful record.
     * Never log buffer addresses, contents, or kernel source. */
    const char *trace = getenv("A740_CL_TRACE");
    if (trace && !strcmp(trace, "1")) {
        fprintf(stderr, "A740_CL submit %.*s global=%u,%u,%u local=%u,%u,%u regs=%u local_bytes=%u refs=%u ib_dw=%u\n",
                (int)sizeof(ck->name), ck->name, gsz[0], gsz[1], gsz[2], lsz[0], lsz[1], lsz[2],
                ck->full_regs, total_local_bytes, nr_refs, pm4.len);
        fflush(stderr);
    }
    if (ck->uses_barrier && !atomic_exchange(&k->traced_group, true)) {
        char detail[256];
        snprintf(detail, sizeof(detail), "%.127s global=%u,%u,%u local=%u,%u,%u limit=%u regs=%u",
                 ck->name, gsz[0], gsz[1], gsz[2], lsz[0], lsz[1], lsz[2], limit, ck->full_regs);
        trace_cl_event("barrier-group", CL_SUCCESS, 0, detail);
    }
    uint32_t fence = 0;
    /* Serialize submit + wait across queues sharing the same hardware queue.
     * A second queue must not submit between a timeout and its publication. */
    a740_mutex_lock(&q->device->lock);
    if (atomic_load(&q->device->lost)) {
        a740_mutex_unlock(&q->device->lock);
        goto done;
    }
    int submit_rc = a740_kmd_submit_ib(q->device->kmd, &cmd_bo, 0u, pm4.len * 4u, bo_refs, nr_refs, &fence);
    int wait_rc = submit_rc ? 0 : a740_kmd_wait_fence(q->device->kmd, fence, 30000ULL);
    /* WDDM transport failure, hardware error or timeout. Ordinary resource
     * errors (e.g. -ENOMEM and -EAGAIN) do not invalidate the device. */
    if (wait_rc || submit_rc == -1 || submit_rc == -5 || submit_rc == -62 || submit_rc == -110) {
        atomic_store(&q->device->lost, true);
        q->dispatch_error = CL_OUT_OF_RESOURCES;
        trace_cl_event(wait_rc ? "fence-failed" : "submit-failed", wait_rc ? wait_rc : submit_rc, 0, ck->name);
    }
    a740_mutex_unlock(&q->device->lock);
    if (wait_rc || submit_rc) goto done;
    if (!q->cold_start_emitted) trace_cl_event("first-complete", CL_SUCCESS, 0, ck->name);
    q->cold_start_emitted = true;
    rc = CL_SUCCESS;
done:
    a740_mutex_unlock(&q->lock);
    a740_kmd_bo_free(q->device->kmd, &cmd_bo);
    if (has_descs) a740_kmd_bo_free(q->device->kmd, &desc_bo);
    if (rc != CL_SUCCESS) {
        trace_cl_event("dispatch", rc, 0, ck->name);
        if (ev) a740_clReleaseEvent(ev);
        return rc;
    }
    if (ev) {
        event_complete(ev, CL_COMPLETE);
        *event = ev;
    }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clEnqueueTask(cl_command_queue q, cl_kernel k,
                                      cl_uint n_wait, const cl_event *wait_list, cl_event *event) {
    const size_t one[1] = { 1u };
    return a740_clEnqueueNDRangeKernel(q, k, 1u, NULL, one, one, n_wait, wait_list, event);
}

cl_int CL_API_CALL a740_clEnqueueMarkerWithWaitList(cl_command_queue q, cl_uint n_wait, const cl_event *wait_list, cl_event *event) {
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    cl_int wrc = wait_queue(q, n_wait, wait_list);
    if (wrc != CL_SUCCESS) return wrc;
    if (event) {
        cl_event ev = event_create(q->context, q, CL_COMMAND_MARKER, false);
        event_complete(ev, CL_COMPLETE);
        *event = ev;
    }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clEnqueueBarrierWithWaitList(cl_command_queue q, cl_uint n_wait, const cl_event *wait_list, cl_event *event) {
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    cl_int wrc = wait_queue(q, n_wait, wait_list);
    if (wrc != CL_SUCCESS) return wrc;
    if (event) {
        cl_event ev = event_create(q->context, q, CL_COMMAND_BARRIER, false);
        event_complete(ev, CL_COMPLETE);
        *event = ev;
    }
    return CL_SUCCESS;
}

/* =========================================================================
 * Event & Profiling API
 * ========================================================================= */

cl_event CL_API_CALL a740_clCreateUserEvent(cl_context context, cl_int *errcode_ret) {
    if (!context || context->magic != A740_CL_MAGIC_CONTEXT) {
        if (errcode_ret) *errcode_ret = CL_INVALID_CONTEXT;
        return NULL;
    }
    cl_event ev = event_create(context, NULL, CL_COMMAND_USER, true);
    if (errcode_ret) *errcode_ret = ev ? CL_SUCCESS : CL_OUT_OF_HOST_MEMORY;
    return ev;
}

cl_int CL_API_CALL a740_clSetUserEventStatus(cl_event ev, cl_int status) {
    if (!ev || ev->magic != A740_CL_MAGIC_EVENT || !ev->is_user_event) return CL_INVALID_EVENT;
    if (status > CL_COMPLETE) return CL_INVALID_VALUE;
    event_complete(ev, status);
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clWaitForEvents(cl_uint num_events, const cl_event *event_list) {
    if (num_events == 0 || !event_list) return CL_INVALID_VALUE;
    return wait_event_list(num_events, event_list);
}

cl_int CL_API_CALL a740_clRetainEvent(cl_event ev) {
    if (!ev || ev->magic != A740_CL_MAGIC_EVENT) return CL_INVALID_EVENT;
    atomic_fetch_add(&ev->refcnt, 1);
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clReleaseEvent(cl_event ev) {
    if (!ev || ev->magic != A740_CL_MAGIC_EVENT) return CL_INVALID_EVENT;
    if (atomic_fetch_sub(&ev->refcnt, 1) == 1) {
        a740_event_cb_t *cb = ev->callbacks;
        while (cb) { a740_event_cb_t *n = cb->next; free(cb); cb = n; }
        a740_mutex_destroy(&ev->lock);
        if (ev->queue) a740_clReleaseCommandQueue(ev->queue);
        if (ev->context) a740_clReleaseContext(ev->context);
        ev->magic = 0;
        free(ev);
    }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clGetEventInfo(cl_event ev, cl_event_info param, size_t sz, void *val, size_t *ret) {
    if (!ev || ev->magic != A740_CL_MAGIC_EVENT) return CL_INVALID_EVENT;
    switch (param) {
        case CL_EVENT_COMMAND_QUEUE:            return ret_ptr(ev->queue, sz, val, ret);
        case CL_EVENT_CONTEXT:                  return ret_ptr(ev->context, sz, val, ret);
        case CL_EVENT_COMMAND_TYPE:             return ret_u32(ev->cmd_type, sz, val, ret);
        case CL_EVENT_COMMAND_EXECUTION_STATUS: {
            cl_int st = atomic_load(&ev->status);
            return ret_info(&st, sizeof(st), sz, val, ret);
        }
        case CL_EVENT_REFERENCE_COUNT:          return ret_u32((cl_uint)atomic_load(&ev->refcnt), sz, val, ret);
        default: return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clGetEventProfilingInfo(cl_event ev, cl_profiling_info param, size_t sz, void *val, size_t *ret) {
    if (!ev || ev->magic != A740_CL_MAGIC_EVENT) return CL_INVALID_EVENT;
    if (!ev->queue || !(ev->queue->properties & CL_QUEUE_PROFILING_ENABLE))
        return CL_PROFILING_INFO_NOT_AVAILABLE;
    switch (param) {
        case CL_PROFILING_COMMAND_QUEUED:   return ret_u64(ev->t_queued, sz, val, ret);
        case CL_PROFILING_COMMAND_SUBMIT:   return ret_u64(ev->t_submit, sz, val, ret);
        case CL_PROFILING_COMMAND_START:    return ret_u64(ev->t_start, sz, val, ret);
        case CL_PROFILING_COMMAND_END:
        case CL_PROFILING_COMMAND_COMPLETE: return ret_u64(ev->t_end, sz, val, ret);
        default: return CL_INVALID_VALUE;
    }
}

cl_int CL_API_CALL a740_clSetEventCallback(cl_event ev, cl_int type,
                                           void (CL_API_CALL *pfn)(cl_event, cl_int, void *), void *ud) {
    if (!ev || ev->magic != A740_CL_MAGIC_EVENT) return CL_INVALID_EVENT;
    if (!pfn) return CL_INVALID_VALUE;
    a740_mutex_lock(&ev->lock);
    cl_int cur = atomic_load(&ev->status);
    if (cur <= type) {
        a740_mutex_unlock(&ev->lock);
        pfn(ev, cur, ud);
        return CL_SUCCESS;
    }
    a740_event_cb_t *cb = (a740_event_cb_t *)malloc(sizeof(*cb));
    if (!cb) { a740_mutex_unlock(&ev->lock); return CL_OUT_OF_HOST_MEMORY; }
    cb->exec_status = type;
    cb->pfn = pfn;
    cb->user_data = ud;
    cb->next = ev->callbacks;
    ev->callbacks = cb;
    a740_mutex_unlock(&ev->lock);
    return CL_SUCCESS;
}

/* Timers & Miscellaneous */
cl_int CL_API_CALL a740_clGetHostTimer(cl_device_id dev, cl_ulong *host_timestamp) {
    if (!dev || dev->magic != A740_CL_MAGIC_DEVICE) return CL_INVALID_DEVICE;
    if (!host_timestamp) return CL_INVALID_VALUE;
    *host_timestamp = a740_cl_now_ns();
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clGetDeviceAndHostTimer(cl_device_id dev, cl_ulong *dev_ts, cl_ulong *host_ts) {
    if (!dev || dev->magic != A740_CL_MAGIC_DEVICE) return CL_INVALID_DEVICE;
    if (!dev_ts || !host_ts) return CL_INVALID_VALUE;
    a740_mutex_lock(&dev->lock);
    if (atomic_load(&dev->lost)) {
        a740_mutex_unlock(&dev->lock);
        return CL_OUT_OF_RESOURCES;
    }
    *dev_ts = a740_kmd_get_timestamp_ns(dev->kmd);
    a740_mutex_unlock(&dev->lock);
    *host_ts = a740_cl_now_ns();
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clUnloadCompiler(void) { return CL_SUCCESS; }
cl_int CL_API_CALL a740_clUnloadPlatformCompiler(cl_platform_id p) { (void)p; return CL_SUCCESS; }

/* Buffer Rect & Image Enqueue Helpers */
cl_int CL_API_CALL a740_clEnqueueReadBufferRect(cl_command_queue q, cl_mem buf, cl_bool blk,
                                                const size_t *boff, const size_t *hoff, const size_t *reg,
                                                size_t brp, size_t bsp, size_t hrp, size_t hsp, void *ptr,
                                                cl_uint nw, const cl_event *wl, cl_event *ev) {
    (void)blk;
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    if (!buf || buf->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    if (!boff || !hoff || !reg || !ptr) return CL_INVALID_VALUE;
    cl_int wrc = wait_queue(q, nw, wl);
    if (wrc != CL_SUCCESS) return wrc;
    if (brp == 0) brp = reg[0];
    if (bsp == 0) bsp = reg[1] * brp;
    if (hrp == 0) hrp = reg[0];
    if (hsp == 0) hsp = reg[1] * hrp;
    cl_mem root = mem_root(buf);
    if (!mem_begin(root, A740_MSM_PREP_READ)) return CL_OUT_OF_RESOURCES;
    for (size_t z = 0; z < reg[2]; z++) {
        for (size_t y = 0; y < reg[1]; y++) {
            size_t so = (boff[2] + z) * bsp + (boff[1] + y) * brp + boff[0];
            size_t ho = (hoff[2] + z) * hsp + (hoff[1] + y) * hrp + hoff[0];
            if (!mem_range(buf, so, reg[0])) { mem_end(root); return CL_INVALID_VALUE; }
            mem_transfer(root, buf->offset + so, (uint8_t *)ptr + ho, reg[0], false);
        }
    }
    if (!mem_end(root)) return CL_OUT_OF_RESOURCES;
    if (ev) { cl_event e = event_create(q->context, q, CL_COMMAND_READ_BUFFER_RECT, false); event_complete(e, CL_COMPLETE); *ev = e; }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clEnqueueWriteBufferRect(cl_command_queue q, cl_mem buf, cl_bool blk,
                                                 const size_t *boff, const size_t *hoff, const size_t *reg,
                                                 size_t brp, size_t bsp, size_t hrp, size_t hsp, const void *ptr,
                                                 cl_uint nw, const cl_event *wl, cl_event *ev) {
    (void)blk;
    if (!q || q->magic != A740_CL_MAGIC_QUEUE) return CL_INVALID_COMMAND_QUEUE;
    if (!buf || buf->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    if (!boff || !hoff || !reg || !ptr) return CL_INVALID_VALUE;
    cl_int wrc = wait_queue(q, nw, wl);
    if (wrc != CL_SUCCESS) return wrc;
    if (brp == 0) brp = reg[0];
    if (bsp == 0) bsp = reg[1] * brp;
    if (hrp == 0) hrp = reg[0];
    if (hsp == 0) hsp = reg[1] * hrp;
    cl_mem root = mem_root(buf);
    if (!mem_begin(root, A740_MSM_PREP_WRITE)) return CL_OUT_OF_RESOURCES;
    for (size_t z = 0; z < reg[2]; z++) {
        for (size_t y = 0; y < reg[1]; y++) {
            size_t doff = (boff[2] + z) * bsp + (boff[1] + y) * brp + boff[0];
            size_t ho = (hoff[2] + z) * hsp + (hoff[1] + y) * hrp + hoff[0];
            if (!mem_range(buf, doff, reg[0])) { mem_end(root); return CL_INVALID_VALUE; }
            mem_transfer(root, buf->offset + doff, (uint8_t *)ptr + ho, reg[0], true);
        }
    }
    if (!mem_end(root)) return CL_OUT_OF_RESOURCES;
    if (ev) { cl_event e = event_create(q->context, q, CL_COMMAND_WRITE_BUFFER_RECT, false); event_complete(e, CL_COMPLETE); *ev = e; }
    return CL_SUCCESS;
}

cl_int CL_API_CALL a740_clEnqueueReadImage(cl_command_queue q, cl_mem img, cl_bool blk,
                                           const size_t *origin, const size_t *region,
                                           size_t rp, size_t sp, void *ptr,
                                           cl_uint nw, const cl_event *wl, cl_event *ev) {
    if (!img || img->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    size_t esz = img->element_size ? img->element_size : 4u;
    size_t boff[3] = { origin[0] * esz, origin[1], origin[2] };
    size_t hoff[3] = { 0, 0, 0 };
    size_t breg[3] = { region[0] * esz, region[1], region[2] };
    return a740_clEnqueueReadBufferRect(q, img, blk, boff, hoff, breg,
                                        img->img_desc.image_row_pitch, img->img_desc.image_slice_pitch,
                                        rp, sp, ptr, nw, wl, ev);
}

cl_int CL_API_CALL a740_clEnqueueWriteImage(cl_command_queue q, cl_mem img, cl_bool blk,
                                            const size_t *origin, const size_t *region,
                                            size_t rp, size_t sp, const void *ptr,
                                            cl_uint nw, const cl_event *wl, cl_event *ev) {
    if (!img || img->magic != A740_CL_MAGIC_MEM) return CL_INVALID_MEM_OBJECT;
    size_t esz = img->element_size ? img->element_size : 4u;
    size_t boff[3] = { origin[0] * esz, origin[1], origin[2] };
    size_t hoff[3] = { 0, 0, 0 };
    size_t breg[3] = { region[0] * esz, region[1], region[2] };
    return a740_clEnqueueWriteBufferRect(q, img, blk, boff, hoff, breg,
                                         img->img_desc.image_row_pitch, img->img_desc.image_slice_pitch,
                                         rp, sp, ptr, nw, wl, ev);
}

void *CL_API_CALL a740_clGetExtensionFunctionAddressForPlatform(cl_platform_id p, const char *func_name) {
    (void)p;
    if (!func_name) return NULL;
    if (strcmp(func_name, "clIcdGetPlatformIDsKHR") == 0) return (void *)a740_clIcdGetPlatformIDsKHR;
    if (strcmp(func_name, "clGetPlatformInfo") == 0)      return (void *)a740_clGetPlatformInfo;
    return NULL;
}

void *CL_API_CALL a740_clGetExtensionFunctionAddress(const char *func_name) {
    return a740_clGetExtensionFunctionAddressForPlatform(NULL, func_name);
}
