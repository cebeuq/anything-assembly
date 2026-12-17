#define _POSIX_C_SOURCE 200809L
#include "aasm_exec_internal.h"
#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_PARAMS 256
#define MAX_BUFFERS 1024
#define MAX_JSON (16u << 20)
#define MAX_BYTES UINT64_C(9007199254740991)
#define MAX_CALLS (1u << 24)

static _Thread_local char error[512];
static _Thread_local const char *cuda_error;

static int fail(int code, const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(error, sizeof(error), fmt, args);
    va_end(args);
    return code;
}

static void clear_error(void) {
    error[0] = 0;
    cuda_error = NULL;
}

uint32_t aasm_abi_version(void) { return AASM_ABI_VERSION; }
const char *aasm_last_error_v1(void) { return error; }
const char *aasm_cuda_error(void) { return cuda_error; }

/* Only JSON types in the wire grammar are admitted. In particular every
 * string in v1 is printable ASCII and all numbers are unsigned integers. */
typedef struct node {
    char key[65];
    enum { OBJECT, ARRAY, STRING, UINT, BOOL } type;
    union { char str[65]; uint64_t num; };
    size_t n;
    struct node *items;
} node;

typedef struct {
    const unsigned char *p, *end;
    unsigned nodes;
} reader;

static void release_json(node *v) {
    for (size_t i = 0; i < v->n; i++) release_json(&v->items[i]);
    free(v->items);
}

static void skip_ws(reader *r) {
    while (r->p < r->end && (*r->p == ' ' || *r->p == '\n' ||
           *r->p == '\r' || *r->p == '\t')) r->p++;
}

static int take(reader *r, unsigned char c) {
    skip_ws(r);
    if (r->p == r->end || *r->p != c) return 0;
    r->p++;
    return 1;
}

static int hex_digit(unsigned c) {
    if (c >= '0' && c <= '9') return (int)c - '0';
    if (c >= 'a' && c <= 'f') return (int)c - 'a' + 10;
    return -1;
}

static int read_string(reader *r, char *s) {
    if (!take(r, '"')) return 0;
    size_t n = 0;
    while (r->p < r->end) {
        unsigned c = *r->p++;
        if (c == '"') { s[n] = 0; return 1; }
        if (c == '\\') {
            if (r->p == r->end) return 0;
            c = *r->p++;
            if (c == 'u') {
                if (r->end - r->p < 4) return 0;
                c = 0;
                for (int i = 0; i < 4; i++) {
                    unsigned ch = *r->p++;
                    int d = hex_digit(ch >= 'A' && ch <= 'F' ? ch + 32 : ch);
                    if (d < 0) return 0;
                    c = c * 16 + (unsigned)d;
                }
            } else if (c != '"' && c != '/' && c != '\\') return 0;
        }
        if (c < 32 || c > 126 || n == 64) return 0;
        s[n++] = (char)c;
    }
    return 0;
}

static const node *field(const node *o, const char *key) {
    if (o && o->type == OBJECT)
        for (size_t i = 0; i < o->n; i++)
            if (!strcmp(o->items[i].key, key)) return o->items + i;
    return NULL;
}

static int read_value(reader *r, node *v, int depth) {
    skip_ws(r);
    if (r->p == r->end || depth > 12 || ++r->nodes > 262144) return 0;
    unsigned char c = *r->p;
    if (c == '[' || c == '{') {
        v->type = c == '[' ? ARRAY : OBJECT;
        unsigned char close = c == '[' ? ']' : '}';
        r->p++;
        if (take(r, close)) return 1;
        size_t cap = 0;
        do {
            if (v->type == OBJECT && v->n >= MAX_BUFFERS) return 0;
            if (v->n == cap) {
                cap = cap ? cap * 2 : 4;
                node *items = realloc(v->items, cap * sizeof(node));
                if (!items) return 0;
                v->items = items;
            }
            node *child = &v->items[v->n];
            *child = (node){0};
            if (v->type == OBJECT) {
                if (!read_string(r, child->key) || !take(r, ':')) return 0;
                if (field(v, child->key)) {
                    fail(AASM_E_SPEC, "duplicate key '%s'", child->key);
                    return 0;
                }
            }
            v->n++;
            if (!read_value(r, child, depth + 1)) return 0;
        } while (take(r, ','));
        return take(r, close);
    }
    if (c == '"') { v->type = STRING; return read_string(r, v->str); }
    if (c == 't' || c == 'f') {
        size_t n = c == 't' ? 4 : 5;
        if ((size_t)(r->end - r->p) < n ||
            memcmp(r->p, c == 't' ? "true" : "false", n)) return 0;
        v->type = BOOL;
        v->num = c == 't';
        r->p += n;
        return 1;
    }
    if (c < '0' || c > '9') return 0;
    v->type = UINT;
    do {
        unsigned d = *r->p++ - '0';
        if (v->num > (UINT64_MAX - d) / 10) return 0;
        v->num = v->num * 10 + d;
        if (c == '0') break;
    } while (r->p < r->end && *r->p >= '0' && *r->p <= '9');
    return 1;
}

/* Allowed names are compared as whole words, never prefixes. */
static int choice(const char *s, const char *list) {
    if (!s) return -1;
    size_t len = strlen(s);
    for (int i = 0; *list; i++) {
        size_t n = strcspn(list, " ");
        if (len == n && !memcmp(s, list, n)) return i;
        list += n;
        if (*list) list++;
    }
    return -1;
}

static int fields(const node *v, const char *list) {
    if (!v || v->type != OBJECT) return 0;
    for (size_t i = 0; i < v->n; i++)
        if (choice(v->items[i].key, list) < 0) return 0;
    return 1;
}

static const char *str(const node *n) { return n && n->type == STRING ? n->str : NULL; }
static int is(const node *n, const char *s) { return str(n) && !strcmp(n->str, s); }
static int is_hex(const node *v, size_t n) {
    if (!str(v) || strlen(v->str) != n) return 0;
    for (size_t i = 0; i < n; i++) if (hex_digit(v->str[i]) < 0) return 0;
    return 1;
}

static int identifier(const char *s) {
    if (!s || !*s) return 0;
    for (size_t i = 0; s[i]; i++) {
        char c = s[i];
        if (c != '_' && !(c >= 'a' && c <= 'z') && !(c >= 'A' && c <= 'Z')
            && !(i && c >= '0' && c <= '9')) return 0;
    }
    return 1;
}

static int number(const node *v, uint32_t *out, uint32_t min, uint32_t max) {
    if (!v || v->type != UINT || v->num < min || v->num > max) return 0;
    *out = (uint32_t)v->num;
    return 1;
}

static int vector(const node *v, uint32_t *out, size_t n, uint32_t max) {
    if (!v || v->type != ARRAY || v->n != n) return 0;
    for (size_t i = 0; i < n; i++)
        if (!number(&v->items[i], out + i, 1, max)) return 0;
    return 1;
}

typedef struct {
    uint32_t box[5], strides[5], swizzle;
    uint64_t dim[5], pitch[4];
    int dtype;
    size_t first;
} tensor_arg;

typedef struct {
    enum { PTR, BITS32, BITS64, STEP, TMA } kind;
    uint32_t buffer;
    uint64_t value;
    tensor_arg *tensor;
} argument;

typedef struct aasm_launch {
    aasm_launch_info info;
    uint32_t image, grid[3], block[3], smem, count;
    int cooperative;
    argument *args;
    CUfunction fn;
} launch;

void aasm_spec_free(aasm_spec *s) {
    if (!s) return;
    for (uint32_t i = 0; s->launches && i < s->launch_count; i++) {
        launch *l = &s->launches[i];
        for (uint32_t j = 0; l->args && j < l->count; j++) free(l->args[j].tensor);
        free(l->args);
    }
    free(s->launches);
    free(s->images);
    free(s->buffers);
    free(s);
}

#define VALID(test, ...) do { if (!(test)) return fail(AASM_E_SPEC, __VA_ARGS__); } while (0)

static const unsigned widths[] = {1,1,2,2,4,4,8,8,2,2,4,8,1,1,1};

static int buffer_cmp(const void *x, const void *y) {
    const aasm_buffer *a = x, *b = y;
    int order = (a->role == BUF_SCRATCH) - (b->role == BUF_SCRATCH);
    return order ? order : strcmp(a->name, b->name);
}

static int parse_buffers(aasm_spec *s, const node *buffers, const node *scratch) {
    VALID(buffers && buffers->type == OBJECT && buffers->n &&
          scratch && scratch->type == OBJECT && buffers->n + scratch->n <= MAX_BUFFERS,
          "invalid buffers or scratch");
    s->buffer_count = (uint32_t)(buffers->n + scratch->n);
    s->buffers = calloc(s->buffer_count, sizeof(aasm_buffer));
    VALID(s->buffers, "buffer table allocation failed");
    size_t total = 0;
    for (size_t i = 0; i < s->buffer_count; i++) {
        aasm_buffer *b = &s->buffers[i];
        int temp = i >= buffers->n;
        const node *v = temp ? &scratch->items[i - buffers->n] : &buffers->items[i];
        VALID(identifier(v->key), "invalid buffer name");
        strcpy(b->name, v->key);
        if (temp) {
            VALID(!field(buffers, v->key) && number(v, b->shape, 1, UINT32_MAX),
                  "duplicate or invalid scratch buffer '%s'", v->key);
            b->role = BUF_SCRATCH;
            b->dtype = DT_U8;
            b->alignment = 256;
            b->rank = 1;
        } else {
            VALID(fields(v, "role dtype shape alignment axis"), "unknown buffer field in '%s'", v->key);
            int role = choice(str(field(v, "role")), "in out inout state weight");
            int dtype = choice(str(field(v, "dtype")),
                               "u8 i8 u16 i16 u32 i32 u64 i64 f16 bf16 f32 f64 e4m3fn e5m2 bool");
            int axis = choice(str(field(v, "axis")), "static step");
            const node *shape = field(v, "shape");
            VALID(role >= 0 && dtype >= 0 && axis >= 0 &&
                  !(axis && (role == BUF_STATE || role == BUF_WEIGHT)), "invalid role, dtype or axis for '%s'", v->key);
            VALID(shape && shape->n <= 8 && vector(shape, b->shape, shape->n, UINT32_MAX),
                  "invalid shape for '%s'", v->key);
            VALID(number(field(v, "alignment"), &b->alignment, 1, 4096) &&
                  !(b->alignment & (b->alignment - 1)) && b->alignment != 2048,
                  "invalid alignment for '%s'", v->key);
            b->role = role;
            b->dtype = dtype;
            b->rank = (uint32_t)shape->n;
            b->per_step = axis;
        }
        size_t bytes = widths[b->dtype];
        for (uint32_t j = 0; j < b->rank; j++) {
            VALID(bytes <= MAX_BYTES / b->shape[j], "shape overflow for '%s'", b->name);
            bytes *= b->shape[j];
        }
        b->slice_bytes = bytes;
        uint32_t slices = b->per_step ? s->steps : 1;
        VALID(bytes <= MAX_BYTES / slices, "step size overflow for '%s'", b->name);
        b->bytes = bytes * slices;
        VALID(b->bytes <= MAX_BYTES - total, "total buffer size overflow");
        total += b->bytes;
    }
    qsort(s->buffers, s->buffer_count, sizeof(aasm_buffer), buffer_cmp);
    return AASM_OK;
}

static int parse_tensor(argument *a, const node *v, const aasm_buffer *b, const aasm_spec *s) {
    static const int types[] = {
        CU_TENSOR_MAP_DATA_TYPE_UINT8, CU_TENSOR_MAP_DATA_TYPE_UINT8,
        CU_TENSOR_MAP_DATA_TYPE_UINT16, CU_TENSOR_MAP_DATA_TYPE_UINT16,
        CU_TENSOR_MAP_DATA_TYPE_UINT32, CU_TENSOR_MAP_DATA_TYPE_INT32,
        CU_TENSOR_MAP_DATA_TYPE_UINT64, CU_TENSOR_MAP_DATA_TYPE_INT64,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT16, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        CU_TENSOR_MAP_DATA_TYPE_FLOAT32, CU_TENSOR_MAP_DATA_TYPE_FLOAT64,
        CU_TENSOR_MAP_DATA_TYPE_UINT8, CU_TENSOR_MAP_DATA_TYPE_UINT8, CU_TENSOR_MAP_DATA_TYPE_UINT8
    };
    VALID(b->rank && b->rank <= 5 && b->alignment >= 16 &&
          !(b->per_step && s->steps > 1 && b->slice_bytes % 16) &&
          strtoul(s->target + 3, NULL, 10) >= 90, "invalid tma rank, alignment or target");
    tensor_arg *t = a->tensor = calloc(1, sizeof(*t));
    VALID(t, "tma allocation failed");
    uint32_t swizzle;
    VALID(vector(v + 2, t->box, b->rank, 256) && vector(v + 3, t->strides, b->rank, 8) &&
          number(v + 4, &swizzle, 0, 128) &&
          (!swizzle || swizzle == 32 || swizzle == 64 || swizzle == 128), "invalid tma dimensions");
    unsigned inner = t->box[0] * widths[b->dtype];
    VALID(!(inner % 16) && (!swizzle || inner <= swizzle), "invalid tma inner box width");
    t->swizzle = swizzle == 128 ? 3 : swizzle / 32;
    t->dtype = types[b->dtype];
    uint64_t stride = widths[b->dtype];
    for (uint32_t i = 0; i < b->rank; i++) {
        t->dim[i] = b->shape[b->rank - 1 - i];
        if (i) {
            VALID(stride < (UINT64_C(1) << 40) && !(stride % 16), "invalid tma global stride");
            t->pitch[i - 1] = stride;
        }
        stride *= t->dim[i];
    }
    a->kind = TMA;
    return AASM_OK;
}

static int parse_arg(argument *a, const node *tuple, const aasm_spec *s) {
    const node *v = tuple->items;
    VALID(tuple->type == ARRAY && tuple->n >= 2 && str(v), "invalid argument tuple");
    if (is(v, "ptr") || is(v, "tma")) {
        VALID(identifier(str(v + 1)), "invalid argument buffer");
        uint32_t idx = 0;
        while (idx < s->buffer_count && strcmp(s->buffers[idx].name, v[1].str)) idx++;
        VALID(idx < s->buffer_count, "unknown buffer '%s'", v[1].str);
        a->buffer = idx;
        const aasm_buffer *b = &s->buffers[idx];
        if (is(v, "tma")) {
            VALID(tuple->n == 5, "invalid tma argument");
            return parse_tensor(a, v, b, s);
        }
        VALID(tuple->n == 4 && v[2].type == UINT && v[3].type == UINT &&
              v[2].num < b->slice_bytes && v[3].num <= b->slice_bytes - v[2].num,
              "ptr outside '%s' slice", b->name);
        a->kind = PTR;
        a->value = v[2].num;
    } else if (is(v, "step")) {
        VALID(tuple->n == 2 && v[1].type == UINT && v[1].num <= UINT32_MAX - (s->steps - 1),
              "invalid or overflowing step");
        a->kind = STEP;
        a->value = v[1].num;
    } else {
        int kind = choice(v->str, "u32 i32 f32 u64 i64 f64");
        VALID(tuple->n == 2 && kind >= 0 && is_hex(v + 1, kind < 3 ? 8 : 16), "invalid scalar bits");
        a->kind = kind < 3 ? BITS32 : BITS64;
        a->value = strtoull(v[1].str, NULL, 16);
    }
    return AASM_OK;
}

static int parse_launch(launch *l, const node *v, const aasm_spec *s) {
    VALID(fields(v, "image entry kind grid block smem args"), "unknown launch field");
    const char *entry = str(field(v, "entry"));
    int kind = choice(str(field(v, "kind")), "normal cooperative");
    VALID(identifier(entry) && kind >= 0 &&
          number(field(v, "image"), &l->image, 0, s->image_count - 1), "invalid entry, kind or image");
    strcpy(l->info.entry, entry);
    l->cooperative = kind;
    VALID(vector(field(v, "grid"), l->grid, 3, INT_MAX) &&
          l->grid[1] <= 65535 && l->grid[2] <= 65535 &&
          vector(field(v, "block"), l->block, 3, 1024) && l->block[2] <= 64 &&
          l->block[0] * l->block[1] * l->block[2] <= 1024 &&
          number(field(v, "smem"), &l->smem, 0, INT_MAX), "invalid grid, block or smem");
    const node *args = field(v, "args");
    VALID(args && args->type == ARRAY && args->n <= MAX_PARAMS, "invalid launch args");
    l->count = (uint32_t)args->n;
    if (l->count) {
        l->args = calloc(l->count, sizeof(argument));
        VALID(l->args, "argument allocation failed");
    }
    for (uint32_t i = 0; i < l->count; i++) {
        int rc = parse_arg(&l->args[i], args->items + i, s);
        if (rc) return rc;
    }
    return AASM_OK;
}

static int parse_run(aasm_run_config *cfg, const node *v) {
    VALID(fields(v, "device mode graph cache warmup trials checks soak_ms window_ms"), "missing run or unknown run field");
    int mode = choice(str(field(v, "mode")), "verify bench publish");
    int cache = choice(str(field(v, "cache")), "deployment displaced");
    const node *graph = field(v, "graph");
    VALID(mode >= 0 && cache >= 0 && graph && graph->type == BOOL, "invalid mode, cache or graph");
    cfg->graph = (int)graph->num;
    cfg->mode = mode;
    cfg->displaced = cache;
    VALID(number(field(v, "device"), &cfg->device, 0, INT_MAX) &&
          number(field(v, "warmup"), &cfg->warmup, 0, UINT32_MAX) &&
          number(field(v, "trials"), &cfg->trials, 1, UINT32_MAX) &&
          number(field(v, "checks"), &cfg->checks, 1, cfg->trials), "invalid device, warmup, trials or checks");
    const node *soak = field(v, "soak_ms"), *window = field(v, "window_ms");
    VALID((soak == NULL) == (window == NULL), "soak_ms and window_ms go together");
    VALID(!soak || (number(soak, &cfg->soak_ms, 0, 60000) && number(window, &cfg->window_ms, 50, 60000)),
          "invalid soak_ms or window_ms");
    VALID(mode != RUN_PUBLISH || cfg->checks == cfg->trials, "publish requires checks == trials");
    return AASM_OK;
}

static int parse_root(aasm_spec *s, const node *v, int require_run) {
    VALID(fields(v, "version contract plan run") && is(field(v, "version"), "aasm-exec/1"),
          "expected aasm-exec/1 with no extra fields");
    const node *c = field(v, "contract"), *p = field(v, "plan"), *run = field(v, "run");
    VALID(fields(c, "version oracle policy steps buffers") && is(field(c, "version"), "aasm-contract/1")
          && is_hex(field(c, "oracle"), 64) && is_hex(field(c, "policy"), 64)
          && number(field(c, "steps"), &s->steps, 1, UINT32_MAX), "invalid contract");
    strcpy(s->oracle, field(c, "oracle")->str);
    strcpy(s->policy, field(c, "policy")->str);
    VALID(fields(p, "target images scratch launches"), "missing plan or unknown plan field");
    const char *target = str(field(p, "target"));
    VALID(target && !strncmp(target, "sm_", 3), "invalid target");
    size_t n = strspn(target + 3, "0123456789");
    const char *suffix = target + 3 + n;
    VALID((n == 2 || n == 3) && (!*suffix || !strcmp(suffix, "a") || !strcmp(suffix, "f")),
          "invalid target");
    strcpy(s->target, target);
    const node *images = field(p, "images"), *launches = field(p, "launches");
    VALID(images && images->type == ARRAY && images->n && images->n <= 1024, "invalid images");
    s->image_count = (uint32_t)images->n;
    s->images = calloc(images->n, sizeof(*s->images));
    VALID(s->images, "image table allocation failed");
    for (size_t i = 0; i < images->n; i++) {
        VALID(is_hex(images->items + i, 64), "invalid image hash");
        strcpy(s->images[i], images->items[i].str);
    }
    int rc = parse_buffers(s, field(c, "buffers"), field(p, "scratch"));
    if (rc) return rc;
    VALID(launches && launches->type == ARRAY && launches->n &&
          launches->n <= MAX_CALLS / s->steps, "invalid or excessive launch count");
    s->launch_count = (uint32_t)launches->n;
    if (require_run || run) {
        rc = parse_run(&s->run, run);
        if (rc) return rc;
        VALID((uint64_t)s->run.trials + s->run.warmup <= MAX_CALLS / s->steps / launches->n,
              "excessive trial count");
    }
    s->launches = calloc(s->launch_count, sizeof(launch));
    VALID(s->launches, "launch allocation failed");
    for (size_t i = 0; i < launches->n; i++) {
        rc = parse_launch(&s->launches[i], launches->items + i, s);
        if (rc) return rc;
    }
    return AASM_OK;
}

int aasm_parse_spec(const void *json, size_t bytes, int require_run, aasm_spec **out) {
    clear_error();
    if (!out) return fail(AASM_E_ABI, "null spec result");
    *out = NULL;
    VALID(json && bytes && bytes <= MAX_JSON, "invalid JSON size");
    reader r = {json, (const unsigned char *)json + bytes, 0};
    node root = {0};
    int ok = read_value(&r, &root, 0);
    skip_ws(&r);
    aasm_spec *s = NULL;
    int rc = AASM_E_SPEC;
    if (!ok || r.p != r.end) {
        if (!error[0]) fail(rc, "invalid JSON at byte %zu", (size_t)(r.p - (const unsigned char *)json));
    } else {
        s = calloc(1, sizeof(*s));
        rc = s ? parse_root(s, &root, require_run) : fail(rc, "spec allocation failed");
    }
    release_json(&root);
    if (rc) aasm_spec_free(s);
    else *out = s;
    return rc;
}

/* Verify the actual image bytes before handing an unbounded image pointer
 * to the driver. All arithmetic in the SHA-256 compression is modulo 2^32. */
static uint32_t ror(uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); }

static void sha_block(uint32_t h[8], const unsigned char *p) {
    static const uint32_t k[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
    };
    uint32_t w[64];
    for (int i = 0; i < 16; i++, p += 4)
        w[i] = (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3];
    for (int i = 16; i < 64; i++) {
        uint32_t x = w[i - 15], y = w[i - 2];
        w[i] = w[i - 16] + (ror(x,7) ^ ror(x,18) ^ (x >> 3)) + w[i - 7]
             + (ror(y,17) ^ ror(y,19) ^ (y >> 10));
    }
    uint32_t a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], z=h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t t = z + (ror(e,6) ^ ror(e,11) ^ ror(e,25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
        uint32_t u = (ror(a,2) ^ ror(a,13) ^ ror(a,22)) + ((a & b) ^ (a & c) ^ (b & c));
        z=g; g=f; f=e; e=d+t; d=c; c=b; b=a; a=t+u;
    }
    h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=z;
}

static int image_matches(const aasm_image_v1 *img, const char *digest) {
    if (!img->data || !img->size || img->size > UINT32_MAX) return 0;
    uint32_t h[] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                    0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    const unsigned char *p = img->data;
    size_t n = img->size;
    while (n >= 64) { sha_block(h, p); n -= 64; p += 64; }
    unsigned char last[128] = {0};
    memcpy(last, p, n);
    last[n] = 0x80;
    size_t end = n < 56 ? 64 : 128;
    for (unsigned i = 0; i < 8; i++) last[end-1-i] = (unsigned char)((img->size * 8) >> (i*8));
    sha_block(h, last);
    if (end == 128) sha_block(h, last + 64);
    for (unsigned i = 0; i < 64; i++)
        if ((unsigned)hex_digit(digest[i]) != ((h[i / 8] >> (28 - 4 * (i % 8))) & 15)) return 0;
    return 1;
}

static pthread_once_t driver_once = PTHREAD_ONCE_INIT;
static aasm_cuda cu;
static char driver_error[256];
static const char *missing_runner_symbol;

static void load_driver_once(void) {
    void *driver = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!driver) {
        snprintf(driver_error, sizeof(driver_error), "cannot open libcuda.so.1: %s", dlerror());
        return;
    }
    aasm_getproc_v2 get2 = (aasm_getproc_v2)dlsym(driver, "cuGetProcAddress_v2");
    aasm_getproc get1 = (aasm_getproc)dlsym(driver, "cuGetProcAddress");
#define RESOLVE(name, ver, suffix, args) do { \
        void *symbol = NULL; \
        int status = 0; \
        CUresult rc = get2 ? get2(#name, &symbol, ver, 0, &status) : \
                      get1 ? get1(#name, &symbol, ver, 0) : CUDA_ERROR_INVALID_VALUE; \
        if (rc || status || !symbol) symbol = dlsym(driver, #name suffix); \
        cu.name = (CUresult (*) args)symbol; \
    } while (0);
    AASM_CUDA_CORE(RESOLVE)
    AASM_CUDA_OPTIONAL(RESOLVE)
    AASM_CUDA_RUNNER(RESOLVE)
#undef RESOLVE
#define REQUIRED(name, ver, suffix, args) if (!cu.name) { \
        snprintf(driver_error, sizeof(driver_error), "driver missing " #name suffix); return; }
    AASM_CUDA_CORE(REQUIRED)
#undef REQUIRED
#define RUNNER(name, ver, suffix, args) if (!cu.name) { missing_runner_symbol = #name suffix; return; }
    AASM_CUDA_RUNNER(RUNNER)
#undef RUNNER
}

int aasm_load_driver(const aasm_cuda **out, int runner) {
    if (!out) return fail(AASM_E_ABI, "null driver result");
    *out = NULL;
    if (pthread_once(&driver_once, load_driver_once)) return fail(AASM_E_DRIVER, "driver initialization failed");
    if (driver_error[0]) return fail(AASM_E_DRIVER, "%s", driver_error);
    if (runner && missing_runner_symbol)
        return fail(AASM_E_DRIVER, "driver missing %s", missing_runner_symbol);
    *out = &cu;
    return AASM_OK;
}

static int driver_failure(CUresult rc, const char *op) {
    const char *name = NULL, *desc = NULL;
    cu.cuGetErrorName(rc, &name);
    cu.cuGetErrorString(rc, &desc);
    cuda_error = name ? name : "CUDA_ERROR_UNKNOWN";
    int code = rc >= 900 && rc <= 908 ? AASM_E_CAPTURE : AASM_E_CUDA;
    return fail(code, "%s: %s (%d) %s", op, cuda_error, rc, desc ? desc : "");
}
#define CALL(fn, ...) do { CUresult status_ = cu.fn(__VA_ARGS__); \
        if (status_) return driver_failure(status_, #fn); } while (0)

struct aasm_plan_v1 {
    atomic_uint refs;
    aasm_spec *spec;
    CUcontext ctx;
    CUmodule *modules;
    size_t maps;
};

struct aasm_binding_v1 {
    aasm_plan_v1 *plan;
    CUtensorMap *maps;
    CUdeviceptr addresses[];
};

static int current_context(CUcontext expected, CUcontext *out) {
    CUcontext ctx = NULL;
    CALL(cuCtxGetCurrent, &ctx);
    if (!ctx || (expected && expected != ctx))
        return fail(AASM_E_CONTEXT, "no current CUDA context or current context differs from plan");
    if (out) *out = ctx;
    return AASM_OK;
}

static int validate_layout(aasm_plan_v1 *p, launch *l) {
    /* The driver dereferences kernelParams according to the cubin. Never
     * launch a shorter list or smaller argument than its parameter ABI. */
    if (!cu.cuFuncGetParamInfo)
        return fail(AASM_E_DRIVER, "cuFuncGetParamInfo required for kernel parameter validation");
    size_t n = 0, offset = 0, size = 0;
    if (cu.cuFuncGetParamCount) {
        CALL(cuFuncGetParamCount, l->fn, &n);
        VALID(n == l->count, "%s: wrong parameter count", l->info.entry);
    }
    for (uint32_t i = 0; i < l->count; i++) {
        argument *a = l->args + i;
        size_t want = a->kind == TMA ? 128 : a->kind == BITS32 || a->kind == STEP ? 4 : 8;
        CUresult rc = cu.cuFuncGetParamInfo(l->fn, i, &offset, &size);
        if (rc && rc != CUDA_ERROR_INVALID_VALUE) return driver_failure(rc, "cuFuncGetParamInfo");
        VALID(!rc && size == want, "%s: wrong layout at argument %u", l->info.entry, i);
        if (a->kind == TMA) {
            if (!cu.cuTensorMapEncodeTiled) return fail(AASM_E_DRIVER, "missing cuTensorMapEncodeTiled");
            a->tensor->first = p->maps;
            p->maps += p->spec->buffers[a->buffer].per_step ? p->spec->steps : 1;
            VALID(p->maps <= (1u << 20), "excessive tensor map storage");
        }
    }
    if (!cu.cuFuncGetParamCount) {
        CUresult rc = cu.cuFuncGetParamInfo(l->fn, l->count, &offset, &size);
        VALID(rc, "%s: missing kernel parameters", l->info.entry);
        if (rc != CUDA_ERROR_INVALID_VALUE) return driver_failure(rc, "cuFuncGetParamInfo");
    }
    return AASM_OK;
}

/* The function attribute counts dynamic bytes only. The device limit includes
 * static storage. Check the difference before casting the request to int. */
static int optin_smem(CUdevice device, CUfunction fn, const char *entry, int fixed, uint32_t requested) {
    int ordinary, optin = 0, current;
    CALL(cuDeviceGetAttribute, &ordinary, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK, device);
    CUresult rc = cu.cuDeviceGetAttribute(&optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, device);
    if (rc && rc != CUDA_ERROR_INVALID_VALUE) return driver_failure(rc, "cuDeviceGetAttribute(optin)");
    if (rc || optin <= 0) optin = ordinary;
    VALID(fixed >= 0 && fixed <= optin && requested <= (uint32_t)(optin - fixed),
          "%s: static and dynamic shared memory exceed device limit", entry);
    if (requested) {
        CALL(cuFuncGetAttribute, &current, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, fn);
        if ((int)requested > current)
            CALL(cuFuncSetAttribute, fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, (int)requested);
    }
    return AASM_OK;
}

int aasm_check_launch(CUdevice device, CUfunction fn, const char *entry,
                      const uint32_t block[3], uint32_t smem, int first, aasm_launch_info *info) {
    int max_threads;
    info->block_threads = (int)(block[0] * block[1] * block[2]);
    info->dynamic_bytes = smem;
    CALL(cuFuncGetAttribute, &max_threads, CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK, fn);
    VALID(info->block_threads <= max_threads, "block exceeds %s thread limit", entry);
    CALL(cuFuncGetAttribute, &info->static_bytes, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES, fn);
    CALL(cuFuncGetAttribute, &info->registers, CU_FUNC_ATTRIBUTE_NUM_REGS, fn);
    CALL(cuFuncGetAttribute, &info->local_bytes, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, fn);
    if (first) {
        int rc = optin_smem(device, fn, entry, info->static_bytes, smem);
        if (rc) return rc;
    }
    info->active_blocks_per_sm = 0;
    if (cu.cuOccupancyMaxActiveBlocksPerMultiprocessor) {
        CALL(cuOccupancyMaxActiveBlocksPerMultiprocessor, &info->active_blocks_per_sm,
             fn, info->block_threads, smem);
        VALID(info->active_blocks_per_sm > 0, "%s: no block fits on an SM", entry);
    }
    return AASM_OK;
}

void aasm_copy_launch_info(const aasm_spec *s, aasm_launch_info *dest) {
    for (uint32_t i = 0; i < s->launch_count; i++) dest[i] = s->launches[i].info;
}

/* Configure each distinct function once, at its largest request. Preserve the
 * original execution order and query occupancy at each actual launch size. */
static int function_order(const void *a, const void *b) {
    const launch *x = *(launch *const *)a, *y = *(launch *const *)b;
    if (x->fn != y->fn) return (uintptr_t)x->fn < (uintptr_t)y->fn ? -1 : 1;
    return (x->smem < y->smem) - (x->smem > y->smem);
}

static int check_resources(CUdevice device, launch **order, uint32_t count) {
    qsort(order, count, sizeof(*order), function_order);
    for (uint32_t i = 0; i < count; i++) {
        launch *l = order[i];
        int rc = aasm_check_launch(device, l->fn, l->info.entry, l->block, l->smem,
                                   !i || l->fn != order[i-1]->fn, &l->info);
        if (rc) return rc;
        if (l->cooperative) {
            int supported, sms;
            CALL(cuDeviceGetAttribute, &supported, CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, device);
            if (!supported || !cu.cuLaunchCooperativeKernel || !cu.cuOccupancyMaxActiveBlocksPerMultiprocessor)
                return fail(AASM_E_TARGET, "cooperative launch or residency check unavailable");
            CALL(cuDeviceGetAttribute, &sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device);
            uint64_t blocks = (uint64_t)l->grid[0] * l->grid[1] * l->grid[2];
            VALID(sms > 0 && blocks <= (uint64_t)l->info.active_blocks_per_sm * sms,
                  "%s: cooperative grid exceeds device residency", l->info.entry);
        }
    }
    return AASM_OK;
}

static int load_program(aasm_plan_v1 *p, CUdevice device, const aasm_image_v1 *images) {
    aasm_spec *s = p->spec;
    int major, minor;
    CALL(cuDeviceGetAttribute, &major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device);
    CALL(cuDeviceGetAttribute, &minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device);
    if (major * 10 + minor != (int)strtoul(s->target + 3, NULL, 10))
        return fail(AASM_E_TARGET, "plan target %s differs from device sm_%d%d", s->target, major, minor);
    for (uint32_t i = 0; i < s->image_count; i++) {
        /* PTX images need a terminator even for non-NUL-terminated caller data. */
        unsigned char *copy = malloc(images[i].size + 1);
        if (!copy) return fail(AASM_E_DRIVER, "image allocation failed");
        memcpy(copy, images[i].data, images[i].size);
        copy[images[i].size] = 0;
        CUresult rc = cu.cuModuleLoadDataEx(&p->modules[i], copy, 0, NULL, NULL);
        free(copy);
        if (rc) return driver_failure(rc, "cuModuleLoadDataEx");
    }
    for (uint32_t i = 0; i < s->launch_count; i++) {
        launch *l = s->launches + i;
        CALL(cuModuleGetFunction, &l->fn, p->modules[l->image], l->info.entry);
        if (cu.cuFuncLoad) CALL(cuFuncLoad, l->fn);
        int rc = validate_layout(p, l);
        if (rc) return rc;
    }
    launch **order = calloc(s->launch_count, sizeof(*order));
    if (!order) return fail(AASM_E_DRIVER, "launch order allocation failed");
    for (uint32_t i = 0; i < s->launch_count; i++) order[i] = s->launches + i;
    int rc = check_resources(device, order, s->launch_count);
    free(order);
    return rc;
}

static void unload(aasm_plan_v1 *p) {
    CUcontext current = NULL;
    CUresult rc = cu.cuCtxGetCurrent(&current);
    int push = !rc && current != p->ctx;
    if (push) rc = cu.cuCtxPushCurrent(p->ctx);
    if (!rc) {
        for (uint32_t i = 0; i < p->spec->image_count; i++)
            if (p->modules[i]) cu.cuModuleUnload(p->modules[i]);
        if (push) cu.cuCtxPopCurrent(&current);
    }
    free(p->modules);
}

int aasm_create_parsed(aasm_spec *s, const aasm_image_v1 *images,
                       uint32_t count, aasm_plan_v1 **out) {
    clear_error();
    if (!out) return fail(AASM_E_ABI, "null plan result");
    *out = NULL;
    VALID(s && images && count == s->image_count, "incorrect image count");
    for (uint32_t i = 0; i < count; i++)
        VALID(image_matches(images + i, s->images[i]), "image %u SHA-256 mismatch", i);
    const aasm_cuda *driver;
    int rc = aasm_load_driver(&driver, 0);
    if (rc) return rc;
    CALL(cuInit, 0);
    CUcontext ctx = NULL;
    rc = current_context(NULL, &ctx);
    if (rc) return rc;
    CUdevice device;
    CALL(cuCtxGetDevice, &device);
    aasm_plan_v1 *p = calloc(1, sizeof(*p));
    if (!p || !(p->modules = calloc(count, sizeof(CUmodule)))) {
        free(p);
        return fail(AASM_E_DRIVER, "plan allocation failed");
    }
    atomic_init(&p->refs, 1);
    p->ctx = ctx;
    p->spec = s;
    rc = load_program(p, device, images);
    if (rc) { unload(p); free(p); return rc; }
    *out = p;
    return AASM_OK;
}

int32_t aasm_plan_create_v1(const void *json, size_t bytes, const aasm_image_v1 *images,
                            uint32_t count, aasm_plan_v1 **out) {
    if (!out) return fail(AASM_E_ABI, "null plan result");
    *out = NULL;
    aasm_spec *s = NULL;
    int rc = aasm_parse_spec(json, bytes, 0, &s);
    if (!rc) rc = aasm_create_parsed(s, images, count, out);
    if (rc) aasm_spec_free(s);
    return rc;
}

void aasm_plan_destroy_v1(aasm_plan_v1 *p) {
    if (!p || atomic_fetch_sub_explicit(&p->refs, 1, memory_order_acq_rel) != 1) return;
    unload(p);
    aasm_spec_free(p->spec);
    free(p);
}

void aasm_binding_destroy_v1(aasm_binding_v1 *b) {
    if (!b) return;
    aasm_plan_destroy_v1(b->plan);
    free(b->maps);
    free(b);
}

static int encode_maps(aasm_binding_v1 *binding) {
    aasm_spec *s = binding->plan->spec;
    for (uint32_t i = 0; i < s->launch_count; i++) {
        launch *l = s->launches + i;
        for (uint32_t j = 0; j < l->count; j++) {
            argument *a = l->args + j;
            if (!a->tensor) continue;
            tensor_arg *t = a->tensor;
            aasm_buffer *buf = &s->buffers[a->buffer];
            for (uint32_t k = 0; k < (buf->per_step ? s->steps : 1); k++) {
                uintptr_t ptr = binding->addresses[a->buffer] + k * buf->slice_bytes;
                CALL(cuTensorMapEncodeTiled, binding->maps + t->first + k, t->dtype, buf->rank,
                     (void *)ptr, t->dim, t->pitch, t->box, t->strides, 0, t->swizzle, 0, 0);
            }
        }
    }
    return AASM_OK;
}

int32_t aasm_bind_v1(aasm_plan_v1 *p, const aasm_span_v1 *spans, uint32_t count,
                     aasm_binding_v1 **out) {
    clear_error();
    if (!out) return fail(AASM_E_ABI, "null binding result");
    *out = NULL;
    if (!p || !spans || count != p->spec->buffer_count)
        return fail(AASM_E_BINDING, "wrong span count");
    int rc = current_context(p->ctx, NULL);
    if (rc) return rc;
    for (uint32_t i = 0; i < count; i++) {
        const aasm_buffer *buf = p->spec->buffers + i;
        CUdeviceptr ptr = spans[i].device_ptr;
        if (!ptr || ptr % buf->alignment || spans[i].capacity_bytes < buf->bytes ||
            spans[i].capacity_bytes > UINT64_MAX - ptr)
            return fail(AASM_E_BINDING, "invalid span for '%s'", buf->name);
        for (uint32_t j = 0; j < i; j++) {
            if (ptr < spans[j].device_ptr + p->spec->buffers[j].bytes &&
                spans[j].device_ptr < ptr + buf->bytes)
                return fail(AASM_E_BINDING, "overlapping span for '%s'", buf->name);
        }
        CUcontext owner = NULL;
        if (cu.cuPointerGetAttribute(&owner, CU_POINTER_ATTRIBUTE_CONTEXT, ptr) || owner != p->ctx)
            return fail(AASM_E_BINDING, "invalid device pointer or context for '%s'", buf->name);
    }
    aasm_binding_v1 *b = calloc(1, sizeof(*b) + count * sizeof(CUdeviceptr));
    if (!b || (p->maps && posix_memalign((void **)&b->maps, 128, p->maps * sizeof(CUtensorMap)))) {
        free(b);
        return fail(AASM_E_BINDING, "binding allocation failed");
    }
    atomic_fetch_add_explicit(&p->refs, 1, memory_order_relaxed);
    b->plan = p;
    for (uint32_t i = 0; i < count; i++) b->addresses[i] = spans[i].device_ptr;
    if (p->maps && (rc = encode_maps(b))) { aasm_binding_destroy_v1(b); return rc; }
    *out = b;
    return AASM_OK;
}

/* No loading, allocation, capture management or synchronization in enqueue.
 * CUDA copies argument values before each launch API returns. Per-call
 * automatic storage keeps even the step-dependent arguments race-free. */
int32_t aasm_enqueue_v1(const aasm_binding_v1 *b, uintptr_t stream) {
    clear_error();
    if (!b) return fail(AASM_E_BINDING, "null binding");
    int rc = current_context(b->plan->ctx, NULL);
    if (rc) return rc;
    CUstream st = (CUstream)stream;
    if (stream > 2) {
        CUcontext owner;
        CALL(cuStreamGetCtx, st, &owner);
        if (owner != b->plan->ctx) return fail(AASM_E_CONTEXT, "stream context differs from plan");
    }
    const aasm_spec *s = b->plan->spec;
    void *params[MAX_PARAMS];
    union { uint32_t u32; uint64_t u64; } values[MAX_PARAMS];
    for (uint32_t step = 0; step < s->steps; step++) {
        for (uint32_t i = 0; i < s->launch_count; i++) {
            const launch *l = s->launches + i;
            for (uint32_t j = 0; j < l->count; j++) {
                const argument *a = l->args + j;
                params[j] = &values[j];
                if (a->kind == PTR || a->kind == TMA) {
                    const aasm_buffer *buf = s->buffers + a->buffer;
                    uint32_t slice = buf->per_step ? step : 0;
                    if (a->kind == PTR)
                        values[j].u64 = b->addresses[a->buffer] + slice * buf->slice_bytes + a->value;
                    else params[j] = b->maps + a->tensor->first + slice;
                } else if (a->kind == BITS64) values[j].u64 = a->value;
                else values[j].u32 = (uint32_t)a->value + (a->kind == STEP ? step : 0);
            }
            const uint32_t *g = l->grid, *t = l->block;
            if (l->cooperative) {
                CALL(cuLaunchCooperativeKernel, l->fn, g[0],g[1],g[2], t[0],t[1],t[2],
                     l->smem, st, l->count ? params : NULL);
            } else {
                CALL(cuLaunchKernel, l->fn, g[0],g[1],g[2], t[0],t[1],t[2],
                     l->smem, st, l->count ? params : NULL, NULL);
            }
        }
    }
    return AASM_OK;
}
