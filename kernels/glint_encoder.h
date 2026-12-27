// The encoder section of glint_backend.h above its stage operations: the two encoder blocks and the
// graph with a scorer, written once as calls of the ABI's own functions and shared by every backend.
//
// A backend includes this after its handle structs (rows and cols of a tensor, weight, buffer;
// cols and bits of a quantizer are read), keeps a glenc::Block in its glint_block and a
// glenc::Scorer in its glint_graph, and forwards to the functions below inside its own guard: they
// throw std::runtime_error. What a backend writes itself is glint_activate, GLINT_MASK_NEAR and the
// rotary embedding without norms.
#pragma once
#include "glint_backend.h"

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

// a backend's handle structs, and so this include, may stand inside extern "C"
extern "C++" {
namespace glenc {

inline void must(glint_device* dev, int rc) {
    if (rc) throw std::runtime_error(glint_last_error(dev));
}

// Temporaries of one call, handed back when it returns.
struct Temps {
    glint_device* dev;
    std::vector<glint_buffer*> bufs;
    std::vector<glint_codes*> codes;
    explicit Temps(glint_device* d) : dev(d) {}
    Temps(const Temps&) = delete;
    Temps& operator=(const Temps&) = delete;
    ~Temps() {
        for (auto* b : bufs) glint_buffer_free(dev, b);
        for (auto* c : codes) glint_codes_free(dev, c);
    }
    glint_buffer* buf(uint64_t rows, uint64_t cols) {
        glint_buffer* b = nullptr;
        must(dev, glint_buffer_alloc(dev, rows, cols, &b));
        bufs.push_back(b);
        return b;
    }
    const glint_codes* quantize(const glint_buffer* x, const glint_quant* q) {
        glint_codes* c = nullptr;
        must(dev, glint_codes_alloc(dev, x->rows, q->cols, q->bits, &c));
        codes.push_back(c);
        must(dev, glint_quantize(dev, x, q, c));
        return c;
    }
};

inline bool holds(const glint_tensor* t, uint64_t n) { return !t || static_cast<uint64_t>(t->rows) * t->cols == n; }

// The bias of a LayerNorm that has none.
inline glint_tensor* zeros(glint_device* dev, uint64_t n) {
    const std::vector<float> z(n, 0.0f);
    glint_tensor* t = nullptr;
    must(dev, glint_tensor_upload(dev, GLINT_DTYPE_F32, z.data(), 1, n, &t));
    return t;
}

struct Block {
    glint_encoder_attention_block attn{};
    glint_encoder_ffn_block ffn{};
    glint_tensor* zero = nullptr;
};

inline bool is_block(uint32_t kind) { return kind == GLINT_BLOCK_ENCODER_ATTENTION || kind == GLINT_BLOCK_ENCODER_FFN; }

inline void block_init(glint_device* dev, uint32_t kind, const void* desc, Block* b) {
    const auto need = [](bool ok, const char* why) {
        if (!ok) throw std::runtime_error(std::string("glint_block_create: encoder block: ") + why);
    };
    const char* const null = "a NULL handle in the description";
    const char* const chain = "shapes do not chain";
    uint64_t d = 0;
    bool bare = false; // a norm without a bias
    if (kind == GLINT_BLOCK_ENCODER_ATTENTION) {
        const auto& c = b->attn = *static_cast<const glint_encoder_attention_block*>(desc);
        need(c.q_in && c.w_qkv && c.q_out && c.w_o, null);
        need(c.norm || !c.norm_bias, "a bias without its norm");
        d = c.q_in->cols;
        const uint64_t D = c.shape.head_dim, H = c.shape.heads, Hk = c.shape.kv_heads;
        need(D && Hk && H % Hk == 0 && c.w_qkv->rows == (H + 2 * Hk) * D && c.w_qkv->cols == d && c.w_o->cols == H * D && c.q_out->cols == H * D && c.w_o->rows == d, chain);
        need(holds(c.norm, d) && holds(c.norm_bias, d) && holds(c.b_qkv, c.w_qkv->rows) && holds(c.b_o, d), "a norm or bias of the wrong width");
        need(c.rope_dim % 2 == 0 && c.rope_dim <= D, "rope_dim must be even and at most head_dim");
        bare = c.norm && !c.norm_bias;
    } else {
        const auto& c = b->ffn = *static_cast<const glint_encoder_ffn_block*>(desc);
        need(c.q_in && c.w_in && c.q_mid && c.w_out, null);
        need(c.norm || !c.norm_bias, "a bias without its norm");
        need(c.activation <= GLINT_ACT_GEGLU, "unknown activation");
        d = c.q_in->cols;
        need(c.w_in->cols == d && c.w_in->rows == c.w_out->cols * (c.activation == GLINT_ACT_GEGLU ? 2 : 1) && c.q_mid->cols == c.w_out->cols && c.w_out->rows == d, chain);
        need(holds(c.norm, d) && holds(c.norm_bias, d) && holds(c.b_in, c.w_in->rows) && holds(c.b_out, d), "a norm or bias of the wrong width");
        bare = c.norm && !c.norm_bias;
    }
    if (bare) b->zero = zeros(dev, d);
}

inline void block_free(glint_device* dev, Block* b) {
    if (b->zero) glint_tensor_free(dev, b->zero);
    b->zero = nullptr;
}

// The two forms of a run context this section takes: one sequence, or packed sequences told apart
// by group[]. Returns the group ids (NULL: one sequence).
inline const int32_t* groups_of(uint64_t state_len, const int32_t* group, uint64_t T) {
    if (state_len == T) return nullptr;
    if (state_len != 0 || !group) throw std::runtime_error("an encoder takes one sequence (state_len == n) or packed ones (state_len == 0 and group ids), no shared state");
    return group;
}

inline void block_run(glint_device* dev, uint32_t kind, const Block& b, const glint_run_context* ctx, glint_buffer* h) {
    Temps s(dev);
    const uint64_t T = h->rows;
    const int32_t* group = groups_of(ctx->state_len, ctx->group, T);
    if (!T) return;
    glint_buffer* n = s.buf(T, h->cols);
    const auto normed = [&](const glint_tensor* norm, const glint_tensor* bias, float eps) -> const glint_buffer* {
        if (!norm) return h;
        must(dev, glint_layernorm(dev, h, norm, bias ? bias : b.zero, eps, n));
        return n;
    };
    const auto biased = [&](glint_buffer* x, const glint_tensor* bias) {
        if (bias) must(dev, glint_activate(dev, x, GLINT_ACT_NONE, bias, x));
    };
    if (kind == GLINT_BLOCK_ENCODER_ATTENTION) {
        const auto& c = b.attn;
        const glint_codes* codes = s.quantize(normed(c.norm, c.norm_bias, c.eps), c.q_in);
        glint_buffer* qkv = s.buf(T, c.w_qkv->rows);
        must(dev, glint_gemm(dev, codes, c.w_qkv, qkv));
        biased(qkv, c.b_qkv);
        if (c.rope_dim) {
            std::vector<int32_t> pos(T);
            for (uint64_t t = 0; t < T; t++) pos[t] = t == 0 ? static_cast<int32_t>(ctx->pos0) : group && group[t] != group[t - 1] ? static_cast<int32_t>(ctx->pos0) : pos[t - 1] + 1;
            must(dev, glint_attention_prepare_rope(dev, qkv, &c.shape, nullptr, nullptr, 0.0f, c.rope_theta, c.rope_dim, pos.data()));
        }
        const glint_mask mask{GLINT_MASK_NEAR, c.window, 0, group};
        glint_buffer* y = s.buf(T, static_cast<uint64_t>(c.shape.heads) * c.shape.head_dim);
        must(dev, glint_attention(dev, qkv, nullptr, &c.shape, &mask, 0, T, y));
        must(dev, glint_gemm(dev, s.quantize(y, c.q_out), c.w_o, n));
        biased(n, c.b_o);
    } else {
        const auto& c = b.ffn;
        const glint_codes* codes = s.quantize(normed(c.norm, c.norm_bias, c.eps), c.q_in);
        glint_buffer* v = s.buf(T, c.w_in->rows);
        must(dev, glint_gemm(dev, codes, c.w_in, v));
        glint_buffer* mid = c.activation == GLINT_ACT_GEGLU ? s.buf(T, c.w_out->cols) : v;
        must(dev, glint_activate(dev, v, c.activation, c.b_in, mid));
        must(dev, glint_gemm(dev, s.quantize(mid, c.q_mid), c.w_out, n));
        biased(n, c.b_out);
    }
    must(dev, glint_add(dev, h, n, h));
}

struct Scorer {
    glint_scorer c{};
    std::vector<const glint_block*> blocks;
    glint_tensor* zero = nullptr;
};

inline void scorer_init(glint_device* dev, const glint_block* const* blocks, uint64_t n_blocks, const glint_scorer* c, Scorer* g) {
    const auto need = [](bool ok, const char* why) {
        if (!ok) throw std::runtime_error(std::string("glint_graph_create_scorer: ") + why);
    };
    need(c->embed && c->embed_norm && c->final_norm && c->types && c->score_norm && c->w1 && c->b1 && c->w2, "a NULL tensor in the head");
    for (uint64_t i = 0; i < n_blocks; i++) need(blocks[i], "a NULL block");
    const uint64_t d = c->embed->cols, p = c->w1->rows;
    need(c->trunk_blocks <= n_blocks, "more trunk blocks than blocks");
    need(holds(c->embed_norm, d) && holds(c->embed_bias, d) && holds(c->final_norm, d) && holds(c->final_bias, d) && holds(c->score_norm, d) && holds(c->score_bias, d) &&
             c->types->cols == d && c->w1->cols == d && holds(c->b1, p) && c->w2->rows == 1 && c->w2->cols == p,
         "shapes do not match");
    g->c = *c;
    g->blocks.assign(blocks, blocks + n_blocks);
    if (!c->embed_bias || !c->final_bias || !c->score_bias) g->zero = zeros(dev, d);
}

inline void scorer_free(glint_device* dev, Scorer* g) {
    if (g->zero) glint_tensor_free(dev, g->zero);
    g->zero = nullptr;
}

inline void scorer_run(glint_device* dev, const Scorer& g, const glint_scorer_request* r, float* out) {
    const glint_scorer& c = g.c;
    const uint64_t T = r->n_tokens, d = c.embed->cols;
    groups_of(r->state_len, r->group, T);
    for (uint64_t i = 0; i < r->n_rows; i++)
        if (r->rows[i] < 0 || static_cast<uint64_t>(r->rows[i]) >= T) throw std::runtime_error("glint_graph_run_scorer: row out of range");
    if (!T || !r->n_rows) return;
    Temps s(dev);
    const glint_run_context ctx{0, r->state_len, r->group};
    const auto norm = [&](glint_buffer* x, const glint_tensor* w, const glint_tensor* b) { must(dev, glint_layernorm(dev, x, w, b ? b : g.zero, c.eps, x)); };
    glint_buffer* h = s.buf(T, d);
    must(dev, glint_embed(dev, c.embed, r->ids, T, h));
    norm(h, c.embed_norm, c.embed_bias);
    for (uint64_t i = 0; i <= g.blocks.size(); i++) {
        if (i == c.trunk_blocks) {
            norm(h, c.final_norm, c.final_bias);
            glint_buffer* types = s.buf(T, d);
            must(dev, glint_embed(dev, c.types, r->types, T, types));
            must(dev, glint_add(dev, h, types, h));
        }
        if (i < g.blocks.size()) must(dev, glint_block_run(dev, g.blocks[i], &ctx, h));
    }
    glint_buffer* x = s.buf(r->n_rows, d);
    must(dev, glint_gather(dev, h, r->rows, r->n_rows, x));
    norm(x, c.score_norm, c.score_bias);
    glint_buffer* y = s.buf(r->n_rows, c.w1->rows);
    must(dev, glint_linear_bias(dev, x, c.w1, c.b1, y));
    must(dev, glint_gelu(dev, y, y));
    const int32_t only = 0; // the scorer's last row, as a table of one entry
    must(dev, glint_head(dev, y, c.w2, &only, 1, out));
    for (uint64_t i = 0; i < r->n_rows; i++) out[i] += c.b2;
}

} // namespace glenc
} // extern "C++"
