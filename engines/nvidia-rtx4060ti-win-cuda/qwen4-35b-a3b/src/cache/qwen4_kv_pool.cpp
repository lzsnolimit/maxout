#include "cache/qwen4_kv_pool.hpp"

#include <algorithm>
#include <sstream>

namespace qwen4 {

namespace {

inline size_t align_up(size_t v, size_t a) {
    return (v + a - 1) & ~(a - 1);
}

}  // namespace

Qwen4CudaKvPool::~Qwen4CudaKvPool() {
    shutdown();
}

void Qwen4CudaKvPool::shutdown() {
    std::lock_guard<std::mutex> lk(mu_);
    if (slab_) {
        cudaFree(slab_);
        slab_ = nullptr;
    }
    k_layers_.clear();
    v_layers_.clear();
    pk_layers_.clear();
    free_pages_.clear();
    ref_counts_.clear();
    num_pages_ = 0;
    num_layers_ = 0;
    total_bytes_ = 0;
}

bool Qwen4CudaKvPool::init(
    const Qwen4Config& cfg,
    int capacity_tokens,
    bool include_mtp_layer,
    std::string* err,
    int mtp_capacity_tokens
) {
    shutdown();
    if (capacity_tokens < kPageTokens) {
        if (err) *err = "capacity_tokens must be >= 16";
        return false;
    }
    if (cfg.head_dim != 256) {
        if (err) *err = "Qwen4CudaKvPool k4v4 expects head_dim=256";
        return false;
    }

    num_trunk_qsa_layers_ = cfg.num_full_layers();
    has_mtp_layer_ = include_mtp_layer && cfg.has_mtp;
    num_layers_ = num_trunk_qsa_layers_ + (has_mtp_layer_ ? 1 : 0);
    n_kv_heads_ = cfg.num_key_value_heads;
    head_dim_ = cfg.head_dim;
    idx_head_dim_ = cfg.indexer_head_dim;
    num_pages_ = (capacity_tokens + kPageTokens - 1) / kPageTokens;
    const int eff_mtp_tok = (mtp_capacity_tokens > 0) ? mtp_capacity_tokens : capacity_tokens;
    mtp_num_pages_ = has_mtp_layer_ ? ((eff_mtp_tok + kPageTokens - 1) / kPageTokens) : 0;

    const size_t k_bytes = align_up(kv_layer_bytes(), 256);
    const size_t v_bytes = align_up(kv_layer_bytes(), 256);
    const size_t pk_bytes = align_up(pk_layer_bytes(), 256);
    const size_t trunk_layer_stride = k_bytes + v_bytes + pk_bytes;

    const size_t mtp_k_bytes = align_up(static_cast<size_t>(mtp_num_pages_) * kv_page_bytes(), 256);
    const size_t mtp_v_bytes = mtp_k_bytes;
    const size_t mtp_pk_bytes = align_up(static_cast<size_t>(mtp_num_pages_) * pk_page_bytes(), 256);
    const size_t mtp_layer_bytes = has_mtp_layer_ ? (mtp_k_bytes + mtp_v_bytes + mtp_pk_bytes) : 0;

    total_bytes_ = static_cast<size_t>(num_trunk_qsa_layers_) * trunk_layer_stride + mtp_layer_bytes;

    cudaError_t ce = cudaMalloc(&slab_, total_bytes_);
    if (ce != cudaSuccess) {
        if (err) {
            std::ostringstream oss;
            oss << "cudaMalloc(" << (total_bytes_ / (1024.0 * 1024.0)) << " MiB) failed for Qwen4CudaKvPool: "
                << cudaGetErrorString(ce);
            *err = oss.str();
        }
        slab_ = nullptr;
        total_bytes_ = 0;
        return false;
    }

    ce = cudaMemset(slab_, 0, total_bytes_);
    if (ce != cudaSuccess) {
        if (err) *err = std::string("cudaMemset failed for Qwen4CudaKvPool: ") + cudaGetErrorString(ce);
        shutdown();
        return false;
    }

    k_layers_.resize(static_cast<size_t>(num_layers_));
    v_layers_.resize(static_cast<size_t>(num_layers_));
    pk_layers_.resize(static_cast<size_t>(num_layers_));

    uint8_t* base = static_cast<uint8_t*>(slab_);
    for (int l = 0; l < num_trunk_qsa_layers_; ++l) {
        uint8_t* lp = base + static_cast<size_t>(l) * trunk_layer_stride;
        k_layers_[static_cast<size_t>(l)] = lp;
        v_layers_[static_cast<size_t>(l)] = lp + k_bytes;
        pk_layers_[static_cast<size_t>(l)] = reinterpret_cast<uint16_t*>(lp + k_bytes + v_bytes);
    }
    if (has_mtp_layer_) {
        uint8_t* mp = base + static_cast<size_t>(num_trunk_qsa_layers_) * trunk_layer_stride;
        k_layers_[static_cast<size_t>(num_trunk_qsa_layers_)] = mp;
        v_layers_[static_cast<size_t>(num_trunk_qsa_layers_)] = mp + mtp_k_bytes;
        pk_layers_[static_cast<size_t>(num_trunk_qsa_layers_)] = reinterpret_cast<uint16_t*>(mp + mtp_k_bytes + mtp_v_bytes);
    }

    std::lock_guard<std::mutex> lk(mu_);
    ref_counts_.assign(static_cast<size_t>(num_pages_), 0);
    free_pages_.resize(static_cast<size_t>(num_pages_));
    for (int p = 0; p < num_pages_; ++p) {
        free_pages_[static_cast<size_t>(p)] = num_pages_ - 1 - p;  // stack pop gives 0, 1, 2...
    }
    return true;
}

int Qwen4CudaKvPool::free_page_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return static_cast<int>(free_pages_.size());
}

int Qwen4CudaKvPool::used_page_count() const {
    std::lock_guard<std::mutex> lk(mu_);
    return num_pages_ - static_cast<int>(free_pages_.size());
}

bool Qwen4CudaKvPool::alloc_pages(int count, std::vector<int32_t>& out_pages) {
    if (count <= 0) return true;
    std::lock_guard<std::mutex> lk(mu_);
    if (static_cast<int>(free_pages_.size()) < count) return false;
    out_pages.reserve(out_pages.size() + static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        int32_t p = free_pages_.back();
        free_pages_.pop_back();
        ref_counts_[static_cast<size_t>(p)] = 1;
        out_pages.push_back(p);
    }
    return true;
}

void Qwen4CudaKvPool::retain_pages(const std::vector<int32_t>& pages) {
    std::lock_guard<std::mutex> lk(mu_);
    for (int32_t p : pages) {
        if (p >= 0 && p < num_pages_) {
            ref_counts_[static_cast<size_t>(p)] += 1;
        }
    }
}

void Qwen4CudaKvPool::release_pages(const std::vector<int32_t>& pages) {
    std::lock_guard<std::mutex> lk(mu_);
    for (int32_t p : pages) {
        if (p >= 0 && p < num_pages_) {
            auto& rc = ref_counts_[static_cast<size_t>(p)];
            if (rc > 0) {
                --rc;
                if (rc == 0) free_pages_.push_back(p);
            }
        }
    }
}

uint32_t Qwen4CudaKvPool::ref_count(int32_t page_id) const {
    std::lock_guard<std::mutex> lk(mu_);
    if (page_id < 0 || page_id >= num_pages_) return 0;
    return ref_counts_[static_cast<size_t>(page_id)];
}

bool Qwen4CudaKvPool::copy_page_async(int32_t dst_page, int32_t src_page, cudaStream_t stream, std::string* err) {
    if (dst_page < 0 || dst_page >= num_pages_ || src_page < 0 || src_page >= num_pages_) {
        if (err) *err = "copy_page_async: page index out of range";
        return false;
    }
    const size_t kv_pb = kv_page_bytes();
    const size_t pk_pb = pk_page_bytes();
    // Copy ONLY trunk QSA layers (MTP uses its own per-slot ring buffer, not CoW trunk pages!).
    for (int l = 0; l < num_trunk_qsa_layers_; ++l) {
        cudaError_t ce = cudaMemcpyAsync(
            k_layers_[static_cast<size_t>(l)] + static_cast<size_t>(dst_page) * kv_pb,
            k_layers_[static_cast<size_t>(l)] + static_cast<size_t>(src_page) * kv_pb,
            kv_pb, cudaMemcpyDeviceToDevice, stream
        );
        if (ce != cudaSuccess) {
            if (err) *err = cudaGetErrorString(ce);
            return false;
        }
        ce = cudaMemcpyAsync(
            v_layers_[static_cast<size_t>(l)] + static_cast<size_t>(dst_page) * kv_pb,
            v_layers_[static_cast<size_t>(l)] + static_cast<size_t>(src_page) * kv_pb,
            kv_pb, cudaMemcpyDeviceToDevice, stream
        );
        if (ce != cudaSuccess) {
            if (err) *err = cudaGetErrorString(ce);
            return false;
        }
        ce = cudaMemcpyAsync(
            reinterpret_cast<uint8_t*>(pk_layers_[static_cast<size_t>(l)]) + static_cast<size_t>(dst_page) * pk_pb,
            reinterpret_cast<uint8_t*>(pk_layers_[static_cast<size_t>(l)]) + static_cast<size_t>(src_page) * pk_pb,
            pk_pb, cudaMemcpyDeviceToDevice, stream
        );
        if (ce != cudaSuccess) {
            if (err) *err = cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

bool Qwen4CudaKvPool::export_pages_to_host(
    const std::vector<int32_t>& pages,
    std::vector<uint8_t>& out_k,
    std::vector<uint8_t>& out_v,
    std::vector<uint8_t>& out_pk,
    cudaStream_t stream,
    std::string* err
) const {
    const size_t np = pages.size();
    const size_t nq = static_cast<size_t>(num_trunk_qsa_layers_);
    const size_t kv_pb = kv_page_bytes();
    const size_t pk_pb = pk_page_bytes();
    for (int32_t p : pages) {
        if (p < 0 || p >= num_pages_) {
            if (err) *err = "export_pages_to_host: page index out of range";
            return false;
        }
    }
    out_k.resize(nq * np * kv_pb);
    out_v.resize(nq * np * kv_pb);
    out_pk.resize(nq * np * pk_pb);
    if (np == 0) return true;

    for (size_t l = 0; l < nq; ++l) {
        const uint8_t* k_src = k_layers_[l];
        const uint8_t* v_src = v_layers_[l];
        const uint8_t* pk_src = reinterpret_cast<const uint8_t*>(pk_layers_[l]);
        uint8_t* k_dst = out_k.data() + l * np * kv_pb;
        uint8_t* v_dst = out_v.data() + l * np * kv_pb;
        uint8_t* pk_dst = out_pk.data() + l * np * pk_pb;

        size_t i = 0;
        while (i < np) {
            size_t run = 1;
            while (i + run < np && pages[i + run] == pages[i] + static_cast<int32_t>(run)) {
                ++run;
            }
            const size_t src_pg = static_cast<size_t>(pages[i]);
            cudaError_t ce = cudaMemcpyAsync(
                k_dst + i * kv_pb, k_src + src_pg * kv_pb, run * kv_pb, cudaMemcpyDeviceToHost, stream);
            if (ce != cudaSuccess) { if (err) *err = cudaGetErrorString(ce); return false; }
            ce = cudaMemcpyAsync(
                v_dst + i * kv_pb, v_src + src_pg * kv_pb, run * kv_pb, cudaMemcpyDeviceToHost, stream);
            if (ce != cudaSuccess) { if (err) *err = cudaGetErrorString(ce); return false; }
            ce = cudaMemcpyAsync(
                pk_dst + i * pk_pb, pk_src + src_pg * pk_pb, run * pk_pb, cudaMemcpyDeviceToHost, stream);
            if (ce != cudaSuccess) { if (err) *err = cudaGetErrorString(ce); return false; }
            i += run;
        }
    }
    cudaError_t se = cudaStreamSynchronize(stream);
    if (se != cudaSuccess) {
        if (err) *err = cudaGetErrorString(se);
        return false;
    }
    return true;
}

bool Qwen4CudaKvPool::import_pages_from_host(
    const std::vector<uint8_t>& in_k,
    const std::vector<uint8_t>& in_v,
    const std::vector<uint8_t>& in_pk,
    int num_pages_in,
    std::vector<int32_t>& out_pages,
    cudaStream_t stream,
    std::string* err
) {
    out_pages.clear();
    if (num_pages_in < 0) {
        if (err) *err = "import_pages_from_host: negative num_pages";
        return false;
    }
    const size_t np = static_cast<size_t>(num_pages_in);
    const size_t nq = static_cast<size_t>(num_trunk_qsa_layers_);
    const size_t kv_pb = kv_page_bytes();
    const size_t pk_pb = pk_page_bytes();
    if (in_k.size() != nq * np * kv_pb || in_v.size() != nq * np * kv_pb || in_pk.size() != nq * np * pk_pb) {
        if (err) *err = "import_pages_from_host: host buffer size mismatch";
        return false;
    }
    if (np == 0) return true;
    if (!alloc_pages(num_pages_in, out_pages)) {
        if (err) *err = "import_pages_from_host: insufficient free KV pages";
        return false;
    }

    for (size_t l = 0; l < nq; ++l) {
        uint8_t* k_dst = k_layers_[l];
        uint8_t* v_dst = v_layers_[l];
        uint8_t* pk_dst = reinterpret_cast<uint8_t*>(pk_layers_[l]);
        const uint8_t* k_src = in_k.data() + l * np * kv_pb;
        const uint8_t* v_src = in_v.data() + l * np * kv_pb;
        const uint8_t* pk_src = in_pk.data() + l * np * pk_pb;

        size_t i = 0;
        while (i < np) {
            size_t run = 1;
            while (i + run < np && out_pages[i + run] == out_pages[i] + static_cast<int32_t>(run)) {
                ++run;
            }
            const size_t dst_pg = static_cast<size_t>(out_pages[i]);
            cudaError_t ce = cudaMemcpyAsync(
                k_dst + dst_pg * kv_pb, k_src + i * kv_pb, run * kv_pb, cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) {
                release_pages(out_pages);
                out_pages.clear();
                if (err) *err = cudaGetErrorString(ce);
                return false;
            }
            ce = cudaMemcpyAsync(
                v_dst + dst_pg * kv_pb, v_src + i * kv_pb, run * kv_pb, cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) {
                release_pages(out_pages);
                out_pages.clear();
                if (err) *err = cudaGetErrorString(ce);
                return false;
            }
            ce = cudaMemcpyAsync(
                pk_dst + dst_pg * pk_pb, pk_src + i * pk_pb, run * pk_pb, cudaMemcpyHostToDevice, stream);
            if (ce != cudaSuccess) {
                release_pages(out_pages);
                out_pages.clear();
                if (err) *err = cudaGetErrorString(ce);
                return false;
            }
            i += run;
        }
    }
    cudaError_t se = cudaStreamSynchronize(stream);
    if (se != cudaSuccess) {
        release_pages(out_pages);
        out_pages.clear();
        if (err) *err = cudaGetErrorString(se);
        return false;
    }
    return true;
}

}  // namespace qwen4
