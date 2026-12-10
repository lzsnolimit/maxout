// p_dispatch.cu - launch cost.
//   direct_empty / direct_tiny   : N launches on a stream, then one synchronize
//   graph_empty / graph_tiny     : the same N launches as one pre-recorded CUDA graph
//   graph1_empty                 : a graph of 1 node, launched N times (cost of one cudaGraphLaunch)
//   sync_roundtrip_empty         : launch + cudaStreamSynchronize, N times, time of each round trip
//   sync_idle                    : cudaStreamSynchronize on an idle stream
// Formula (README "dispatch"):
//   us_per_launch = (wall time from the first launch call to the end of the synchronize) * 1e6 / N
//   enqueue_us    = (wall time of the launch calls only) * 1e6 / N        (host side of the cost)
// N = PROBE_LAUNCHES (default 1000). min / median / max are over the rounds.
#define PROBE_NAME "dispatch"
#include "probe_common.h"

__global__ void empty_kernel() {}

__global__ void tiny_kernel(float* __restrict__ data, int n, float scale) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) data[i] = data[i] * scale + 0.001f;
}

static const int kTinyN = 2304;  // 9 blocks x 256 threads, as in the sm_89 probe of this repository

static void launch_one(Ctx& c, int which, float* d_tiny) {
    if (which == 0) {
        empty_kernel<<<1, 32, 0, c.stream>>>();
    } else {
        tiny_kernel<<<9, 256, 0, c.stream>>>(d_tiny, kTinyN, 0.999f);
    }
}

template <class F>
static void run_mode(Ctx& c, const char* name, int rounds, int n, const char* note, F&& body) {
    const GpuState pre = read_state();
    warm(c);
    body();
    CK(cudaStreamSynchronize(c.stream));
    std::vector<double> total_us, enq_us;
    for (int r = 0; r < rounds; ++r) {
        const double t0 = now_s();
        body();
        const double t1 = now_s();
        CK(cudaStreamSynchronize(c.stream));
        const double t2 = now_s();
        total_us.push_back((t2 - t0) * 1e6 / n);
        enq_us.push_back((t1 - t0) * 1e6 / n);
    }
    clk_enqueue(c);
    CK(cudaStreamSynchronize(c.stream));
    const GpuState post = read_state();
    CK(cudaGetLastError());
    J j(name);
    j.i("launches_per_round", n).i("rounds", rounds).t("note", note)
        .stat(stat_of(total_us), "us per launch")
        .n("enqueue_us_median", stat_of(enq_us).med)
        .n("sm_clock_mhz_after", clk_read(c))
        .raw("pre", state_json(pre)).raw("post", state_json(post));
    j.emit();
}

static cudaGraphExec_t make_graph(Ctx& c, int n, int which, float* d_tiny) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(c.stream, cudaStreamCaptureModeGlobal));
    for (int k = 0; k < n; ++k) launch_one(c, which, d_tiny);
    CK(cudaStreamEndCapture(c.stream, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));  // CUDA 12+ signature (graph, flags)
    CK(cudaGraphDestroy(g));
    return ge;
}

int main() {
    Ctx c = ctx_init();
    const int n = static_cast<int>(env_i("PROBE_LAUNCHES", 1000));
    const int rounds = static_cast<int>(env_i("PROBE_REPS", 20));
    float* d_tiny = nullptr;
    dmalloc(&d_tiny, kTinyN * sizeof(float));
    CK(cudaMemset(d_tiny, 0, kTinyN * sizeof(float)));

    run_mode(c, "direct_empty", rounds, n, "N direct launches + 1 synchronize",
             [&] { for (int k = 0; k < n; ++k) launch_one(c, 0, d_tiny); });
    run_mode(c, "direct_tiny", rounds, n, "N direct launches + 1 synchronize",
             [&] { for (int k = 0; k < n; ++k) launch_one(c, 1, d_tiny); });

    cudaGraphExec_t g_empty = make_graph(c, n, 0, d_tiny);
    cudaGraphExec_t g_tiny = make_graph(c, n, 1, d_tiny);
    cudaGraphExec_t g_one = make_graph(c, 1, 0, d_tiny);
    run_mode(c, "graph_empty", rounds, n, "1 graph of N nodes + 1 synchronize",
             [&] { CK(cudaGraphLaunch(g_empty, c.stream)); });
    run_mode(c, "graph_tiny", rounds, n, "1 graph of N nodes + 1 synchronize",
             [&] { CK(cudaGraphLaunch(g_tiny, c.stream)); });
    run_mode(c, "graph1_empty", rounds, n, "N launches of a 1-node graph + 1 synchronize",
             [&] { for (int k = 0; k < n; ++k) CK(cudaGraphLaunch(g_one, c.stream)); });

    // round trip: one launch + one synchronize, each timed
    for (int which = 0; which < 2; ++which) {
        const GpuState pre = read_state();
        warm(c);
        CK(cudaStreamSynchronize(c.stream));
        std::vector<double> us;
        for (int k = 0; k < n; ++k) {
            const double t0 = now_s();
            launch_one(c, which, d_tiny);
            CK(cudaStreamSynchronize(c.stream));
            us.push_back((now_s() - t0) * 1e6);
        }
        std::vector<double> sorted = us;
        std::sort(sorted.begin(), sorted.end());
        clk_enqueue(c);
        CK(cudaStreamSynchronize(c.stream));
        J j(which == 0 ? "sync_roundtrip_empty" : "sync_roundtrip_tiny");
        j.i("round_trips", n).stat(stat_of(us), "us per round trip")
            .n("p99_us", sorted[static_cast<size_t>(0.99 * (sorted.size() - 1))])
            .n("sm_clock_mhz_after", clk_read(c))
            .raw("pre", state_json(pre)).raw("post", state_json(read_state()));
        j.emit();
    }
    {
        std::vector<double> us;
        for (int k = 0; k < n; ++k) {
            const double t0 = now_s();
            CK(cudaStreamSynchronize(c.stream));
            us.push_back((now_s() - t0) * 1e6);
        }
        J j("sync_idle");
        j.i("calls", n).stat(stat_of(us), "us per call");
        j.emit();
    }
    CK(cudaGraphExecDestroy(g_empty));
    CK(cudaGraphExecDestroy(g_tiny));
    CK(cudaGraphExecDestroy(g_one));
    CK(cudaFree(d_tiny));
    return 0;
}
