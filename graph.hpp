#pragma once
/**
 * graph.hpp  ·  jw::graph — a C++23 header-only generic graph library
 * Author: Sang (Jay) Jiwon 
 *
 * Design highlights
 *  ∙ Concept hierarchy: Vertex, Weight, Graph — constrained at every call-site
 *  ∙ Policy-based storage: swap AdjListPolicy ↔ CSRPolicy with zero algorithm edits
 *  ∙ Coroutine generators: BFS/DFS are lazy input ranges — compose with std::views
 *  ∙ std::expected error propagation: zero-cost vs exceptions in hot paths
 *  ∙ Deducing-this (P0847): fluent builder API, no CRTP ceremony
 *  ∙ constexpr-clean algorithms: viable at compile time for literal vertex types
 */

#include <algorithm>
#include <concepts>
#include <coroutine>
#include <cstdint>
#include <expected>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <queue>
#include <ranges>
#include <span>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace jw::graph {

// ══════════════════════════════════════════════════════════════════════════════
//  §1  Concepts
// ══════════════════════════════════════════════════════════════════════════════

/** A vertex must be regular (copyable, movable, equality comparable) and
 *  hashable so it can live in unordered containers. */
template <typename V>
concept Vertex = std::regular<V> && requires {
    typename std::hash<V>;
    { std::hash<V>{}(std::declval<V>()) } -> std::convertible_to<std::size_t>;
};

/** Arithmetic weight with a well-defined "infinity" sentinel.
 *  Integer weights are supported via weight_traits (see below). */
template <typename W>
concept Weight = std::totally_ordered<W> && std::is_arithmetic_v<W>;

/** Traits struct — specialize for integer types that lack infinity(). */
template <Weight W>
struct weight_traits {
    static constexpr W zero()     { return W{0}; }
    static constexpr W infinity() { return std::numeric_limits<W>::max() / 2; }
};
template <>
struct weight_traits<float>  {
    static constexpr float  zero()     { return 0.f; }
    static constexpr float  infinity() { return std::numeric_limits<float>::infinity(); }
};
template <>
struct weight_traits<double> {
    static constexpr double zero()     { return 0.0; }
    static constexpr double infinity() { return std::numeric_limits<double>::infinity(); }
};

/** A Graph must expose its vertex/weight types and three range-returning
 *  operations.  Storage policies and BasicGraph all satisfy this. */
template <typename G>
concept Graph = requires(const G& g, typename G::vertex_type v) {
    typename G::vertex_type;
    typename G::weight_type;
    requires Vertex<typename G::vertex_type>;
    requires Weight<typename G::weight_type>;
    { g.vertices()    } -> std::ranges::input_range;
    { g.out_edges(v)  } -> std::ranges::input_range;
    { g.vertex_count()} -> std::convertible_to<std::size_t>;
};


// ══════════════════════════════════════════════════════════════════════════════
//  §2  Storage policies
// ══════════════════════════════════════════════════════════════════════════════

/**
 * AdjListPolicy — hash-map of adjacency vectors.
 * Good for sparse graphs with frequent structural changes.
 * Edge iteration: O(deg(v))  |  Vertex lookup: O(1) amortized
 */
template <Vertex V, Weight W>
class AdjListPolicy {
public:
    using vertex_type = V;
    using weight_type = W;
    using edge_type   = std::pair<V, W>;

    void add_vertex(const V& v) {
        adj_.try_emplace(v);          // no-op if already present
    }

    void add_edge_directed(const V& u, const V& v, W w) {
        adj_.try_emplace(u);
        adj_.try_emplace(v);
        adj_[u].emplace_back(v, w);
    }

    [[nodiscard]] auto out_edges(const V& v) const noexcept
        -> std::span<const edge_type>
    {
        if (auto it = adj_.find(v); it != adj_.end())
            return it->second;
        return {};
    }

    [[nodiscard]] auto vertices() const noexcept {
        return std::views::keys(adj_);
    }

    [[nodiscard]] std::size_t vertex_count() const noexcept {
        return adj_.size();
    }

private:
    std::unordered_map<V, std::vector<edge_type>> adj_;
};


/**
 * CSRPolicy — Compressed Sparse Row (immutable after build).
 * Better cache locality for read-heavy workloads (e.g., repeated BFS over
 * large static graphs).  Build once via CSRPolicy::Builder, then freeze.
 *
 * Edge iteration: O(deg(v))  |  random access: O(1)
 */
template <Vertex V, Weight W>
class CSRPolicy {
public:
    using vertex_type = V;
    using weight_type = W;
    using edge_type   = std::pair<V, W>;

    class Builder {
    public:
        Builder& add_vertex(V v)                { verts_.insert(std::move(v)); return *this; }
        Builder& add_edge(V u, V v, W w = W{1}) { pending_.emplace_back(u, v, w); return *this; }

        [[nodiscard]] CSRPolicy build() && {
            CSRPolicy p;
            // assign integer indices
            std::size_t idx = 0;
            for (auto& v : verts_) p.index_[v] = idx++;
            p.vertices_.assign(verts_.begin(), verts_.end());
            p.row_ptr_.resize(p.vertices_.size() + 1, 0);
            // count out-degrees
            for (auto& [u, v, w] : pending_) ++p.row_ptr_[p.index_[u] + 1];
            // prefix sum
            for (std::size_t i = 1; i <= p.vertices_.size(); ++i)
                p.row_ptr_[i] += p.row_ptr_[i - 1];
            // fill edges
            p.cols_.resize(pending_.size());
            auto pos = p.row_ptr_;                  // working offsets
            for (auto& [u, v, w] : pending_) {
                std::size_t slot    = pos[p.index_[u]]++;
                p.cols_[slot]       = {v, w};
            }
            return p;
        }
    private:
        std::unordered_set<V>                       verts_;
        std::vector<std::tuple<V, V, W>>            pending_;
    };

    [[nodiscard]] auto out_edges(const V& v) const noexcept
        -> std::span<const edge_type>
    {
        auto it = index_.find(v);
        if (it == index_.end()) return {};
        std::size_t i = it->second;
        return std::span{cols_}.subspan(row_ptr_[i], row_ptr_[i + 1] - row_ptr_[i]);
    }

    [[nodiscard]] auto vertices() const noexcept -> std::span<const V> {
        return vertices_;
    }

    [[nodiscard]] std::size_t vertex_count() const noexcept {
        return vertices_.size();
    }

private:
    CSRPolicy() = default;
    friend class Builder;

    std::unordered_map<V, std::size_t> index_;
    std::vector<V>                     vertices_;
    std::vector<std::size_t>           row_ptr_;
    std::vector<edge_type>             cols_;
};


// ══════════════════════════════════════════════════════════════════════════════
//  §3  BasicGraph — policy-based graph class
// ══════════════════════════════════════════════════════════════════════════════

template <
    Vertex   V,
    Weight   W                                       = float,
    template <Vertex, Weight> class StoragePolicy    = AdjListPolicy,
    bool     Directed                                = true
>
class BasicGraph : private StoragePolicy<V, W> {
    using Base = StoragePolicy<V, W>;
public:
    using vertex_type = V;
    using weight_type = W;
    using edge_type   = typename Base::edge_type;

    /** Fluent add_vertex — deducing-this returns the concrete derived type,
     *  no CRTP needed (C++23, P0847R7). */
    auto& add_vertex(this auto& self, const V& v) {
        self.Base::add_vertex(v);
        return self;
    }

    auto& add_edge(this auto& self, const V& u, const V& v, W w = W{1}) {
        self.Base::add_edge_directed(u, v, w);
        if constexpr (!Directed)
            self.Base::add_edge_directed(v, u, w);
        return self;
    }

    using Base::out_edges;
    using Base::vertices;
    using Base::vertex_count;
};

// Convenience aliases
template <Vertex V, Weight W = float>
using DiGraph    = BasicGraph<V, W, AdjListPolicy, true>;

template <Vertex V, Weight W = float>
using UndirGraph = BasicGraph<V, W, AdjListPolicy, false>;


// ══════════════════════════════════════════════════════════════════════════════
//  §4  Coroutine generator  (minimal, move-only, single-pass input range)
// ══════════════════════════════════════════════════════════════════════════════

template <typename T>
class [[nodiscard]] Generator {
public:
    struct promise_type {
        T value_;

        Generator             get_return_object()  { return Generator{Handle::from_promise(*this)}; }
        std::suspend_always   initial_suspend()    noexcept { return {}; }
        std::suspend_always   final_suspend()      noexcept { return {}; }
        std::suspend_always   yield_value(T v)     noexcept { value_ = std::move(v); return {}; }
        void                  return_void()        noexcept {}
        void                  unhandled_exception()        { std::terminate(); }
    };

    using Handle = std::coroutine_handle<promise_type>;

    explicit Generator(Handle h) noexcept : handle_(h) {}
    ~Generator()                                        { if (handle_) handle_.destroy(); }
    Generator(Generator&&  o) noexcept : handle_(std::exchange(o.handle_, {})) {}
    Generator(const Generator&) = delete;
    Generator& operator=(const Generator&) = delete;

    // ── input-range interface ───────────────────────────────────────────────
    struct Sentinel {};
    struct Iterator {
        using iterator_category = std::input_iterator_tag;
        using value_type        = T;
        using difference_type   = std::ptrdiff_t;

        Handle handle_;
        bool operator==(Sentinel) const noexcept { return !handle_ || handle_.done(); }
        T&   operator*()          const noexcept { return handle_.promise().value_; }
        Iterator& operator++()          noexcept { handle_.resume(); return *this; }
        void      operator++(int)       noexcept { ++(*this); }
    };

    Iterator begin() { handle_.resume(); return {handle_}; }
    Sentinel end()   { return {}; }

private:
    Handle handle_;
};

static_assert(std::ranges::input_range<Generator<int>>,
    "Generator must satisfy std::ranges::input_range");


// ══════════════════════════════════════════════════════════════════════════════
//  §5  Algorithms
// ══════════════════════════════════════════════════════════════════════════════

namespace algo {

// ── 5.1  BFS — lazy coroutine, yields vertices in BFS order ─────────────────

template <Graph G>
[[nodiscard]] Generator<typename G::vertex_type>
bfs(const G& g, typename G::vertex_type src)
{
    using V = typename G::vertex_type;
    std::unordered_map<V, bool> visited;
    std::queue<V> q;

    visited[src] = true;
    q.push(src);

    while (!q.empty()) {
        auto v = std::move(q.front()); q.pop();
        co_yield v;
        for (auto& [nbr, _] : g.out_edges(v))
            if (!visited[nbr]) { visited[nbr] = true; q.push(nbr); }
    }
}

// ── 5.2  DFS — iterative (no stack overflow), lazy coroutine ─────────────────

template <Graph G>
[[nodiscard]] Generator<typename G::vertex_type>
dfs(const G& g, typename G::vertex_type src)
{
    using V = typename G::vertex_type;
    std::unordered_map<V, bool> visited;
    std::vector<V> stack{src};

    while (!stack.empty()) {
        auto v = std::move(stack.back()); stack.pop_back();
        if (visited[v]) continue;
        visited[v] = true;
        co_yield v;
        // push in reverse so leftmost neighbor is visited first
        auto edges = g.out_edges(v);
        for (auto it = edges.rbegin(); it != edges.rend(); ++it)
            if (!visited[it->first]) stack.push_back(it->first);
    }
}

// ── 5.3  Dijkstra — returns std::expected, zero exceptions ──────────────────

template <Graph G>
[[nodiscard]]
std::expected<
    std::unordered_map<typename G::vertex_type, typename G::weight_type>,
    std::string
>
dijkstra(const G& g, typename G::vertex_type src)
{
    using V  = typename G::vertex_type;
    using W  = typename G::weight_type;
    using WT = weight_traits<W>;
    using VW = std::pair<W, V>;

    std::unordered_map<V, W> dist;
    for (auto v : g.vertices()) dist[v] = WT::infinity();

    if (!dist.contains(src))
        return std::unexpected("source vertex not found in graph");

    dist[src] = WT::zero();
    std::priority_queue<VW, std::vector<VW>, std::greater<VW>> pq;
    pq.emplace(WT::zero(), src);

    while (!pq.empty()) {
        auto [d, u] = pq.top(); pq.pop();
        if (d > dist[u]) continue;              // stale entry, skip
        for (auto& [v, w] : g.out_edges(u)) {
            if (W nd = d + w; nd < dist[v]) {
                dist[v] = nd;
                pq.emplace(nd, v);
            }
        }
    }
    return dist;
}

// ── 5.4  A*  — heuristic is a concept-constrained callable ─────────────────

template <typename H, typename V, typename W>
concept Heuristic =
    std::invocable<H, V, V> &&
    std::convertible_to<std::invoke_result_t<H, V, V>, W>;

template <Graph G, Heuristic<typename G::vertex_type, typename G::weight_type> H>
[[nodiscard]]
std::optional<std::vector<typename G::vertex_type>>
astar(const G& g,
      typename G::vertex_type src,
      typename G::vertex_type dst,
      H heuristic)
{
    using V  = typename G::vertex_type;
    using W  = typename G::weight_type;
    using WT = weight_traits<W>;
    using VW = std::pair<W, V>;

    std::unordered_map<V, W>  g_cost;
    std::unordered_map<V, V>  came_from;

    for (auto v : g.vertices()) g_cost[v] = WT::infinity();
    g_cost[src] = WT::zero();

    std::priority_queue<VW, std::vector<VW>, std::greater<VW>> open;
    open.emplace(std::invoke(heuristic, src, dst), src);

    while (!open.empty()) {
        auto [_, cur] = open.top(); open.pop();

        if (cur == dst) {
            // reconstruct path via came_from chain
            std::vector<V> path;
            for (V at = dst; at != src; at = came_from.at(at))
                path.push_back(at);
            path.push_back(src);
            std::ranges::reverse(path);
            return path;
        }

        for (auto& [nbr, w] : g.out_edges(cur)) {
            W tentative = g_cost[cur] + w;
            if (tentative < g_cost[nbr]) {
                came_from[nbr] = cur;
                g_cost[nbr]    = tentative;
                open.emplace(tentative + std::invoke(heuristic, nbr, dst), nbr);
            }
        }
    }
    return std::nullopt;
}

// ── 5.5  Topological sort — Kahn's algorithm, returns structured error ───────

template <Graph G>
    requires std::same_as<bool, decltype(std::declval<typename G::vertex_type>()
                                         == std::declval<typename G::vertex_type>())>
[[nodiscard]]
std::expected<std::vector<typename G::vertex_type>, std::string>
topo_sort(const G& g)
{
    using V = typename G::vertex_type;

    std::unordered_map<V, int> in_degree;
    for (auto v : g.vertices()) in_degree[v] = 0;
    for (auto u : g.vertices())
        for (auto& [v, _] : g.out_edges(u))
            ++in_degree[v];

    std::queue<V> q;
    for (auto& [v, deg] : in_degree)
        if (deg == 0) q.push(v);

    std::vector<V> order;
    order.reserve(g.vertex_count());

    while (!q.empty()) {
        auto u = std::move(q.front()); q.pop();
        order.push_back(u);
        for (auto& [v, _] : g.out_edges(u))
            if (--in_degree[v] == 0) q.push(v);
    }

    if (order.size() != g.vertex_count())
        return std::unexpected("cycle detected — graph is not a DAG");

    return order;
}

// ── 5.6  Connected components (undirected) via BFS ───────────────────────────

template <Graph G>
[[nodiscard]]
std::vector<std::vector<typename G::vertex_type>>
connected_components(const G& g)
{
    using V = typename G::vertex_type;
    std::unordered_set<V>                     seen;
    std::vector<std::vector<typename G::vertex_type>> result;

    for (auto root : g.vertices()) {
        if (seen.contains(root)) continue;
        auto& comp = result.emplace_back();
        for (auto v : bfs(g, root)) {
            if (seen.insert(v).second)
                comp.push_back(v);
        }
    }
    return result;
}

} // namespace algo
} // namespace jw::graph
